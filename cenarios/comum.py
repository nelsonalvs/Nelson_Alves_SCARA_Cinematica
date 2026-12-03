"""
Peças comuns aos cenários da Parte D (e às demonstrações das Partes A–C).

  Simulador          carrega a cena, avança a física, lê o que o simulador mede
  ControladorRR      resolved-rate:  q̇ = J†(q) · (ẋ_d + K·(x_d − x))   com J† = pinv ou DLS
  limitar()          o que fazer quando um limite seria violado
  Registro           guarda tudo a cada passo e salva em CSV
  Camera / Gravador  vídeo MP4 da simulação (sem textos; os textos entram na montagem)

"Medido no simulador" aqui quer dizer:
  q, q̇      -> d.qpos, d.qvel (os "encoders")
  x         -> posição do site "ponta" calculada pelo MuJoCo (d.site_xpos)
  φ         -> orientação do site (d.site_xmat)
  v         -> mj_jacSite (jacobiana do próprio MuJoCo) × d.qvel
Nada disso usa a nossa fkine/jacobiana; elas só entram no controlador.
"""

import csv
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from cinematica import QD_MAX, Q_MAX, Q_MIN, jacobiana_tarefa, metricas  # noqa: E402

CENA_VEL = RAIZ / "simulacao" / "cena_velocidade.xml"
CENA_POS = RAIZ / "simulacao" / "cena_posicao.xml"
FIGURAS = RAIZ / "figuras"
DADOS = FIGURAS / "dados"


def envolver(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ======================================================================
# Perfis de referência no espaço da ferramenta
# ======================================================================

def trapezio(t, distancia, v_max, a_max):
    """Perfil trapezoidal de velocidade: devolve (s, ṡ) com s em metros ao longo do caminho.

    Acelera com a_max até v_max, segue constante e desacelera. Se a distância for
    curta demais para chegar em v_max, vira um triângulo.
    """
    t_a = v_max / a_max
    if a_max * t_a**2 > distancia:                      # triângulo
        t_a = math.sqrt(distancia / a_max)
        v_max = a_max * t_a
    t_c = (distancia - a_max * t_a**2) / v_max
    T = 2 * t_a + t_c
    if t <= 0:
        return 0.0, 0.0
    if t < t_a:
        return 0.5 * a_max * t**2, a_max * t
    if t < t_a + t_c:
        return 0.5 * a_max * t_a**2 + v_max * (t - t_a), v_max
    if t < T:
        tr = T - t
        return distancia - 0.5 * a_max * tr**2, a_max * tr
    return distancia, 0.0


def duracao_trapezio(distancia, v_max, a_max):
    t_a = v_max / a_max
    if a_max * t_a**2 > distancia:
        return 2 * math.sqrt(distancia / a_max)
    return 2 * t_a + (distancia - a_max * t_a**2) / v_max


class Reta:
    """Segmento de reta de p0 a p1 (x, y, z, φ) percorrido com perfil trapezoidal."""

    def __init__(self, p0, p1, v_max, a_max, rotulo=""):
        self.p0, self.p1 = np.asarray(p0, float), np.asarray(p1, float)
        d = self.p1[:3] - self.p0[:3]
        self.L = float(np.linalg.norm(d))
        self.u = d / self.L if self.L > 1e-12 else np.zeros(3)
        self.v_max, self.a_max = v_max, a_max
        self.T = duracao_trapezio(self.L, v_max, a_max) if self.L > 1e-12 else 0.5
        self.rotulo = rotulo

    def __call__(self, t):
        if self.L <= 1e-12:
            return self.p0.copy(), np.zeros(4)
        s, sd = trapezio(t, self.L, self.v_max, self.a_max)
        x = np.empty(4)
        x[:3] = self.p0[:3] + s * self.u
        x[3] = self.p0[3] + (self.p1[3] - self.p0[3]) * s / self.L
        xd = np.empty(4)
        xd[:3] = sd * self.u
        xd[3] = (self.p1[3] - self.p0[3]) * sd / self.L
        return x, xd


class Parada:
    """Fica parado em p (usado para esperar a garra 'fechar')."""

    def __init__(self, p, T, rotulo=""):
        self.p, self.T, self.rotulo = np.asarray(p, float), T, rotulo

    def __call__(self, t):
        return self.p.copy(), np.zeros(4)


# ======================================================================
# Limites
# ======================================================================

def limitar(qd, q, dt, margem=1e-3):
    """Aplica os limites de junta ao comando de velocidade.

    1) Posição: se a junta já está no limite (ou chegaria nele neste passo) e o
       comando empurra para fora, a componente é cortada para parar exatamente no limite.
    2) Velocidade: se alguma |q̇_i| passa de q̇max_i, o vetor INTEIRO é dividido pelo
       mesmo fator (escalonamento). Assim a direção do movimento da ferramenta é
       mantida; ela só fica mais lenta (cortar uma junta só torceria o caminho).
    Devolve (q̇ limitado, fator de escala aplicado, lista de juntas paradas no limite).
    """
    qd = np.array(qd, dtype=float)
    paradas = []
    for i in range(4):
        prox = q[i] + qd[i] * dt
        if prox > Q_MAX[i] - margem and qd[i] > 0:
            qd[i] = max(0.0, (Q_MAX[i] - margem - q[i]) / dt)
            paradas.append(i)
        elif prox < Q_MIN[i] + margem and qd[i] < 0:
            qd[i] = min(0.0, (Q_MIN[i] + margem - q[i]) / dt)
            paradas.append(i)
    fator = float(np.max(np.abs(qd) / QD_MAX))
    if fator > 1.0:
        qd /= fator
    return qd, max(fator, 1.0), paradas


# ======================================================================
# Controlador resolved-rate
# ======================================================================

class ControladorRR:
    """q̇ = J†(q) (ẋ_d + K e),   e = x_d − x   (x = [x, y, z, φ] medido no simulador).

    metodo = "pinv": pseudo-inversa pura (Moore-Penrose, numpy.linalg.pinv).
    metodo = "dls" : mínimos quadrados amortecidos,  J† = Jᵀ (J Jᵀ + λ² I)⁻¹,
                     com λ variável (Nakamura / Chiaverini):
                       λ² = 0                          se σmin ≥ ε
                       λ² = λmax² (1 − (σmin/ε)²)       se σmin < ε
    Por que λmax = 0,02 m/rad: na direção fraca o ganho do DLS é σ/(σ² + λ²), que
    nunca passa de 1/(2λ). Para um comando de ferramenta de até 0,5 m/s (ẋ_d + K e)
    não pedir mais que q̇máx = 13,08 rad/s:  1/(2λ) · 0,5 ≤ 13,08  ->  λ ≥ 0,019.
    Ficamos com o MENOR λ que garante isso: amortecer mais só aumentaria o erro.
    ε = 0,04 m/rad faz o amortecimento só ligar perto da singularidade (|q2| < ~17°).

    Proteção da fronteira (só no DLS): exatamente em q2 = 0 o σmin é ZERO e o DLS dá
    ganho zero na direção radial; se o alvo sai do alcance, o DLS leva o braço até
    q2 = 0,0° e ele fica preso lá quando o alvo volta (visto no cenário 2: 0,45 s
    parado, erro de 90 mm, depois um tranco a 100 % de q̇máx). Por isso, quando
    |q2| < δ = 3°, a componente RADIAL PARA FORA do comando de tarefa é retirada:
    não se pede velocidade numa direção que o braço não tem. O resto do comando
    (tangente, z, φ) continua igual, e a singularidade exata nunca é atingida.
    (Uma primeira versão travava a q̇2 direto no espaço das juntas; isso descoordenava
    as outras juntas: a ponta girava 7° e o φ errava 31° durante a espera.)
    """

    def __init__(self, metodo="dls", K=(20.0, 20.0, 20.0, 10.0), lam_max=0.02, eps=0.04,
                 feedforward=True, delta_fronteira=math.radians(3.0)):
        self.metodo = metodo
        self.delta = delta_fronteira if metodo == "dls" else None
        self.K = np.diag(K)
        self.lam_max, self.eps = lam_max, eps
        self.feedforward = feedforward

    def lam(self, smin):
        if self.metodo != "dls" or smin >= self.eps:
            return 0.0
        return self.lam_max * math.sqrt(1.0 - (smin / self.eps) ** 2)

    def __call__(self, q, x, x_d, xd_d):
        e = np.asarray(x_d, float) - x
        e[3] = envolver(e[3])
        J = jacobiana_tarefa(q)
        _, _, smin, _ = metricas(q)
        lam = self.lam(smin)
        ref = (xd_d if self.feedforward else 0.0) + self.K @ e
        if self.metodo == "pinv":
            qd = np.linalg.pinv(J) @ ref
        else:
            if self.delta is not None and abs(q[1]) < self.delta:
                u = x[:2] / max(np.linalg.norm(x[:2]), 1e-9)     # direção radial (base -> ponta)
                fora = float(ref[:2] @ u)
                if fora > 0:                                       # pede para sair do alcance: corta
                    ref = ref.copy()
                    ref[:2] -= fora * u
            qd = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(4), ref)
        return qd, e, lam


# ======================================================================
# Simulador
# ======================================================================

class Simulador:
    """Envolve o MuJoCo: física, leituras "de sensor", peças na garra e esteira."""

    def __init__(self, modo="velocidade", q0=None):
        self.m = mujoco.MjModel.from_xml_path(str(CENA_VEL if modo == "velocidade" else CENA_POS))
        self.d = mujoco.MjData(self.m)
        self.modo = modo
        self.dt = self.m.opt.timestep
        self.sid = self.m.site("ponta").id
        self.jacp = np.zeros((3, self.m.nv))
        self.jacr = np.zeros((3, self.m.nv))
        self.peca_presa = None
        self.esteira_v = 0.0                    # m/s ao longo de +x
        self.pecas_na_esteira = set()
        self.ganchos = []                       # funções chamadas a cada passo (gravação)
        if q0 is not None:
            self.colocar(q0)

    # ---------- estado ----------
    def colocar(self, q):
        self.d.qpos[:4] = q
        self.d.qvel[:4] = 0
        if self.modo == "posicao":
            self.d.ctrl[:4] = q
        else:
            self.d.ctrl[:4] = 0
        mujoco.mj_forward(self.m, self.d)

    @property
    def t(self):
        return self.d.time

    def q(self):
        return self.d.qpos[:4].copy()

    def qd(self):
        return self.d.qvel[:4].copy()

    def x(self):
        """[x, y, z, φ] da ponta, lidos do simulador."""
        p = self.d.site_xpos[self.sid]
        R = self.d.site_xmat[self.sid].reshape(3, 3)
        return np.array([p[0], p[1], p[2], math.atan2(R[1, 0], R[0, 0])])

    def pose(self):
        T = np.eye(4)
        T[:3, :3] = self.d.site_xmat[self.sid].reshape(3, 3)
        T[:3, 3] = self.d.site_xpos[self.sid]
        return T

    def v(self):
        """Velocidade linear da ponta pela jacobiana do PRÓPRIO MuJoCo (mj_jacSite)."""
        mujoco.mj_jacSite(self.m, self.d, self.jacp, self.jacr, self.sid)
        return self.jacp[:, :4] @ self.d.qvel[:4]

    # ---------- passo ----------
    def passo(self, ctrl):
        self.d.ctrl[:4] = ctrl
        mujoco.mj_step(self.m, self.d)
        self._esteira()
        if self.peca_presa is not None:
            self._acompanhar_garra()
        for g in self.ganchos:
            g(self)

    # ---------- peças ----------
    def _qadr(self, nome):
        j = self.m.joint(nome)
        return j.qposadr[0], j.dofadr[0]

    def posicao_peca(self, nome):
        a, _ = self._qadr(nome)
        return self.d.qpos[a:a + 3].copy()

    def pegar(self, nome):
        self.peca_presa = nome
        self.pecas_na_esteira.discard(nome)

    def soltar(self):
        self.peca_presa = None

    def _acompanhar_garra(self):
        """A garra não fecha de verdade (igual à AB1): a peça copia a pose da ponta."""
        a, v = self._qadr(self.peca_presa)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.d.site_xmat[self.sid])
        self.d.qpos[a:a + 3] = self.d.site_xpos[self.sid]
        self.d.qpos[a + 3:a + 7] = quat
        self.d.qvel[v:v + 6] = 0
        mujoco.mj_kinematics(self.m, self.d)

    def _esteira(self):
        """Esteira cinemática: as peças em cima da lona andam a esteira_v em +x."""
        if self.esteira_v == 0.0:
            return
        for nome in list(self.pecas_na_esteira):
            a, v = self._qadr(nome)
            if self.d.qpos[a] > 0.90:          # fim da esteira: batente
                self.d.qvel[v] = 0.0
                continue
            # só a POSIÇÃO é empurrada; a velocidade em x fica zero para o mj_step não
            # integrar de novo (antes a peça andava 2× mais rápido: qpos += v·dt E qvel = v)
            self.d.qpos[a] += self.esteira_v * self.dt
            self.d.qvel[v] = 0.0


# ======================================================================
# Registro (CSV)
# ======================================================================

class Registro:
    COLUNAS = (["t"] + [f"q{i}" for i in range(1, 5)] + [f"qd{i}" for i in range(1, 5)]
               + [f"qd_cmd{i}" for i in range(1, 5)]
               + ["xd", "yd", "zd", "phid", "x", "y", "z", "phi",
                  "vd", "v", "e_pos", "e_phi", "w", "smin", "kappa", "lam", "escala", "limite_pos", "fase"])

    def __init__(self):
        self.linhas = []

    def anotar(self, sim, qd_cmd, x_d, xd_d, e, lam, escala, paradas, fase):
        q, qd, x = sim.q(), sim.qd(), sim.x()
        w, kappa, smin, _ = metricas(q)
        v = sim.v()
        self.linhas.append([sim.t, *q, *qd, *qd_cmd, *x_d, *x,
                            float(np.linalg.norm(xd_d[:3])), float(np.linalg.norm(v)),
                            float(np.linalg.norm(e[:3])), float(e[3]), w, smin,
                            kappa if np.isfinite(kappa) else 1e9, lam, escala,
                            int(bool(paradas)), fase])

    def tabela(self):
        cols = {c: [] for c in self.COLUNAS}
        for ln in self.linhas:
            for c, v in zip(self.COLUNAS, ln):
                cols[c].append(v)
        return {c: (np.array(v) if c != "fase" else v) for c, v in cols.items()}

    def salvar(self, caminho):
        caminho = Path(caminho)
        caminho.parent.mkdir(parents=True, exist_ok=True)
        with open(caminho, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(self.COLUNAS)
            for ln in self.linhas:
                w.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in ln])


def ler_csv(caminho):
    with open(caminho, encoding="utf-8") as f:
        r = csv.reader(f)
        cab = next(r)
        linhas = list(r)
    out = {}
    for i, c in enumerate(cab):
        col = [ln[i] for ln in linhas]
        out[c] = col if c == "fase" else np.array(col, dtype=float)
    return out


# ======================================================================
# Execução de uma sequência de trechos com o controlador
# ======================================================================

def executar(sim, ctrl, trechos, reg, acoes=None, x_d_fn=None):
    """Roda cada trecho (Reta/Parada) com o resolved-rate e registra tudo.

    acoes: dict {índice_do_trecho: função(sim)} chamada no FIM do trecho (pegar/soltar).
    x_d_fn: opcional, função(t_global, x_d, xd_d) -> (x_d, xd_d) para somar um alvo móvel.
    """
    acoes = acoes or {}
    for k, tr in enumerate(trechos):
        n = max(1, int(round(tr.T / sim.dt)))
        for i in range(n):
            x_d, xd_d = tr((i + 1) * sim.dt)
            if x_d_fn is not None:
                x_d, xd_d = x_d_fn(sim.t, x_d, xd_d)
            qd_cmd, e, lam = ctrl(sim.q(), sim.x(), x_d, xd_d)
            qd_lim, escala, paradas = limitar(qd_cmd, sim.q(), sim.dt)
            sim.passo(qd_lim)
            reg.anotar(sim, qd_lim, x_d, xd_d, e, lam, escala, paradas, tr.rotulo)
        if k in acoes:
            acoes[k](sim)


# ======================================================================
# Gravação de vídeo (frames limpos; textos entram na montagem do vídeo)
# ======================================================================

class Camera:
    def __init__(self, lookat, distancia, azimute, elevacao):
        self.lookat, self.distancia, self.azimute, self.elevacao = lookat, distancia, azimute, elevacao

    def aplicar(self, cam):
        cam.lookat[:] = self.lookat
        cam.distance, cam.azimuth, cam.elevation = self.distancia, self.azimute, self.elevacao


class Gravador:
    """Grava frames a 30 fps durante a simulação, com rastro da ponta e caminho desejado."""

    def __init__(self, sim, arquivo, camera, largura=1920, altura=1080, fps=30,
                 caminho_desejado=None, cor_caminho=(0.15, 0.55, 0.95, 0.9), rastro=True, z_desenho=None):
        import imageio.v2 as imageio
        self.sim = sim
        self.renderer = mujoco.Renderer(sim.m, altura, largura)
        self.cam = mujoco.MjvCamera()
        self.camera = camera
        self.video = imageio.get_writer(str(arquivo), fps=fps, codec="libx264", quality=9,
                                        macro_block_size=8, ffmpeg_log_level="error")
        self.periodo = 1.0 / fps
        self.proximo = sim.t
        self.tempos = []
        self.qs = []
        self.arquivo = Path(arquivo)
        self.caminho = caminho_desejado          # array (N, 3) de pontos
        self.cor_caminho = cor_caminho
        self.rastro = [] if rastro else None
        self.opt = mujoco.MjvOption()
        self.extra = None                        # função(scn) para desenhar algo a mais (ex.: elipse)
        self.z_desenho = z_desenho               # vista de cima: projeta rastro/caminho acima do robô
        sim.ganchos.append(self)

    def _linha(self, scn, a, b, raio, rgba):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                            np.asarray(rgba, dtype=np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, raio, np.asarray(a, float), np.asarray(b, float))
        scn.ngeom += 1

    def __call__(self, sim):
        if self.rastro is not None and (not self.rastro or
                                        np.linalg.norm(self.rastro[-1] - sim.d.site_xpos[sim.sid]) > 0.004):
            self.rastro.append(sim.d.site_xpos[sim.sid].copy())
        if sim.t + 1e-9 < self.proximo:
            return
        self.proximo += self.periodo
        self.camera.aplicar(self.cam)
        self.renderer.update_scene(sim.d, self.cam, self.opt)
        scn = self.renderer.scene

        def z(p):
            if self.z_desenho is None:
                return p
            p = np.array(p, float)
            p[2] = self.z_desenho
            return p
        if self.caminho is not None:
            for a, b in zip(self.caminho[:-1:2], self.caminho[1::2]):     # tracejado
                self._linha(scn, z(a), z(b), 0.0025, self.cor_caminho)
        if self.rastro:
            pts = [z(p) for p in self.rastro[-400:]]
            for a, b in zip(pts[:-1], pts[1:]):
                self._linha(scn, a, b, 0.0035, (1.0, 0.45, 0.05, 1.0))
        if self.extra is not None:
            self.extra(scn)
        self.video.append_data(self.renderer.render())
        self.tempos.append(sim.t)
        self.qs.append(sim.q())

    def fechar(self):
        self.video.close()
        self.renderer.close()
        if self in self.sim.ganchos:
            self.sim.ganchos.remove(self)
        # tempo de simulação e q medido de cada quadro (usados na montagem do vídeo)
        np.savez(self.arquivo.with_suffix(".npz"), t=np.array(self.tempos), q=np.array(self.qs))
        return np.array(self.tempos)
