"""
Cenário 3 (do aluno) — Pegar a peça com a esteira ANDANDO (conveyor tracking).

Ligado à aplicação da AB1 (célula de embalagem): na linha real a esteira não para
para o robô pegar a peça. A peça azul anda a v_e = 0,12 m/s em +x. O robô:
  1. sai do repouso e "alcança" a peça (mistura suave entre o repouso e o alvo móvel);
  2. acompanha a peça (mesma velocidade da esteira) enquanto desce a J3;
  3. pega, sobe ainda acompanhando, e leva até a vaga na caixa.

Por que precisa de controle de VELOCIDADE: o alvo nunca está parado. Uma IK ponto a
ponto daria uma escada de posições; com o resolved-rate a velocidade da esteira
entra direto como feedforward (ẋ_d = v_e), e o erro de rastreamento fica perto de zero.
Para mostrar isso, o mesmo roteiro roda sem feedforward (só K·e): aí sobra um erro
de seguimento ≈ v_e / K = 0,12 / 20 = 6 mm, e a garra desce fora do centro da peça.

O que revelou: existe uma JANELA de pega. A peça sai do alcance (r > 600 mm) em
x = 0,447 m; com este roteiro a pega termina em x ≈ 0,28 m, então a esteira poderia
ir no máximo a ≈ 0,16 m/s. E w cai enquanto a peça se afasta: perto do fim da
janela o robô fica mais "fraco" na direção radial, justo a direção em que a peça foge.

Uso:  python cenarios/cenario3_esteira.py [--video]
"""

import argparse
import math
import sys

import numpy as np

from comum import (DADOS, FIGURAS, RAIZ, Camera, ControladorRR, Gravador, Registro, Simulador,
                   envolver, ler_csv, limitar)
from cinematica import HOME, R_MAX, pose_tarefa

V_ESTEIRA = 0.12
X0_PECA, Y_PECA, Z_PECA = -0.20, -0.40, 0.806
Z_ALTO, Z_SOLTA = 0.91, 0.78
VAGA = (0.24, 0.42)
X_SAI = math.sqrt(R_MAX**2 - Y_PECA**2)          # 0,447 m: a partir daqui a peça está fora do alcance
T_SAI = (X_SAI - X0_PECA) / V_ESTEIRA


def suave(s):
    s = min(max(s, 0.0), 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5, (30 * s**2 - 60 * s**3 + 30 * s**4)


def peca(t, z=Z_ALTO):
    """Posição e velocidade da peça pela 'régua' da esteira (encoder da esteira)."""
    return np.array([X0_PECA + V_ESTEIRA * t, Y_PECA, z, 0.0]), np.array([V_ESTEIRA, 0.0, 0.0, 0.0])


def fixo(p):
    p = np.asarray(p, float)
    return lambda t: (p.copy(), np.zeros(4))


def mistura(a, b, t0, T):
    """De a(t) para b(t) em T segundos: x = (1−s)a + s b,  ẋ = (1−s)ȧ + s ḃ + ṡ(b − a)."""
    def f(t):
        s, ds = suave((t - t0) / T)
        xa, va = a(t)
        xb, vb = b(t)
        return (1 - s) * xa + s * xb, (1 - s) * va + s * vb + (ds / T) * (xb - xa)
    return f


def roteiro():
    """Lista de fases (rótulo, t_ini, t_fim, função x_d(t), ação no fim)."""
    x_home = pose_tarefa(HOME)
    fases = []
    t = 0.0

    def add(rot, T, fn, acao=None):
        nonlocal t
        fases.append((rot, t, t + T, fn, acao))
        t += T

    add("esteira ligada", 0.5, fixo(x_home))
    add("alcança a peça (mistura)", 2.0, mistura(fixo(x_home), peca, 0.5, 2.0))
    t_desce = t
    add("acompanha e desce", 0.9, lambda tt: _desce(tt, t_desce, 0.9, Z_ALTO, Z_PECA), "pegar")
    t_sobe = t
    add("acompanha e sobe", 0.6, lambda tt: _desce(tt, t_sobe, 0.6, Z_PECA, Z_ALTO))
    t_leva = t
    vaga_alto = np.array([*VAGA, Z_ALTO, 0.0])
    add("leva até a caixa", 2.2, mistura(peca, fixo(vaga_alto), t_leva, 2.2))
    t_d = t
    add("desce na caixa", 0.8, mistura(fixo(vaga_alto), fixo([*VAGA, Z_SOLTA, 0.0]), t_d, 0.8), "soltar")
    t_s = t
    add("sobe", 0.8, mistura(fixo([*VAGA, Z_SOLTA, 0.0]), fixo(vaga_alto), t_s, 0.8))
    add("fim", 0.6, fixo(vaga_alto))
    return fases


def _desce(t, t0, T, z0, z1):
    s, ds = suave((t - t0) / T)
    x, v = peca(t)
    x[2] = z0 + s * (z1 - z0)
    v[2] = (ds / T) * (z1 - z0)
    return x, v


def rodar(feedforward=True, video=False, sufixo=""):
    sim = Simulador("velocidade", q0=HOME)
    # peça azul no começo da esteira; as outras ficam paradas
    a, _ = sim._qadr("peca1")
    sim.d.qpos[a:a + 3] = (X0_PECA, Y_PECA, Z_PECA)
    import mujoco
    mujoco.mj_forward(sim.m, sim.d)
    sim.esteira_v = V_ESTEIRA
    sim.pecas_na_esteira = {"peca1"}
    grav = None
    if video:
        (RAIZ / "video" / "clipes").mkdir(parents=True, exist_ok=True)
        grav = Gravador(sim, RAIZ / "video" / "clipes" / f"cenario3{sufixo}.mp4",
                        Camera([0.15, -0.05, 0.85], 1.85, 160, -36))
    ctrl = ControladorRR("dls", feedforward=feedforward)
    reg = Registro()
    pos_peca = []
    for rot, t0, t1, fn, acao in roteiro():
        n = int(round((t1 - t0) / sim.dt))
        for _ in range(n):
            x_d, xd_d = fn(sim.t + sim.dt)
            qd_cmd, e, lam = ctrl(sim.q(), sim.x(), x_d, xd_d)
            qd_lim, escala, paradas = limitar(qd_cmd, sim.q(), sim.dt)
            sim.passo(qd_lim)
            reg.anotar(sim, qd_lim, x_d, xd_d, e, lam, escala, paradas, rot)
            pos_peca.append(sim.posicao_peca("peca1"))
        if acao == "pegar":
            # offset entre a garra e o centro da peça no instante da pega (mm)
            off = sim.x()[:2] - sim.posicao_peca("peca1")[:2]
            print(f"   {'com' if feedforward else 'sem'} feedforward: garra a {1000 * np.linalg.norm(off):.1f} mm do centro da peça na pega")
            sim.pegar("peca1")
        elif acao == "soltar":
            sim.soltar()
    if grav:
        np.save(RAIZ / "video" / "clipes" / f"cenario3{sufixo}_tempos.npy", grav.fechar())
    reg.salvar(DADOS / f"cenario3{sufixo}.csv")
    np.savetxt(DADOS / f"cenario3{sufixo}_peca.csv", np.array(pos_peca), delimiter=",",
               header="x_peca,y_peca,z_peca", comments="", fmt="%.6f")
    _ = envolver


def _fases(d):
    f = d["fase"]
    out, ini = [], 0
    for k in range(1, len(f) + 1):
        if k == len(f) or f[k] != f[ini]:
            out.append((d["t"][ini], d["t"][k - 1], f[ini]))
            ini = k
    return out


def figuras():
    import estilo
    import matplotlib.pyplot as plt
    from graficos import figura_mapa, figura_tres_paineis
    d = ler_csv(DADOS / "cenario3.csv")
    s = ler_csv(DADOS / "cenario3_semff.csv")
    fases = _fases(d)
    ini = [f for f in fases if f[2].startswith("acompanha e desce")][0]
    fim = [f for f in fases if f[2].startswith("acompanha e sobe")][0]
    crit = [(ini[0], "começa a acompanhar"), (ini[1], "pega"), (T_SAI, "peça sairia do alcance")]
    figura_tres_paineis(d, "Cenário 3 — pegar a peça com a esteira andando a 0,12 m/s (dados do MuJoCo)",
                        FIGURAS / "cenario3_tres_paineis.png", crit, fases)
    figura_mapa([(d["xd"], d["yd"], "#191919", "desejado", "--"), (d["x"], d["y"], "#f47230", "medido", "-"),
                 (X0_PECA + V_ESTEIRA * d["t"][d["t"] < T_SAI + 0.5], np.full(int(np.sum(d["t"] < T_SAI + 0.5)), Y_PECA),
                  "#00b894", "caminho da peça", ":")],
                "Cenário 3 sobre o mapa de w", FIGURAS / "cenario3_mapa_w.png",
                objetos=[("peça sai do alcance", (X_SAI, Y_PECA), "o", "#dc3c3d"), ("vaga", VAGA, "X", "#6a4ce2")])
    # complemento: com × sem feedforward durante o acompanhamento
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    m = (d["t"] >= ini[0] - 0.3) & (d["t"] <= fim[1] + 0.2)
    ax.plot(d["t"][m], 1000 * d["e_pos"][m], color=estilo.COR_DLS, label="com feedforward  ẋ_d = v_esteira")
    ax.plot(s["t"][m], 1000 * s["e_pos"][m], color=estilo.COR_PINV, label="sem feedforward (só K·e)")
    ax.axhline(1000 * V_ESTEIRA / 20, color=estilo.COR_LIMITE, ls=":", lw=1)
    ax.text(d["t"][m][0], 1000 * V_ESTEIRA / 20 + 0.2, " v/K = 6 mm", fontsize=8, color=estilo.COR_LIMITE)
    for t_, r_ in ((ini[0], "começa a acompanhar"), (ini[1], "pega")):
        ax.axvline(t_, color=estilo.COR_CRITICO, lw=1)
        ax.text(t_, 17.5, f" {r_}", color=estilo.COR_CRITICO, fontsize=7.5, va="top")
    ax.set_ylim(0, 18)
    ax.set_xlabel("tempo [s]")
    ax.set_ylabel("‖e‖ [mm]")
    ax.set_title("Cenário 3 — erro de rastreamento da peça: com × sem feedforward de velocidade")
    ax.legend(loc="center right")
    fig.savefig(FIGURAS / "cenario3_feedforward.png")
    plt.close(fig)
    return d, s, fases


def resumo(d, s, fases):
    ini = [f for f in fases if f[2].startswith("acompanha e desce")][0]
    fim = [f for f in fases if f[2].startswith("acompanha e sobe")][0]
    m = (d["t"] >= ini[0]) & (d["t"] <= fim[1])
    x_pega = X0_PECA + V_ESTEIRA * fim[1]
    print(f"Acompanhamento de {ini[0]:.2f} s a {fim[1]:.2f} s (peça de x = {X0_PECA + V_ESTEIRA * ini[0]:.3f} a {x_pega:.3f} m)")
    print(f"  ‖e‖ máx com feedforward {1000 * d['e_pos'][m].max():.2f} mm; sem feedforward {1000 * s['e_pos'][m].max():.2f} mm")
    print(f"  w durante o acompanhamento: {d['w'][m].max():.4f} -> {d['w'][m].min():.4f}")
    print(f"  peça sai do alcance em x = {X_SAI:.3f} m (t = {T_SAI:.2f} s); folga {T_SAI - fim[1]:.2f} s")
    print(f"  esteira máx para este roteiro: {(X_SAI - X0_PECA) / fim[1]:.3f} m/s")
    print(f"  pico de |q̇| {[round(float(np.abs(d[f'qd{i}']).max()), 2) for i in range(1, 5)]}; escala > 1: {int(np.sum(d['escala'] > 1))}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--so-figuras", action="store_true")
    a = ap.parse_args()
    if not a.so_figuras:
        rodar(True, a.video)
        rodar(False, False, "_semff")
    resumo(*figuras())


if __name__ == "__main__":
    main()
