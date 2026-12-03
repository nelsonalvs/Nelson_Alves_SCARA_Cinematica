"""
Parte B — Cinemática inversa.

ikine(T_d)            analítica/geométrica (método principal)
todas_solucoes(T_d)   todas as soluções dentro dos limites, sem escolher
ikine_numerica(T_d)   numérica por DLS iterativo (usada para comparar)

Por que o SCARA tem solução fechada: J1 e J2 decidem (x, y) sozinhas (braço
planar de 2 elos), J3 decide z sozinha e J4 só gira a garra. Então:
  1. lei dos cossenos:  cos q2 = (x² + y² − L1² − L2²) / (2·L1·L2)
     -> q2 = ±acos(...)   (dois "cotovelos": +  e  −)
  2. q1 = atan2(y, x) − atan2(L2·sin q2, L1 + L2·cos q2)
  3. q3 = 0,92 − z
  4. q4 = φ − q1 − q2 (+2πk): como a J4 vai de −360° a +360°, quase todo φ tem
     DUAS voltas possíveis do punho.
Total: até 2 cotovelos × 2 voltas = 4 soluções.

Escolha: a solução válida mais perto da configuração atual (q_ref), com peso
maior nas juntas pesadas (J1, J2). Assim o robô não "troca de cotovelo" sem
necessidade nem dá uma volta inteira no punho.

Erros: pose fora do alcance, orientação que o SCARA não faz (ferramenta
inclinada) ou todas as soluções fora dos limites -> levanta IKErro dizendo o
motivo. Nunca devolve um q inválido em silêncio.
"""

import math

import numpy as np

from .fkine import fkine, pose_tarefa
from .jacobiana import jacobiana_tarefa
from .robo import HOME, L1, L2, NOMES, Q_MAX, Q_MIN, Z_PONTA_TOPO, dentro_dos_limites

PESOS = np.array([2.0, 1.5, 1.0, 0.3])   # J1 e J2 movem mais massa: trocar o cotovelo "custa" mais


class IKErro(ValueError):
    """Pose sem solução válida (motivo na mensagem)."""


def _envolver(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _alvo(T_d):
    T_d = np.asarray(T_d, dtype=float)
    if T_d.shape == (4,):                 # aceita também x = [x, y, z, φ]
        x, y, z, phi = T_d
        return x, y, z, phi
    R = T_d[:3, :3]
    if abs(R[2, 2] - 1.0) > 1e-6:
        incl = math.degrees(math.acos(np.clip(R[2, 2], -1, 1)))
        raise IKErro(f"orientação impossível: ferramenta inclinada {incl:.1f}° (o SCARA só gira em torno de z)")
    return T_d[0, 3], T_d[1, 3], T_d[2, 3], math.atan2(R[1, 0], R[0, 0])


def todas_solucoes(T_d, motivos=None):
    """Todas as soluções analíticas dentro dos limites (lista de arrays q)."""
    x, y, z, phi = _alvo(T_d)
    motivos = motivos if motivos is not None else []
    r2 = x * x + y * y
    c2 = (r2 - L1**2 - L2**2) / (2 * L1 * L2)
    if c2 > 1 + 1e-12:
        motivos.append(f"fora do alcance: r = {math.sqrt(r2) * 1000:.0f} mm > {(L1 + L2) * 1000:.0f} mm")
        return []
    if c2 < -1 - 1e-12:
        motivos.append(f"dentro do furo central: r = {math.sqrt(r2) * 1000:.0f} mm < {abs(L1 - L2) * 1000:.0f} mm")
        return []
    c2 = float(np.clip(c2, -1.0, 1.0))
    q3 = Z_PONTA_TOPO - z
    solucoes = []
    cotovelos = (1, -1) if c2 < 1.0 else (1,)          # esticado (q2 = 0): uma solução só
    for cot in cotovelos:
        q2 = cot * math.acos(c2)
        q1 = math.atan2(y, x) - math.atan2(L2 * math.sin(q2), L1 + L2 * math.cos(q2))
        q1 = _envolver(q1)
        base4 = _envolver(phi - q1 - q2)
        for volta in (0.0, 2 * math.pi, -2 * math.pi):
            q = np.array([q1, q2, q3, base4 + volta])
            if dentro_dos_limites(q):
                solucoes.append(q)
            elif volta == 0.0:
                fora = [f"{NOMES[i]}" for i in range(4) if not (Q_MIN[i] - 1e-9 <= q[i] <= Q_MAX[i] + 1e-9)]
                motivos.append(f"cotovelo {'+' if cot > 0 else '−'}: fora do limite de {', '.join(fora)}")
    return solucoes


def escolher(solucoes, q_ref):
    d = [float(np.sum(PESOS * np.abs(q - q_ref))) for q in solucoes]
    return solucoes[int(np.argmin(d))]


def ikine(T_d, q_ref=None):
    """q (4,) que leva a ponta à pose T_d (4×4 ou [x, y, z, φ]). Levanta IKErro se não houver."""
    q_ref = HOME if q_ref is None else np.asarray(q_ref, dtype=float)
    motivos = []
    sols = todas_solucoes(T_d, motivos)
    if not sols:
        raise IKErro("; ".join(dict.fromkeys(motivos)) or "sem solução")
    return escolher(sols, q_ref)


# Sementes para reiniciar o DLS: J1 em três setores × os dois cotovelos.
_SEMENTES = [np.array([math.radians(a), math.radians(b), 0.1, 0.0])
             for a in (-90, 0, 90) for b in (90, -90)]


def ikine_numerica(T_d, q0=None, lam=0.02, tol=1e-10, max_iter=200, reiniciar=True):
    """DLS iterativo com reinícios. Devolve (q, iterações totais, convergiu).

    Uma descida só, partindo do home, falhava em ~19 % das poses do teste de ida e
    volta: o passo vai pelo caminho mais curto no espaço da tarefa, a J1 encosta
    no limite de ±132° e o corte (clip) prende o método ali. Com reinícios a
    partir de sementes espalhadas, ele tenta de novo por outro lado.
    """
    q0 = HOME if q0 is None else np.asarray(q0, dtype=float)
    total = 0
    for semente in [q0] + (_SEMENTES if reiniciar else []):
        q, it, ok = _dls(T_d, semente, lam, tol, max_iter)
        total += it
        if ok:
            return q, total, True
    return q, total, False


def _dls(T_d, q0, lam, tol, max_iter):
    """Uma descida DLS:  Δq = Jᵀ (J Jᵀ + λ² I)⁻¹ e."""
    x_d = np.array(_alvo(T_d))
    q = np.asarray(q0, dtype=float).copy()
    for it in range(1, max_iter + 1):
        e = x_d - pose_tarefa(q)
        e[3] = _envolver(e[3])
        if np.linalg.norm(e) < tol:
            return q, it - 1, True
        J = jacobiana_tarefa(q)
        dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(4), e)
        q = np.clip(q + dq, Q_MIN, Q_MAX)
    e = x_d - pose_tarefa(q)
    e[3] = _envolver(e[3])
    return q, max_iter, bool(np.linalg.norm(e) < tol)


def erro_pose(T_a, T_b):
    """(erro de posição em m, erro de orientação em graus) entre duas poses 4×4."""
    from .fkine import erro_orientacao_graus
    return float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3])), erro_orientacao_graus(T_a[:3, :3], T_b[:3, :3])


__all__ = ["IKErro", "ikine", "ikine_numerica", "todas_solucoes", "escolher", "erro_pose", "fkine"]
