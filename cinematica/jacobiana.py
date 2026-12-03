"""
Parte C — Jacobiana e manipulabilidade.

Três versões, todas no referencial do MUNDO e com a velocidade do ponto "ponta":

  jacobiana_geometrica(q)  6×4   [v; ω] = J q̇     (montada pelos referenciais DH)
  jacobiana_tarefa(q)      4×4   [vx, vy, vz, ωz]  (as 4 direções que um SCARA controla)
  jacobiana_xy(q)          2×2   [vx, vy] por [q̇1, q̇2]  (a única parte que muda com q)

Por que reduzir? Na 6×4 as linhas ωx e ωy são SEMPRE zero (os eixos de J1, J2 e
J4 são verticais), então o posto nunca passa de 4: o SCARA não inclina a
ferramenta. A tarefa útil tem 4 coordenadas, e a 4×4 é quadrada:

        | −L1 s1 − L2 s12   −L2 s12    0   0 |
  J  =  |  L1 c1 + L2 c12    L2 c12    0   0 |      det J = −L1·L2·sin q2
        |  0                 0        −1   0 |
        |  1                 1         0   1 |

Manipulabilidade de VELOCIDADE LINEAR: J3 só move z (ganho −1) e J4 não move a
ponta, então os valores singulares da parte linear (3×4) são os de J_xy mais um
"1" fixo em z. Toda a variação está em J_xy, e é nela que calculamos
w = √det(J Jᵀ) = L1·L2·|sin q2|, κ = σmax/σmin e σmin (todos em m/rad).
"""

import numpy as np

from .fkine import fkine, referenciais
from .robo import L1, L2, TIPOS

# dθ_i/dq_i de cada junta na tabela DH (θ4 = −q4 inverte o sinal da coluna 4)
_SINAL = np.array([1.0, 1.0, 1.0, -1.0])


def jacobiana_geometrica(q):
    """J 6×4 geométrica (linhas vx vy vz ωx ωy ωz), no mundo, pelo método dos eixos z_{i−1}."""
    Ts = referenciais(q)
    p_e = fkine(q)[:3, 3]
    J = np.zeros((6, 4))
    for i in range(4):
        z = Ts[i][:3, 2]          # eixo da junta i+1 = z do referencial anterior
        p = Ts[i][:3, 3]
        if TIPOS[i] == "R":
            J[:3, i] = np.cross(z, p_e - p)
            J[3:, i] = z
        else:
            J[:3, i] = z
        J[:, i] *= _SINAL[i]
    return J


def jacobiana_tarefa(q):
    """J 4×4 (vx, vy, vz, ωz): linhas 0, 1, 2 e 5 da geométrica."""
    return jacobiana_geometrica(q)[[0, 1, 2, 5], :]


def jacobiana_tarefa_analitica(q):
    """Mesma J 4×4 pela fórmula fechada (usada só para conferir)."""
    q1, q2 = q[0], q[1]
    s1, c1 = np.sin(q1), np.cos(q1)
    s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)
    return np.array([
        [-L1 * s1 - L2 * s12, -L2 * s12, 0.0, 0.0],
        [L1 * c1 + L2 * c12, L2 * c12, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [1.0, 1.0, 0.0, 1.0],
    ])


def jacobiana_xy(q):
    return jacobiana_tarefa(q)[:2, :2]


def metricas(q):
    """(w, κ, σmin, σmax) da manipulabilidade de velocidade linear no plano (J_xy)."""
    sv = np.linalg.svd(jacobiana_xy(q), compute_uv=False)
    smax, smin = sv[0], sv[-1]
    w = float(np.prod(sv))                       # = √det(J Jᵀ)
    kappa = float(smax / smin) if smin > 1e-12 else np.inf
    return w, kappa, float(smin), float(smax)


def elipse_velocidade(q):
    """Semieixos e direções da elipse de velocidade linear {J q̇ : ‖q̇‖ ≤ 1} no plano xy."""
    U, sv, _ = np.linalg.svd(jacobiana_xy(q))
    return sv, U          # semieixo k = sv[k] na direção U[:, k]
