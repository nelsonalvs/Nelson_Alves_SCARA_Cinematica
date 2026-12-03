"""
Parte A — Cinemática direta por Denavit-Hartenberg PADRÃO (convenção de Spong / Corke):

    A_i = Rz(θ_i) · Tz(d_i) · Tx(a_i) · Rx(α_i)

Tabela DH (q = [q1, q2, q3, q4] são os valores das juntas no MuJoCo):

    i | θ_i     | d_i        | a_i  | α_i | junta
    1 | q1      | D1 = 0,08  | L1   | 0   | R (ombro)
    2 | q2      | 0          | L2   | π   | R (cotovelo)  -> z passa a apontar para BAIXO
    3 | 0       | q3         | 0    | 0   | P (fuso: q3 > 0 desce)
    4 | −q4     | D4 = 0,22  | 0    | 0   | R (punho)

    T(q) = T_base · A1 · A2 · A3 · A4 · T_ferr
    T_base = Tz(1,06)  (referencial {0} no topo da base, sobre o eixo da J1)
    T_ferr = Rx(π)     (volta o z da ferramenta para cima, igual ao site "ponta" do MuJoCo)

Por que α2 = π, θ4 = −q4 e T_ferr = Rx(π)?
    Com α2 = π o eixo z_2 aponta para baixo, então d3 = q3 positivo DESCE a garra,
    exatamente como a J3 do MuJoCo (axis = 0 0 −1). Mas aí o eixo z_3 da J4 também
    aponta para baixo, enquanto no MuJoCo a J4 gira em torno de +z: girar +q4 em
    torno de +z é girar −q4 em torno de −z, daí θ4 = −q4. No fim, Rx(π) desfaz a
    inversão para a orientação calculada ser a mesma do site "ponta".
    Resultado fechado (útil para conferir à mão):
        x = L1·cos q1 + L2·cos(q1+q2)
        y = L1·sin q1 + L2·sin(q1+q2)
        z = 0,92 − q3
        R = Rz(q1 + q2 + q4)
"""

import math

import numpy as np

from .robo import D1, D4, L1, L2, Z_J1


def rotx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


def transl(x, y, z):
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


def dh(theta, d, a, alpha):
    """Matriz homogênea de um elo, DH padrão: Rz(θ)·Tz(d)·Tx(a)·Rx(α)."""
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array([
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0.0, sa, ca, d],
        [0.0, 0.0, 0.0, 1.0],
    ])


T_BASE = transl(0.0, 0.0, Z_J1)
T_FERR = rotx(math.pi)


def tabela_dh(q):
    """Linhas (θ, d, a, α) da tabela DH para a configuração q."""
    q1, q2, q3, q4 = q
    return [
        (q1, D1, L1, 0.0),
        (q2, 0.0, L2, math.pi),
        (0.0, q3, 0.0, 0.0),
        (-q4, D4, 0.0, 0.0),
    ]


def referenciais(q):
    """Lista [T_0, T_1, T_2, T_3, T_4] no mundo (T_0 = base). Usada pela jacobiana."""
    Ts = [T_BASE.copy()]
    for linha in tabela_dh(q):
        Ts.append(Ts[-1] @ dh(*linha))
    return Ts


def fkine(q):
    """Pose 4×4 da ponta da garra no referencial do mundo do MuJoCo."""
    return referenciais(q)[-1] @ T_FERR


def pose_tarefa(q):
    """Coordenadas de tarefa x = [x, y, z, φ] (φ = giro da garra em torno de z)."""
    T = fkine(q)
    return np.array([T[0, 3], T[1, 3], T[2, 3], math.atan2(T[1, 0], T[0, 0])])


def erro_orientacao_graus(R_calc, R_sim):
    """Ângulo (graus) da rotação R_calcᵀ·R_sim: 0 quando as duas orientações coincidem."""
    R = R_calc.T @ R_sim
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return math.degrees(math.acos(c))
