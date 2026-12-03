"""
Constantes do robô SCARA (base Epson LS6-B602S), em unidades SI.

Tudo aqui vem do MJCF da AB1 (simulacao/scara_ls6.xml) e da folha de dados da
Epson (manual "LS-B series" Rev.14, Apêndice A, tabela "LS6-B Specifications").

Referencial: o do MUNDO do MuJoCo (origem no piso, z para cima). A base do robô
fica sobre o pedestal; o eixo da J1 passa por x = y = 0.
"""

import math

import numpy as np

# ---------- geometria (m) ----------
L1 = 0.325          # braço 1: eixo J1 -> eixo J2 (Epson: Arm #1 = 325 mm)
L2 = 0.275          # braço 2: eixo J2 -> eixo J3/J4 (Epson: Arm #2 = 275 mm)
Z_J1 = 1.06         # altura do referencial {0}: topo da base, sobre o eixo da J1 (0,70 pedestal + 0,36)
D1 = 0.08           # do referencial {0} até o plano do braço 2 (z = 1,14 m)
D4 = 0.22           # da junta do punho até a ponta da garra (0,15 + 0,07)
Z_PONTA_TOPO = Z_J1 + D1 - D4   # altura da ponta com J3 = 0  -> 0,92 m

# ---------- juntas ----------
NOMES = ["J1", "J2", "J3", "J4"]
TIPOS = ["R", "R", "P", "R"]

# Limites de posição (rad, rad, m, rad) — iguais ao "range" do XML e ao catálogo
Q_MIN = np.array([-math.radians(132), -math.radians(150), 0.0, -2 * math.pi])
Q_MAX = np.array([+math.radians(132), +math.radians(150), 0.200, +2 * math.pi])

# Limites de velocidade (rad/s, rad/s, m/s, rad/s).
# A Epson dá a velocidade máxima COMBINADA de J1+J2 na ponta (7850 mm/s), não a de
# cada motor. Adotamos para J1 e J2 o mesmo teto angular: a velocidade que leva a
# ponta a 7,85 m/s com o braço esticado (7,85 / 0,600 = 13,08 rad/s ≈ 750 °/s).
V_PONTA_MAX = 7.85                      # m/s (J1+J2)
QD_MAX = np.array([V_PONTA_MAX / (L1 + L2),
                   V_PONTA_MAX / (L1 + L2),
                   1.100,                     # J3: 1100 mm/s
                   math.radians(2000)])       # J4: 2000 °/s = 34,9 rad/s

# Pose de repouso usada desde a AB1 (J1 = -45°, J2 = 90°): longe da singularidade J2 = 0
HOME = np.array([math.radians(-45), math.radians(90), 0.0, 0.0])

# Alcance radial (m) a partir do eixo da J1
R_MAX = L1 + L2                                                        # 0,600 (J2 = 0)
R_MIN = math.sqrt(L1**2 + L2**2 + 2 * L1 * L2 * math.cos(Q_MAX[1]))   # 0,163 (|J2| = 150°)


def formatar(i, valor):
    """Texto de uma junta: mm para a prismática, graus para as rotacionais."""
    return f"{valor * 1000:+.0f} mm" if TIPOS[i] == "P" else f"{math.degrees(valor):+.0f}°"


def dentro_dos_limites(q, folga=1e-9):
    q = np.asarray(q, dtype=float)
    return bool(np.all(q >= Q_MIN - folga) and np.all(q <= Q_MAX + folga))


def w_xy_alcancavel(X, Y):
    """w = L1 L2 |sin q2| em cada ponto (X, Y) da vista de cima; NaN onde a ponta não chega.

    Um ponto é alcançável se algum dos dois cotovelos (q2 = ±acos c2) cai dentro dos limites de J1 e J2.
    Atrás do robô (|ângulo| > 132°) só se chega com o cotovelo dobrado, por isso ali a região é recortada.
    """
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    r = np.hypot(X, Y)
    c2 = np.clip((r**2 - L1**2 - L2**2) / (2 * L1 * L2), -1, 1)
    q2a = np.arccos(c2)
    ok = np.zeros(r.shape, dtype=bool)
    for q2 in (q2a, -q2a):
        q1 = np.arctan2(Y, X) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
        q1 = (q1 + np.pi) % (2 * np.pi) - np.pi
        ok |= (q1 >= Q_MIN[0] - 1e-9) & (q1 <= Q_MAX[0] + 1e-9) & (np.abs(q2) <= Q_MAX[1] + 1e-9)
    ok &= (r <= R_MAX) & (r >= R_MIN)
    return np.where(ok, L1 * L2 * np.sqrt(1 - c2**2), np.nan)
