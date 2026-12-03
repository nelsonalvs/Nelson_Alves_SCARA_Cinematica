"""
Parte C.1 — Jacobiana × diferenças finitas (e × a jacobiana do próprio MuJoCo).

Para várias configurações aleatórias compara três coisas:
  J_nossa   jacobiana_tarefa(q) (montada pelos referenciais DH)
  J_df      diferenças finitas CENTRAIS de pose_tarefa(q):  (x(q + h e_i) − x(q − h e_i)) / 2h
  J_mujoco  mj_jacSite do simulador (linhas vx, vy, vz, ωz)
e também a fórmula fechada (jacobiana_tarefa_analitica) e det J = −L1 L2 sin q2.

Uso:  python testes/teste_jacobiana.py
"""

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cinematica import (L1, L2, Q_MAX, Q_MIN, jacobiana_geometrica, jacobiana_tarefa,  # noqa: E402
                        jacobiana_tarefa_analitica, pose_tarefa)
from cinematica.ikine import _envolver  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]


def jac_diferencas_finitas(q, h=1e-6):
    J = np.zeros((4, 4))
    for i in range(4):
        dq = np.zeros(4)
        dq[i] = h
        d = pose_tarefa(q + dq) - pose_tarefa(q - dq)
        d[3] = _envolver(d[3])
        J[:, i] = d / (2 * h)
    return J


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    m = mujoco.MjModel.from_xml_path(str(RAIZ / "simulacao" / "cena_posicao.xml"))
    d = mujoco.MjData(m)
    sid = m.site("ponta").id
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

    rng = np.random.default_rng(11)
    margem = np.array([0.05, 0.05, 0.005, 0.05])
    Q = rng.uniform(Q_MIN + margem, Q_MAX - margem, size=(50, 4))
    e_df, e_mj, e_an, e_det, e_wxy = [], [], [], [], []
    linhas = []
    for q in Q:
        J = jacobiana_tarefa(q)
        Jdf = jac_diferencas_finitas(q)
        d.qpos[:4] = q
        mujoco.mj_forward(m, d)
        mujoco.mj_jacSite(m, d, jacp, jacr, sid)
        Jmj = np.vstack([jacp[:, :4], jacr[2:3, :4]])
        Jg = jacobiana_geometrica(q)
        e_df.append(np.abs(J - Jdf).max())
        e_mj.append(np.abs(J - Jmj).max())
        e_an.append(np.abs(J - jacobiana_tarefa_analitica(q)).max())
        e_det.append(abs(np.linalg.det(J) - (-L1 * L2 * np.sin(q[1]))))
        e_wxy.append(np.abs(Jg[3:5]).max())          # linhas ωx, ωy: têm que ser zero
        linhas.append((*q, e_df[-1], e_mj[-1], e_an[-1], e_det[-1]))

    print("50 configurações aleatórias, J 4×4 (vx, vy, vz, ωz) no referencial do mundo\n")
    print(f"max |J − J_diferenças_finitas| = {max(e_df):.2e}   (h = 1e-6, diferença central)")
    print(f"max |J − J_mujoco (mj_jacSite)| = {max(e_mj):.2e}")
    print(f"max |J − J_fórmula_fechada|    = {max(e_an):.2e}")
    print(f"max |det J − (−L1 L2 sin q2)|   = {max(e_det):.2e}")
    print(f"max |linhas ωx, ωy da J 6×4|    = {max(e_wxy):.2e}   (sempre zero: posto ≤ 4)")
    q = np.array([0.3, 0.8, 0.1, -0.5])
    np.set_printoptions(precision=4, suppress=True)
    print("\nexemplo q =", q)
    print("J nossa:\n", jacobiana_tarefa(q))
    print("J diferenças finitas:\n", jac_diferencas_finitas(q))

    out = RAIZ / "figuras" / "dados"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "parteC_jacobiana_vs_df.csv", "w", encoding="utf-8") as f:
        f.write("q1,q2,q3,q4,erro_max_df,erro_max_mujoco,erro_max_formula,erro_det\n")
        for ln in linhas:
            f.write(",".join(f"{v:.6g}" for v in ln) + "\n")
    assert max(e_df) < 1e-6 and max(e_mj) < 1e-9 and max(e_wxy) < 1e-12


if __name__ == "__main__":
    main()
