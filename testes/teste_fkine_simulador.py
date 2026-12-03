"""
Parte A — Validação da cinemática direta contra o simulador.

Para cada configuração (home, cada junta em cada limite e algumas aleatórias):
  1. o robô é LEVADO até lá pelos atuadores de posição, com física (não só "teleportado");
  2. depois de 1,5 s parado, lê-se o que o simulador mede: q (encoders) e a pose do site "ponta";
  3. compara-se fkine(q_medido) com a pose do simulador:
       erro de posição    = ‖p_calc − p_sim‖                       (mm)
       erro de orientação = ângulo de R_calcᵀ·R_sim                (graus)
Critério do enunciado: < 1 mm e < 0,5°.

Uso:  python testes/teste_fkine_simulador.py            (tabela + CSV)
      python testes/teste_fkine_simulador.py --video    (também grava o clipe do vídeo)
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cenarios"))

from cinematica import HOME, NOMES, Q_MAX, Q_MIN, erro_orientacao_graus, fkine, formatar  # noqa: E402
from comum import DADOS, RAIZ, Camera, Gravador, Simulador  # noqa: E402


def configuracoes(n_aleatorias=4, semente=7):
    cfgs = [("home", HOME.copy())]
    for i in range(4):
        for lim, nome in ((Q_MIN[i], "mín"), (Q_MAX[i], "máx")):
            q = HOME.copy()
            q[i] = lim
            cfgs.append((f"{NOMES[i]} {nome}", q))
    rng = np.random.default_rng(semente)
    for k in range(n_aleatorias):
        cfgs.append((f"aleatória {k + 1}", rng.uniform(Q_MIN, Q_MAX)))
    return cfgs


def suave(s):
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()

    sim = Simulador("posicao", q0=HOME)
    grav = None
    if args.video:
        (RAIZ / "video" / "clipes").mkdir(parents=True, exist_ok=True)
        grav = Gravador(sim, RAIZ / "video" / "clipes" / "parteA_fkine.mp4",
                        Camera([0.15, 0.0, 0.95], 2.0, 150, -30), rastro=False)

    linhas = []
    marcas = []      # (t_inicio_medida, índice) para a montagem do vídeo
    q_atual = HOME.copy()
    for k, (nome, q_cmd) in enumerate(configuracoes()):
        # vai até a configuração com um perfil suave (2 s) e espera 1,5 s parado
        n = int(2.0 / sim.dt)
        for i in range(1, n + 1):
            sim.passo(q_atual + suave(i / n) * (q_cmd - q_atual))
        for _ in range(int(1.5 / sim.dt)):
            sim.passo(q_cmd)
        q_atual = q_cmd.copy()
        q_med = sim.q()
        T_sim = sim.pose()
        T_calc = fkine(q_med)
        e_pos = np.linalg.norm(T_calc[:3, 3] - T_sim[:3, 3]) * 1000
        e_ori = erro_orientacao_graus(T_calc[:3, :3], T_sim[:3, :3])
        e_servo = np.abs(q_cmd - q_med)
        linhas.append((nome, q_cmd, q_med, T_sim[:3, 3], e_pos, e_ori, e_servo))
        marcas.append((sim.t, k))

    if grav:
        tempos = grav.fechar()
        np.save(RAIZ / "video" / "clipes" / "parteA_fkine_tempos.npy", tempos)
        np.save(RAIZ / "video" / "clipes" / "parteA_fkine_marcas.npy", np.array(marcas))

    # ---------- relatório ----------
    print(f"{'config':<13}{'J1':>7}{'J2':>7}{'J3':>8}{'J4':>7}   {'x':>7}{'y':>7}{'z':>7}   {'e_pos[mm]':>10}{'e_ori[°]':>10}")
    for nome, q_cmd, q_med, p, e_pos, e_ori, _ in linhas:
        qs = [formatar(i, q_cmd[i]) for i in range(4)]
        print(f"{nome:<13}{qs[0]:>7}{qs[1]:>7}{qs[2]:>8}{qs[3]:>7}   {p[0]:7.3f}{p[1]:7.3f}{p[2]:7.3f}   {e_pos:10.2e}{e_ori:10.2e}")
    ep = max(l[4] for l in linhas)
    eo = max(l[5] for l in linhas)
    es = np.max([l[6] for l in linhas], axis=0)
    print(f"\nmáximo: posição {ep:.2e} mm, orientação {eo:.2e}°  ->  {'PASSA' if ep < 1 and eo < 0.5 else 'FALHA'}")
    print("erro de servo máximo (|q_cmd − q_med|): " + ", ".join(
        f"{NOMES[i]} {es[i] * (1000 if i == 2 else 180 / math.pi):.3f}{' mm' if i == 2 else '°'}" for i in range(4)))

    DADOS.mkdir(parents=True, exist_ok=True)
    with open(DADOS / "parteA_validacao_fkine.csv", "w", encoding="utf-8") as f:
        f.write("config,q1_deg,q2_deg,q3_mm,q4_deg,x_sim_m,y_sim_m,z_sim_m,erro_pos_mm,erro_ori_deg,"
                "servo_q1_deg,servo_q2_deg,servo_q3_mm,servo_q4_deg\n")
        for nome, q_cmd, q_med, p, e_pos, e_ori, e_s in linhas:
            f.write(f"{nome},{math.degrees(q_med[0]):.3f},{math.degrees(q_med[1]):.3f},{q_med[2] * 1000:.3f},"
                    f"{math.degrees(q_med[3]):.3f},{p[0]:.6f},{p[1]:.6f},{p[2]:.6f},{e_pos:.3e},{e_ori:.3e},"
                    f"{math.degrees(e_s[0]):.4f},{math.degrees(e_s[1]):.4f},{e_s[2] * 1000:.4f},{math.degrees(e_s[3]):.4f}\n")
    assert ep < 1.0 and eo < 0.5


if __name__ == "__main__":
    main()
