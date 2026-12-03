"""
Parte B — Múltiplas soluções da cinemática inversa, no simulador.

Alvo: a garra em cima da peça verde da esteira, (0,35; −0,40; 0,85) m, alinhada com x (φ = 0).
O SCARA chega lá de 4 jeitos: cotovelo + ou −, e para cada um a J4 em duas voltas
(q4 e q4 ± 360°, porque o punho vai de −360° a +360°).

Como o código escolhe: entre as soluções dentro dos limites, a mais perto da
configuração atual (distância ponderada, J1 e J2 pesam mais). Partindo do
repouso, ele escolhe o cotovelo + e a volta do punho mais curta.

Gera figuras/parteB_solucoes.png, figuras/dados/parteB_solucoes.csv e,
com --video, video/clipes/parteB_solucoes.mp4 (o robô passa pelas 4 soluções).
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "cenarios"))

import estilo  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402

from cinematica import HOME, IKErro, fkine, ikine, referenciais, todas_solucoes  # noqa: E402
from cinematica.fkine import transl  # noqa: E402
from cinematica.ikine import PESOS, erro_pose  # noqa: E402

ALVO = transl(0.35, -0.40, 0.85)
CORES = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]


def rotulos(sols):
    out = []
    for q in sols:
        cot = "cotovelo +" if q[1] > 0 else "cotovelo −"
        out.append(f"{cot}, J4 = {math.degrees(q[3]):+.0f}°")
    return out


def figura(sols, escolhida):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw={"width_ratios": [1, 1.1]})
    for k, q in enumerate(sols[::2] if len(sols) == 4 else sols):
        Ts = referenciais(q)
        pts = np.array([Ts[0][:3, 3], Ts[1][:3, 3], Ts[2][:3, 3]])
        cor = CORES[0] if q[1] > 0 else CORES[1]
        a1.plot(pts[:, 0], pts[:, 1], "-", color=cor, lw=6, alpha=0.75, solid_capstyle="round",
                label="cotovelo +" if q[1] > 0 else "cotovelo −")
        a1.plot(pts[:, 0], pts[:, 1], "o", color="#333", ms=5)
    a1.add_patch(plt.Rectangle((-0.25, -0.50), 1.20, 0.20, fc="#333", alpha=0.18, lw=0))
    a1.text(0.62, -0.47, "esteira", fontsize=8, color="#333")
    a1.plot(0.35, -0.40, "s", color="#00b894", ms=9, mec="white", label="alvo (peça verde)")
    a1.plot(0.70, -0.40, "s", color="#dc3c3d", ms=9, mec="white")
    a1.annotate("peça vermelha: r = 806 mm\nIKErro (fora do alcance)", (0.70, -0.40), xytext=(0.36, -0.12),
                fontsize=8, arrowprops=dict(arrowstyle="->", color="#666"))
    t = np.linspace(0, 2 * math.pi, 300)
    a1.plot(0.6 * np.cos(t), 0.6 * np.sin(t), "--", color="#999", lw=0.8)
    a1.plot(0, 0, "ks", ms=6)
    a1.set_aspect("equal")
    a1.set_xlim(-0.30, 0.85)
    a1.set_ylim(-0.65, 0.30)
    a1.set_xlabel("x [m]")
    a1.set_ylabel("y [m]")
    a1.set_title("Mesma pose da garra, dois cotovelos")
    a1.legend(loc="upper left")

    a2.axis("off")
    cab = ["solução", "J1", "J2", "J3", "J4", "distância"]
    linhas = []
    for k, q in enumerate(sols):
        dist = float(np.sum(PESOS * np.abs(q - HOME)))
        linhas.append([("► " if np.allclose(q, escolhida) else "") + rotulos([q])[0].split(",")[0] + f" ({k + 1})",
                       f"{math.degrees(q[0]):+.1f}°", f"{math.degrees(q[1]):+.1f}°", f"{q[2] * 1000:.0f} mm",
                       f"{math.degrees(q[3]):+.1f}°", f"{dist:.2f}"])
    tab = a2.table(cellText=linhas, colLabels=cab, loc="center", cellLoc="center",
                   colWidths=[0.30, 0.13, 0.13, 0.13, 0.15, 0.14])
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.7)
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor("#c2c2c2")
        if r == 0:
            cell.set_facecolor("#1F4E79")
            cell.set_text_props(color="white", fontweight="bold")
        elif np.allclose(sols[r - 1], escolhida):
            cell.set_facecolor("#e3f0fb")
    a2.set_title("As 4 soluções e a distância ao repouso (► = escolhida)")
    a2.text(0.5, 0.06, "distância = Σ pesoᵢ·|qᵢ − q_repouso,ᵢ|,  pesos (2; 1,5; 1; 0,3)",
            transform=a2.transAxes, ha="center", fontsize=8.5, color="#444")
    fig.tight_layout()
    fig.savefig(RAIZ / "figuras" / "parteB_solucoes.png")
    plt.close(fig)


def clipe(sols):
    from comum import Camera, Gravador, Simulador
    sim = Simulador("posicao", q0=HOME)
    out = RAIZ / "video" / "clipes"
    out.mkdir(parents=True, exist_ok=True)
    grav = Gravador(sim, out / "parteB_solucoes.mp4", Camera([0.25, -0.20, 0.90], 1.55, 130, -40), rastro=True)
    marcas = []
    q_at = HOME.copy()
    ordem = [s for s in sols]
    sim.passo(q_at)
    for _ in range(int(0.8 / sim.dt)):
        sim.passo(q_at)
    for k, q in enumerate(ordem):
        marcas.append((sim.t, k))
        n = int(2.6 / sim.dt)
        for i in range(1, n + 1):
            s = i / n
            s = 10 * s**3 - 15 * s**4 + 6 * s**5
            sim.passo(q_at + s * (q - q_at))
        for _ in range(int(1.4 / sim.dt)):
            sim.passo(q)
        q_at = q.copy()
    marcas.append((sim.t, -1))
    for _ in range(int(2.0 / sim.dt)):
        sim.passo(q_at)
    tempos = grav.fechar()
    np.save(out / "parteB_solucoes_tempos.npy", tempos)
    np.save(out / "parteB_solucoes_marcas.npy", np.array(marcas))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()
    sols = todas_solucoes(ALVO)
    sols.sort(key=lambda q: (-q[1], abs(q[3])))
    escolhida = ikine(ALVO, HOME)
    print("Alvo: (0,35; −0,40; 0,85) m, φ = 0  ->", len(sols), "soluções dentro dos limites")
    for k, (q, r) in enumerate(zip(sols, rotulos(sols))):
        ep, eo = erro_pose(fkine(q), ALVO)
        marca = "  <- escolhida (mais perto do repouso)" if np.allclose(q, escolhida) else ""
        print(f"  {k + 1}. {r:<26} q = [{', '.join(f'{v:+.3f}' for v in q)}]  erro {ep * 1000:.1e} mm{marca}")
    try:
        ikine(transl(0.70, -0.40, 0.85))
    except IKErro as e:
        print("Peça vermelha (0,70; −0,40):", e)
    figura(sols, escolhida)
    with open(RAIZ / "figuras" / "dados" / "parteB_solucoes.csv", "w", encoding="utf-8") as f:
        f.write("solucao,q1_deg,q2_deg,q3_mm,q4_deg,escolhida\n")
        for k, q in enumerate(sols):
            f.write(f"{k + 1},{math.degrees(q[0]):.3f},{math.degrees(q[1]):.3f},{q[2] * 1000:.2f},"
                    f"{math.degrees(q[3]):.3f},{int(np.allclose(q, escolhida))}\n")
    if args.video:
        clipe(sols)


if __name__ == "__main__":
    main()
