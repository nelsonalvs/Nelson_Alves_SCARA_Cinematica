"""
Parte C.2 e C.3 — Singularidades e manipulabilidade.

Gera:
  figuras/parteC_mapa_w.png      mapa de w(q1, q2) e o mesmo mapa visto de cima (plano xy)
  figuras/parteC_elipses.png     elipse de velocidade linear em 3 configurações
  figuras/dados/parteC_mapa_w.csv, parteC_metricas_q2.csv
  video/clipes/parteC_singularidade.mp4   (com --video) braço esticando até J2 = 0, com a elipse na ponta

Singularidades (det J = −L1·L2·sin q2 = 0):
  q2 = 0      braço esticado, r = L1 + L2 = 600 mm  -> FRONTEIRA externa do espaço de trabalho.
              Some a direção RADIAL: J1 e J2 só conseguem mover a ponta na tangente.
  q2 = ±180°  braço dobrado sobre si, r = |L1 − L2| = 50 mm -> fronteira interna; NÃO é
              alcançável, porque a J2 para em ±150° (r mínimo real = 163 mm).
  Estrutural  na J 6×4 as linhas ωx, ωy são sempre zero: o SCARA nunca inclina a ferramenta
              (posto ≤ 4 em qualquer q). Não é uma singularidade "de configuração": é da arquitetura.
  Não há singularidade interna: J3 (z) e J4 (giro) têm ganho constante e independem de q1, q2.

Uso:  python analises/parteC_singularidades.py [--video]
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
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle, Ellipse  # noqa: E402

from cinematica import (L1, L2, Q_MAX, Q_MIN, R_MAX, R_MIN, elipse_velocidade, fkine,  # noqa: E402
                        metricas, referenciais, w_xy_alcancavel)

FIG = RAIZ / "figuras"
DADOS = FIG / "dados"
AZUL_SEQ = LinearSegmentedColormap.from_list("azul", ["#f4f8fd", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])

# As três configurações dos elipsoides (J1 = −45°, como o repouso)
CONFIGS = [
    ("bem condicionada", math.radians(130), "#00b894"),
    ("intermediária", math.radians(60), "#f2a600"),
    ("perto da singularidade", math.radians(5), "#f47230"),
]


def mapa_w(n=361):
    q1 = np.linspace(Q_MIN[0], Q_MAX[0], n)
    q2 = np.linspace(-math.pi, math.pi, n)
    W = np.array([[metricas([a, b, 0, 0])[0] for a in q1] for b in q2])
    return q1, q2, W


def figura_mapa():
    q1, q2, W = mapa_w()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 4.3), gridspec_kw={"width_ratios": [1.15, 1]})

    im = a1.pcolormesh(np.degrees(q1), np.degrees(q2), W, cmap=AZUL_SEQ, shading="auto", rasterized=True)
    a1.axhspan(150, 180, color="#bdbdbd", alpha=0.85, lw=0)
    a1.axhspan(-180, -150, color="#bdbdbd", alpha=0.85, lw=0)
    a1.text(0, 165, "fora do limite da J2 (|q2| > 150°)", ha="center", va="center", fontsize=8, color="#333")
    a1.text(70, -163, "fora do limite da J2", ha="center", va="center", fontsize=8, color="#333")
    a1.axhline(0, color="#dc3c3d", lw=1.6, ls="--")
    a1.text(128, -6, "singular: q2 = 0 (braço esticado)", color="#dc3c3d", fontsize=8.5, va="top", ha="right",
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
    for y in (180, -180):
        a1.axhline(y, color="#dc3c3d", lw=1.6, ls=":")
    a1.text(-128, -177, "q2 = ±180° (singular, inalcançável)", color="#dc3c3d", fontsize=7.5, va="bottom")
    for nome, b, cor in CONFIGS:
        a1.plot(-45, math.degrees(b), "o", ms=8, mfc=cor, mec="white", mew=1.5)
        a1.annotate(nome, (-45, math.degrees(b)), xytext=(8, 0), textcoords="offset points",
                    fontsize=8, va="center", color="#191919")
    a1.set_xlabel("q1 [°]")
    a1.set_ylabel("q2 [°]")
    a1.set_title("(a) w(q1, q2): só depende de q2")
    a1.set_xlim(-132, 132)
    a1.set_ylim(-180, 180)
    a1.set_yticks(range(-180, 181, 60))
    cb = fig.colorbar(im, ax=a1, pad=0.02)
    cb.set_label("w = √det(J Jᵀ)  [m²/rad²]")

    # (b) mesmo mapa no plano xy: w = L1 L2 |sin q2| com q2 tirado do raio
    xs = np.linspace(-0.65, 0.65, 400)
    X, Y = np.meshgrid(xs, xs)
    # só pinta o ponto se alguma configuração DENTRO dos limites de J1 e J2 chega nele (w_xy_alcancavel):
    # atrás do robô só se chega com o cotovelo dobrado (como na figura do espaço de trabalho da AB1).
    Wxy = w_xy_alcancavel(X, Y)
    a2.pcolormesh(X, Y, Wxy, cmap=AZUL_SEQ, shading="auto", vmin=0, vmax=W.max(), rasterized=True)
    a2.add_patch(Circle((0, 0), R_MAX, fill=False, ec="#dc3c3d", lw=1.6, ls="--"))
    a2.add_patch(Circle((0, 0), R_MIN, fill=False, ec="#666666", lw=1.0, ls="-"))
    r90 = math.sqrt(L1**2 + L2**2)
    a2.add_patch(Circle((0, 0), r90, fill=False, ec="#191919", lw=0.8, ls=":"))
    a2.text(0.0, R_MAX + 0.025, "r = 600 mm: singular (fronteira)", ha="center", color="#dc3c3d", fontsize=8)
    a2.text(0.0, -0.075, "r mín = 163 mm\n(limite da J2)", ha="center", va="center", color="#444", fontsize=7.5)
    a2.text(r90 * 0.71, r90 * 0.71, "w máx (q2 = 90°)", fontsize=7.5, color="#191919", ha="center", va="center",
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    for a in (Q_MIN[0], Q_MAX[0]):
        a2.plot([R_MIN * math.cos(a), 0.62 * math.cos(a)], [R_MIN * math.sin(a), 0.62 * math.sin(a)], color="#999", lw=0.8)
    a2.plot(0, 0, "ko", ms=4)
    a2.text(-0.50, 0.0, "fora do\nalcance\n(J1 ±132°)", ha="center", va="center", color="#666", fontsize=7.5)
    a2.set_aspect("equal")
    a2.set_xlim(-0.66, 0.66)
    a2.set_ylim(-0.66, 0.66)
    a2.set_xlabel("x [m]")
    a2.set_ylabel("y [m]")
    a2.set_title("(b) o mesmo w visto de cima (z e φ não mudam w)")
    fig.suptitle("Manipulabilidade de velocidade linear no plano (J_xy)", fontweight="bold", y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "parteC_mapa_w.png")
    plt.close(fig)

    DADOS.mkdir(parents=True, exist_ok=True)
    with open(DADOS / "parteC_mapa_w.csv", "w", encoding="utf-8") as f:
        f.write("q1_deg,q2_deg,w\n")
        for i in range(0, len(q2), 4):
            for j in range(0, len(q1), 4):
                f.write(f"{math.degrees(q1[j]):.2f},{math.degrees(q2[i]):.2f},{W[i, j]:.6f}\n")


def desenhar_braco(ax, q, cor, rot=True):
    Ts = referenciais(q)
    pts = np.array([Ts[0][:3, 3], Ts[1][:3, 3], Ts[2][:3, 3]])
    ax.plot(pts[:, 0], pts[:, 1], "-", color="#9a9a9a", lw=7, solid_capstyle="round", zorder=2)
    ax.plot(pts[:, 0], pts[:, 1], "o", color="#5a5a5a", ms=6, zorder=3)
    p = fkine(q)[:3, 3]
    ax.plot(p[0], p[1], "o", color=cor, ms=5, zorder=5)
    return p


def figura_elipses():
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.9))
    escala = 0.35   # 1 m/s de velocidade da ponta por rad/s -> 0,35 m no desenho
    for ax, (nome, b, cor) in zip(axs, CONFIGS):
        q = np.array([math.radians(-45), b, 0, 0])
        p = desenhar_braco(ax, q, cor)
        sv, U = elipse_velocidade(q)
        ang = math.degrees(math.atan2(U[1, 0], U[0, 0]))
        ax.add_patch(Ellipse(p[:2], 2 * escala * sv[0], 2 * escala * sv[1], angle=ang,
                             fc=cor, ec=cor, alpha=0.30, lw=1.6, zorder=4))
        ax.add_patch(Ellipse(p[:2], 2 * escala * sv[0], 2 * escala * sv[1], angle=ang,
                             fc="none", ec=cor, lw=1.6, zorder=4))
        # direção radial (base -> ponta), a que some na singularidade
        u = p[:2] / np.linalg.norm(p[:2])
        ax.annotate("", xy=p[:2] + 0.12 * u, xytext=p[:2], arrowprops=dict(arrowstyle="->", color="#191919", lw=0.9))
        w, k, smin, _ = metricas(q)
        ax.set_title(f"{nome}\nq2 = {math.degrees(b):.0f}°", fontsize=9.5)
        ax.text(0.02, 0.02, f"w = {w:.4f}\nκ = {k:.1f}\nσmin = {smin:.4f} m/rad",
                transform=ax.transAxes, fontsize=8.5, va="bottom",
                bbox=dict(fc="white", ec="#c2c2c2", lw=0.6, boxstyle="round,pad=0.3"))
        ax.set_aspect("equal")
        ax.set_xlim(-0.12, 0.72)
        ax.set_ylim(-0.62, 0.30)
        ax.set_xlabel("x [m]")
        ax.plot(0, 0, "ks", ms=6)
    axs[0].set_ylabel("y [m]")
    fig.suptitle("Elipse de velocidade linear {J_xy q̇ : ‖q̇‖ ≤ 1 rad/s} na ponta (seta: direção radial)",
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "parteC_elipses.png")
    plt.close(fig)

    with open(DADOS / "parteC_metricas_q2.csv", "w", encoding="utf-8") as f:
        f.write("q2_deg,w,kappa,sigma_min,sigma_max\n")
        for g in range(0, 151):
            w, k, s, smax = metricas([0, math.radians(g), 0, 0])
            f.write(f"{g},{w:.6f},{k if np.isfinite(k) else 1e9:.4f},{s:.6f},{smax:.6f}\n")


def clipe_singularidade():
    """Braço sai de q2 = 90° e estica até q2 = 0, com a elipse de velocidade desenhada na ponta."""
    import mujoco
    from comum import Camera, Gravador, Simulador

    sim = Simulador("posicao", q0=np.array([math.radians(-30), math.radians(90), 0.0, 0.0]))
    out = RAIZ / "video" / "clipes"
    out.mkdir(parents=True, exist_ok=True)
    grav = Gravador(sim, out / "parteC_singularidade.mp4", Camera([0.30, -0.10, 0.92], 1.40, 90, -70), rastro=False)

    def extra(scn):
        """Elipse de velocidade como um elipsoide achatado logo acima da ponta."""
        sv, U = elipse_velocidade(sim.q())
        p = sim.d.site_xpos[sim.sid].copy()
        p[2] = 1.40          # acima da carcaça do braço 2, para aparecer na vista de cima
        esc = 0.35
        R = np.eye(3)
        R[:2, 0], R[:2, 1] = U[:, 0], U[:, 1]
        R[:, 2] = np.cross(R[:, 0], R[:, 1])
        if scn.ngeom < scn.maxgeom:
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                                np.array([max(esc * sv[0], 1e-3), max(esc * sv[1], 1e-3), 0.004]),
                                p, R.flatten(), np.array([1.0, 0.45, 0.05, 0.6], dtype=np.float32))
            scn.ngeom += 1

    grav.extra = extra
    tempos_marcas = []
    alvo = [math.radians(-30), math.radians(90), 0, 0]
    for q2g, dur, espera in ((90, 0.1, 1.5), (40, 2.5, 1.0), (10, 2.5, 1.0), (0.5, 2.0, 2.0)):
        q_ini = np.array(alvo, float)
        q_fim = np.array([math.radians(-30), math.radians(q2g), 0, 0])
        n = int(dur / sim.dt)
        for i in range(1, n + 1):
            s_ = i / n
            s_ = 10 * s_**3 - 15 * s_**4 + 6 * s_**5
            sim.passo(q_ini + s_ * (q_fim - q_ini))
        tempos_marcas.append((sim.t, q2g))
        for _ in range(int(espera / sim.dt)):
            sim.passo(q_fim)
        alvo = q_fim
    tempos = grav.fechar()
    np.save(out / "parteC_singularidade_tempos.npy", tempos)
    # q2 em cada quadro (para a montagem do vídeo)
    return tempos


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    figura_mapa()
    figura_elipses()
    print("Singularidades (det J = −L1·L2·sin q2):")
    print(f"  q2 = 0     -> fronteira externa, r = {R_MAX * 1000:.0f} mm; some a direção radial")
    print(f"  q2 = ±180° -> fronteira interna, r = {abs(L1 - L2) * 1000:.0f} mm; fora do limite (±150°), r mín real {R_MIN * 1000:.0f} mm")
    print("  estrutural: linhas ωx, ωy da J 6×4 sempre nulas (posto ≤ 4)")
    for nome, b, _ in CONFIGS:
        w, k, s, smax = metricas([math.radians(-45), b, 0, 0])
        print(f"  {nome:<24} q2 = {math.degrees(b):5.0f}°   w = {w:.4f}   κ = {k:6.2f}   σmin = {s:.4f}   σmax = {smax:.4f}")
    if args.video:
        clipe_singularidade()
    print("Figuras salvas em figuras/parteC_mapa_w.png e figuras/parteC_elipses.png")


if __name__ == "__main__":
    main()
