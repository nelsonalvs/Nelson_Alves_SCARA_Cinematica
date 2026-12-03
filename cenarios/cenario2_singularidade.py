"""
Cenário 2 — Passagem pela singularidade de fronteira (braço esticado, q2 = 0).

História da célula: a peça vermelha parou no fim da esteira, a 806 mm do eixo da J1,
fora do alcance (600 mm). O operador manda a garra em linha reta na direção dela.
A reta desejada sai de r = 360 mm, ATRAVESSA o círculo r = 600 mm (onde q2 = 0 e a
direção radial some) até r = 630 mm, espera e volta.

O mesmo trajeto é rodado duas vezes, com o mesmo K e os mesmos limites:
  pinv : q̇ = J⁺ (ẋ_d + K e)                         (pseudo-inversa pura)
  dls  : q̇ = Jᵀ (J Jᵀ + λ² I)⁻¹ (ẋ_d + K e),  λ = λ(σmin)  (ver ControladorRR)

Uso:  python cenarios/cenario2_singularidade.py [--video]
"""

import argparse
import math
import sys

import numpy as np

from comum import (DADOS, FIGURAS, RAIZ, Camera, ControladorRR, Gravador, Parada, Registro, Reta,
                   Simulador, executar, ler_csv)
from cinematica import HOME, ikine

ANG = math.atan2(-0.40, 0.70)          # direção da peça vermelha (−29,7°)
R_INI, R_FIM = 0.36, 0.63
Z = 0.91
V, A = 0.20, 0.50


def ponto(r):
    return np.array([r * math.cos(ANG), r * math.sin(ANG), Z, 0.0])


def trechos():
    a, b = ponto(R_INI), ponto(R_FIM)
    return [
        Parada(a, 0.5, "parado"),
        Reta(a, b, V, A, "ida: atravessa r = 600 mm"),
        Parada(b, 0.8, "alvo fora do alcance"),
        Reta(b, a, V, A, "volta"),
        Parada(a, 0.6, "parado"),
    ]


def rodar(metodo, video=False):
    q0 = ikine(ponto(R_INI), HOME)
    sim = Simulador("velocidade", q0=q0)
    grav = None
    if video:
        (RAIZ / "video" / "clipes").mkdir(parents=True, exist_ok=True)
        caminho = np.array([ponto(r)[:3] for r in np.linspace(R_INI, R_FIM, 60)])
        grav = Gravador(sim, RAIZ / "video" / "clipes" / f"cenario2_{metodo}.mp4",
                        Camera([0.36, -0.12, 0.90], 1.50, 90, -68), caminho_desejado=caminho,
                        z_desenho=1.40)
    reg = Registro()
    executar(sim, ControladorRR(metodo), trechos(), reg)
    if grav:
        np.save(RAIZ / "video" / "clipes" / f"cenario2_{metodo}_tempos.npy", grav.fechar())
    reg.salvar(DADOS / f"cenario2_{metodo}.csv")


def instantes(d):
    """Instante em que a reta desejada cruza r = 600 mm (ida e volta)."""
    rd = np.hypot(d["xd"], d["yd"])
    cruz = np.where(np.diff(np.sign(rd - 0.6)) != 0)[0]
    return [d["t"][k] for k in cruz]


def figuras():
    from graficos import figura_comparacao, figura_mapa, figura_tres_paineis
    dp = ler_csv(DADOS / "cenario2_pinv.csv")
    dd = ler_csv(DADOS / "cenario2_dls.csv")
    cr = instantes(dd)
    crit = [(cr[0], "desejado cruza r = 600 mm"), (cr[1], "volta para dentro")]
    figura_tres_paineis(dp, "Cenário 2 — pseudo-inversa pura atravessando a singularidade (dados do MuJoCo)",
                        FIGURAS / "cenario2_pinv_tres_paineis.png", crit, qd_lim_pct=118)
    figura_tres_paineis(dd, "Cenário 2 — DLS com λ(σmin) atravessando a singularidade (dados do MuJoCo)",
                        FIGURAS / "cenario2_dls_tres_paineis.png", crit, qd_lim_pct=118)
    figura_comparacao(dp, dd, "Cenário 2 — pseudo-inversa × DLS no mesmo trajeto (mesmas escalas)",
                      FIGURAS / "cenario2_comparacao.png", crit)
    figura_mapa([(dd["xd"], dd["yd"], "#191919", "desejado", "--"),
                 (dp["x"], dp["y"], "#f47230", "pseudo-inversa", "-"),
                 (dd["x"], dd["y"], "#257de0", "DLS", "-")],
                "Cenário 2 sobre o mapa de w", FIGURAS / "cenario2_mapa_w.png",
                objetos=[("peça vermelha (806 mm)", (0.70, -0.40), "s", "#dc3c3d")],
                lim=((-0.05, 0.75), (-0.55, 0.25)))
    return dp, dd, cr


def resumo(dp, dd, cr):
    print(f"Desejado cruza r = 600 mm em t = {cr[0]:.2f} s e volta em t = {cr[1]:.2f} s")
    for nome, d in (("pseudo-inversa", dp), ("DLS", dd)):
        pct = np.max(np.abs(np.vstack([d[f"qd{i}"] / v for i, v in zip(range(1, 5), (13.08, 13.08, 1.1, 34.9))])), axis=0)
        perto = (d["t"] > cr[0] - 0.6) & (d["t"] < cr[1] + 0.6)
        dentro = np.hypot(d["xd"], d["yd"]) < 0.598
        print(f"{nome:>15}: pico |q̇| = {100 * pct.max():5.1f} % de q̇máx (J2: {np.abs(d['qd2']).max():.2f} rad/s);"
              f" passos saturados {int(np.sum(d['escala'] > 1)):4d};"
              f" ‖e‖ máx com alvo alcançável {1000 * d['e_pos'][dentro].max():6.1f} mm;"
              f" w mín {d['w'][perto].min():.4f}; q2 mín/máx {math.degrees(d['q2'].min()):+.1f}°/{math.degrees(d['q2'].max()):+.1f}°;"
              f" r máx {1000 * np.hypot(d['x'], d['y']).max():.1f} mm; ‖e‖ final {1000 * d['e_pos'][-1]:.2f} mm")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--so-figuras", action="store_true")
    a = ap.parse_args()
    if not a.so_figuras:
        for metodo in ("pinv", "dls"):
            rodar(metodo, a.video)
    resumo(*figuras())


if __name__ == "__main__":
    main()
