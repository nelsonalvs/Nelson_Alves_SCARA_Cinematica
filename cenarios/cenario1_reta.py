"""
Cenário 1 — Movimento cartesiano a velocidade controlada (longe de singularidades).

Na célula de embalagem: a garra pega a peça verde na esteira e leva até a caixa em
LINHA RETA, a altura e orientação constantes (φ = 0, peça alinhada com a caixa),
com perfil TRAPEZOIDAL de velocidade (acelera a 0,6 m/s², cruza a 0,30 m/s, freia).
As subidas e descidas da J3 também são retas trapezoidais.

Todas as juntas em modo VELOCIDADE (atuadores <velocity> do MuJoCo):
    q̇ = J⁻¹(q) (ẋ_d + K (x_d − x)),  K = diag(20, 20, 20, 10) 1/s
Aqui a J é quadrada e bem condicionada o tempo todo (q2 entre 56° e 120°),
então pinv = inversa e o DLS fica desligado (σmin > ε); usamos o DLS do mesmo jeito.

Uso:  python cenarios/cenario1_reta.py [--video]
"""

import argparse
import math
import sys

import numpy as np

from comum import (DADOS, FIGURAS, RAIZ, Camera, ControladorRR, Gravador, Parada, Registro, Reta,
                   Simulador, executar, ler_csv)
from cinematica import HOME, ikine, pose_tarefa

V, A = 0.30, 0.60                 # reta principal: m/s e m/s²
V_Z, A_Z = 0.15, 0.6              # subidas/descidas
Z_ALTO, Z_PEGA, Z_SOLTA = 0.91, 0.806, 0.78   # Z_ALTO a 10 mm do batente da J3 (q3 = 0 é limite)
PECA, VAGA = (0.35, -0.40), (0.36, 0.42)


def trechos():
    x0 = pose_tarefa(HOME)
    sobre_peca = np.array([*PECA, Z_ALTO, 0.0])
    na_peca = np.array([*PECA, Z_PEGA, 0.0])
    sobre_vaga = np.array([*VAGA, Z_ALTO, 0.0])
    na_vaga = np.array([*VAGA, Z_SOLTA, 0.0])
    return [
        Parada(x0, 0.4, "repouso"),
        Reta(x0, sobre_peca, V, A, "aproximação"),
        Reta(sobre_peca, na_peca, V_Z, A_Z, "desce (J3)"),
        Parada(na_peca, 0.25, "pega"),
        Reta(na_peca, sobre_peca, V_Z, A_Z, "sobe (J3)"),
        Reta(sobre_peca, sobre_vaga, V, A, "RETA: esteira → caixa"),
        Reta(sobre_vaga, na_vaga, V_Z, A_Z, "desce na caixa"),
        Parada(na_vaga, 0.25, "solta"),
        Reta(na_vaga, sobre_vaga, V_Z, A_Z, "sobe"),
        Parada(sobre_vaga, 0.5, "fim"),
    ]


def rodar(video=False):
    sim = Simulador("velocidade", q0=HOME)
    tr = trechos()
    grav = None
    if video:
        (RAIZ / "video" / "clipes").mkdir(parents=True, exist_ok=True)
        caminho = np.array([t.p0[:3] + s * (t.p1[:3] - t.p0[:3])
                            for t in tr if isinstance(t, Reta) for s in np.linspace(0, 1, 40)])
        grav = Gravador(sim, RAIZ / "video" / "clipes" / "cenario1.mp4",
                        Camera([0.30, 0.0, 0.85], 1.75, 155, -38), caminho_desejado=caminho)
    reg = Registro()
    acoes = {3: lambda s: s.pegar("peca2"), 7: lambda s: s.soltar()}
    executar(sim, ControladorRR("dls"), tr, reg, acoes)
    if grav:
        np.save(RAIZ / "video" / "clipes" / "cenario1_tempos.npy", grav.fechar())
    reg.salvar(DADOS / "cenario1.csv")
    return reg


def figuras():
    from graficos import figura_mapa, figura_tres_paineis
    d = ler_csv(DADOS / "cenario1.csv")
    fases = _fases(d)
    reta = [f for f in fases if f[2].startswith("RETA")][0]
    criticos = [(reta[0], "início da reta"), (reta[1], "fim da reta")]
    figura_tres_paineis(d, "Cenário 1 — reta esteira → caixa com perfil trapezoidal (0,30 m/s), dados do MuJoCo",
                        FIGURAS / "cenario1_tres_paineis.png", criticos, fases)
    figura_mapa([(d["xd"], d["yd"], "#191919", "desejado", "--"), (d["x"], d["y"], "#f47230", "medido", "-")],
                "Cenário 1 sobre o mapa de w", FIGURAS / "cenario1_mapa_w.png",
                objetos=[("peça verde", PECA, "s", "#00b894"), ("vaga", VAGA, "X", "#6a4ce2")])
    return d, fases


def _fases(d):
    f = d["fase"]
    out, ini = [], 0
    for k in range(1, len(f) + 1):
        if k == len(f) or f[k] != f[ini]:
            out.append((d["t"][ini], d["t"][k - 1], f[ini]))
            ini = k
    return out


def resumo(d, fases):
    reta = [f for f in fases if f[2].startswith("RETA")][0]
    m = (d["t"] >= reta[0]) & (d["t"] <= reta[1])
    cruzeiro = m & (np.abs(d["vd"] - V) < 1e-6)
    print(f"Reta principal: {reta[1] - reta[0]:.2f} s")
    print(f"  ‖e‖ posição máx {1000 * d['e_pos'][m].max():.2f} mm, RMS {1000 * np.sqrt(np.mean(d['e_pos'][m] ** 2)):.2f} mm")
    print(f"  ‖v‖ no cruzeiro: média {d['v'][cruzeiro].mean():.4f} m/s (desejada {V}), desvio máx "
          f"{1000 * np.abs(d['v'][cruzeiro] - V).max():.1f} mm/s")
    print(f"  |e_φ| máx {math.degrees(np.abs(d['e_phi'][m]).max()):.3f}°;  z: {d['z'][m].min():.4f}–{d['z'][m].max():.4f} m")
    print(f"  q2 na reta: {math.degrees(d['q2'][m].min()):.0f}° a {math.degrees(d['q2'][m].max()):.0f}°;"
          f" w mín {d['w'][m].min():.4f}; σmin mín {d['smin'][m].min():.4f}; λ máx {d['lam'][m].max():.3f}")
    print(f"  pico de |q̇| (todas as fases): {np.max(np.abs(np.vstack([d[f'qd{i}'] for i in range(1, 5)])), axis=1)} ;"
          f" escala > 1 em {int(np.sum(d['escala'] > 1))} passos")
    _ = ikine


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--so-figuras", action="store_true")
    a = ap.parse_args()
    if not a.so_figuras:
        rodar(a.video)
    d, fases = figuras()
    resumo(d, fases)


if __name__ == "__main__":
    main()
