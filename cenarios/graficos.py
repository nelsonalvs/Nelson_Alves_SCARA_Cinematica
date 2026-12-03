"""
Figuras da Parte D (todas com dados MEDIDOS no simulador, lidos do CSV do cenário).

figura_tres_paineis   a figura obrigatória: eixo de tempo compartilhado, de cima para baixo
                      1 JUNTAS        q_i(t) e q̇_i(t), limites tracejados
                      2 EFETUADOR     x, y, z desejado × medido; ‖v‖ desejada × medida; ‖e(t)‖
                      3 MANIPULAB.    w(t) e σmin(t)
                      Linhas verticais roxas = instantes críticos (nos três blocos).
figura_comparacao     cenário 2: pseudo-inversa × DLS nas mesmas escalas
figura_mapa           trajetória da ponta sobre o mapa de w (vista de cima)

Como os limites das juntas têm unidades diferentes (rad, m) e tamanhos muito
diferentes (J4 vai a ±360°, J3 só 200 mm), q e q̇ são desenhados em PORCENTAGEM:
  q:  −100 % = limite inferior, +100 % = limite superior (0 % = meio do curso)
  q̇:  ±100 % = velocidade máxima da folha de dados
Assim os quatro limites viram as mesmas duas linhas tracejadas e dá para ver
de longe quem chegou perto do limite. Os valores físicos estão no CSV.
"""

import math

import estilo
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle

from cinematica import L1, L2, NOMES, QD_MAX, Q_MAX, Q_MIN, R_MAX, R_MIN, w_xy_alcancavel

C = estilo
AZUL_SEQ = LinearSegmentedColormap.from_list("azul", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1757ac"])


def _salvar(fig, arquivo, axs, info):
    """Salva a figura. Com info (dict), salva sem recorte e guarda onde cada eixo ficou em pixels
    (usado no vídeo para desenhar o gráfico junto com a simulação)."""
    if info is None:
        fig.savefig(arquivo)
        return
    dpi = info.get("dpi", 100)
    fig.set_dpi(dpi)
    fig.canvas.draw()
    H = fig.get_size_inches()[1] * dpi
    info["eixos"] = []
    for ax in axs:
        b = ax.get_window_extent()
        info["eixos"].append((b.x0, H - b.y1, b.x1, H - b.y0))
    info["t0"], info["t1"] = axs[0].get_xlim()
    with matplotlib.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(arquivo, dpi=dpi, facecolor="white")


def _pct_q(d, i):
    q = d[f"q{i + 1}"]
    meio = (Q_MAX[i] + Q_MIN[i]) / 2
    meia = (Q_MAX[i] - Q_MIN[i]) / 2
    return 100 * (q - meio) / meia


def _pct_qd(d, i):
    return 100 * d[f"qd{i + 1}"] / QD_MAX[i]


def _criticos(axs, criticos):
    for k, (t, rot) in enumerate(criticos):
        for ax in axs:
            ax.axvline(t, color=C.COR_CRITICO, lw=1.1, ls="-", alpha=0.85, zorder=0)
        axs[-1].annotate(rot, (t, 0.0), xycoords=("data", "axes fraction"), xytext=(3, 3 + 12 * (k % 2)),
                         textcoords="offset points", fontsize="small", color=C.COR_CRITICO, va="bottom")


def _fases(axs, fases):
    for k, (t0, t1, rot) in enumerate(fases):
        if k % 2 == 1:
            for ax in axs:
                ax.axvspan(t0, t1, color="#f2f2f2", lw=0, zorder=-1)


def _bloco(ax, texto):
    ax.text(0.0, 1.02, texto, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8.5, fontweight="bold", color="#1F4E79")


def _leg(ax, **kw):
    ax.legend(loc="upper left", bbox_to_anchor=(1.005, 1.0), borderaxespad=0, fontsize="small", **kw)


def figura_tres_paineis(d, titulo, arquivo, criticos=(), fases=(), qd_lim_pct=None, tamanho=(9.4, 11.0), info=None):
    t = d["t"]
    fig, axs = plt.subplots(7, 1, figsize=tamanho, sharex=True,
                            gridspec_kw={"height_ratios": [1.1, 1.1, 1.2, 0.9, 0.9, 0.85, 0.85], "hspace": 0.18})
    a_q, a_qd, a_x, a_v, a_e, a_w, a_s = axs
    _fases(axs, fases)

    # ---- 1. juntas ----
    for i in range(4):
        a_q.plot(t, _pct_q(d, i), color=C.COR_JUNTA[i], label=NOMES[i])
        a_qd.plot(t, _pct_qd(d, i), color=C.COR_JUNTA[i], label=NOMES[i])
    for ax in (a_q, a_qd):
        for y in (-100, 100):
            ax.axhline(y, color=C.COR_LIMITE, ls="--", lw=1.0)
    a_q.set_ylim(-118, 118)
    a_q.set_ylabel("q [% do curso]")
    lim = qd_lim_pct if qd_lim_pct is not None else max(15, min(118, 1.25 * np.nanmax(np.abs([_pct_qd(d, i) for i in range(4)]))))
    a_qd.set_ylim(-lim, lim)
    if lim < 100:
        a_qd.text(0.995, 0.96, f"limites ±100 % fora da escala (pico {np.nanmax(np.abs([_pct_qd(d, i) for i in range(4)])):.0f} %)",
                  transform=a_qd.transAxes, ha="right", va="top", fontsize="small", color=C.COR_LIMITE)
    a_qd.set_ylabel("q̇ [% de q̇máx]")
    _leg(a_q)
    _bloco(a_q, "1  JUNTAS")

    # ---- 2. efetuador ----
    for k, eixo in enumerate(("x", "y", "z")):
        a_x.plot(t, d[eixo], color=C.COR_X[eixo], label=f"{eixo} medido")
        a_x.plot(t, d[eixo + "d"], color=C.COR_DESEJADO, ls="--", lw=1.0, label="desejado" if k == 0 else None)
    a_x.set_ylabel("posição [m]")
    _leg(a_x)
    a_v.plot(t, d["v"], color=C.COR_REAL, label="‖v‖ medida")
    a_v.plot(t, d["vd"], color=C.COR_DESEJADO, ls="--", lw=1.0, label="‖v‖ desejada")
    a_v.set_ylabel("‖v‖ [m/s]")
    _leg(a_v)
    a_e.plot(t, 1000 * d["e_pos"], color="#dc3c3d", label="‖e‖ posição")
    _leg(a_e)
    a_e.set_ylabel("‖e‖ [mm]")
    ephi = np.degrees(np.nanmax(np.abs(d["e_phi"])))
    a_e.text(0.995, 0.92, f"orientação: |e_φ| máx = {ephi:.2f}°", transform=a_e.transAxes, ha="right", va="top",
             fontsize="small", color="#444")
    _bloco(a_x, "2  EFETUADOR")

    # ---- 3. manipulabilidade ----
    a_w.plot(t, d["w"], color="#1757ac", label="w")
    a_w.set_ylabel("w [m²/rad²]")
    a_w.set_ylim(0, L1 * L2 * 1.08)
    a_w.axhline(L1 * L2, color=C.COR_LIMITE, ls=":", lw=0.9, label="w máx (q2 = ±90°)")
    _leg(a_w)
    a_s.plot(t, d["smin"], color="#0e3d7e", label="σmin")
    _leg(a_s)
    a_s.set_ylabel("σmin [m/rad]")
    a_s.set_ylim(0, max(0.25, 1.1 * np.nanmax(d["smin"])))
    a_s.set_xlabel("tempo [s]")
    _bloco(a_w, "3  SINGULARIDADE")

    _criticos(axs, criticos)
    for ax in axs:
        ax.set_xlim(t[0], t[-1])
    a_q.plot([], [], color=C.COR_LIMITE, ls="--", lw=1.0, label="limites")
    _leg(a_q)
    fig.suptitle(titulo, fontweight="bold", fontsize=11)
    fig.subplots_adjust(top=0.95, right=0.84, left=0.09, bottom=0.05)
    fig.align_ylabels(axs)
    _salvar(fig, arquivo, axs, info)
    plt.close(fig)


def figura_comparacao(dp, dd, titulo, arquivo, criticos=(), tamanho=(8.6, 9.6), info=None):
    """Pseudo-inversa (laranja) × DLS (azul), mesmas escalas em cada painel."""
    fig, axs = plt.subplots(6, 1, figsize=tamanho, sharex=True, gridspec_kw={"hspace": 0.2})
    a_qd, a_q2, a_r, a_e, a_w, a_l = axs
    for dados, cor, nome in ((dp, C.COR_PINV, "pseudo-inversa"), (dd, C.COR_DLS, "DLS")):
        t = dados["t"]
        pico = np.max(np.abs(np.vstack([_pct_qd(dados, i) for i in range(4)])), axis=0)
        a_qd.plot(t, pico, color=cor, label=nome)
        a_q2.plot(t, np.degrees(dados["q2"]), color=cor, label=nome)
        r = np.hypot(dados["x"], dados["y"])
        a_r.plot(t, 1000 * r, color=cor, label=nome)
        a_e.plot(t, 1000 * dados["e_pos"], color=cor, label=nome)
        a_w.plot(t, dados["w"], color=cor, label=nome)
        a_l.plot(t, dados["lam"], color=cor, label=nome)
    t = dd["t"]
    a_r.plot(t, 1000 * np.hypot(dd["xd"], dd["yd"]), color=C.COR_DESEJADO, ls="--", lw=1.0, label="desejado")
    a_r.axhline(1000 * R_MAX, color="#dc3c3d", ls=":", lw=1.0)
    a_r.text(t[0], 1000 * R_MAX, " r = 600 mm (singular)", va="bottom", fontsize="small", color="#dc3c3d")
    a_qd.axhline(100, color=C.COR_LIMITE, ls="--", lw=1.0)
    a_qd.text(1.0, 100, " limite", transform=a_qd.get_yaxis_transform(), va="center", fontsize="small", color=C.COR_LIMITE)
    a_qd.set_ylim(0, 115)
    a_qd.set_ylabel("max |q̇ᵢ| [% q̇máx]")
    a_q2.axhline(0, color="#dc3c3d", ls=":", lw=1.0)
    a_q2.set_ylabel("q2 [°]")
    a_r.set_ylabel("r da ponta [mm]")
    a_e.set_ylabel("‖e‖ [mm]")
    a_w.set_ylabel("w [m²/rad²]")
    a_w.set_ylim(0, L1 * L2 * 1.05)
    a_l.set_ylabel("λ [m/rad]")
    a_l.set_xlabel("tempo [s]")
    a_qd.legend(loc="upper left", ncol=2)
    a_r.legend(loc="lower right", ncol=3, fontsize="small")
    _criticos(axs, criticos)
    for ax in axs:
        ax.set_xlim(t[0], t[-1])
    fig.suptitle(titulo, fontweight="bold", fontsize=11)
    fig.subplots_adjust(top=0.95, right=0.92, left=0.11, bottom=0.06)
    fig.align_ylabels(axs)
    _salvar(fig, arquivo, axs, info)
    plt.close(fig)


def figura_mapa(trilhas, titulo, arquivo, objetos=None, lim=((-0.3, 0.7), (-0.65, 0.65))):
    """trilhas: lista de (x, y, cor, rótulo, estilo)."""
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    xs = np.linspace(-0.65, 0.65, 400)
    X, Y = np.meshgrid(xs, xs)
    W = w_xy_alcancavel(X, Y)          # NaN onde a ponta não chega (limites de J1 e J2)
    m = ax.pcolormesh(X, Y, W, cmap=AZUL_SEQ, shading="auto", vmin=0, vmax=L1 * L2, rasterized=True)
    ax.add_patch(Circle((0, 0), R_MAX, fill=False, ec="#dc3c3d", lw=1.4, ls="--"))
    for (x, y, cor, rot, ls) in trilhas:
        ax.plot(x, y, color=cor, ls=ls, lw=1.8 if ls == "-" else 1.2, label=rot)
    if objetos:
        for nome, (x, y), mk, cor in objetos:
            ax.plot(x, y, mk, color=cor, ms=8, mec="white")
            ax.annotate(nome, (x, y), xytext=(5, 5), textcoords="offset points", fontsize="small")
    ax.plot(0, 0, "ks", ms=5)
    ax.set_aspect("equal")
    ax.set_xlim(*lim[0])
    ax.set_ylim(*lim[1])
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(titulo)
    cb = fig.colorbar(m, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("w [m²/rad²]")
    ax.legend(loc="upper left", fontsize="small", frameon=True, facecolor="white", edgecolor="#c2c2c2")
    fig.savefig(arquivo)
    plt.close(fig)


_ = math
