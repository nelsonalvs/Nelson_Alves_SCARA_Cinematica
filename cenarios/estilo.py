"""Estilo único dos gráficos (relatório e vídeo): fonte serifada, grade discreta, cores fixas por entidade."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Cor segue a ENTIDADE, nunca a ordem: J1..J4 sempre com as mesmas cores em todas as figuras.
COR_JUNTA = ["#257de0", "#f47230", "#00b894", "#f2a600"]
COR_X = {"x": "#257de0", "y": "#f47230", "z": "#00b894"}
COR_PINV = "#f47230"
COR_DLS = "#257de0"
COR_REAL = "#257de0"
COR_DESEJADO = "#191919"
COR_LIMITE = "#666666"
COR_CRITICO = "#6a4ce2"     # linha vertical dos instantes críticos
TINTA = "#191919"
TINTA2 = "#666666"


def aplicar():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 10,
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#c2c2c2",
        "axes.labelcolor": TINTA,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": "#e7e7e7",
        "grid.linewidth": 0.6,
        "xtick.color": TINTA2,
        "ytick.color": TINTA2,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


aplicar()
