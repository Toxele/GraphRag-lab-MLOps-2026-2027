import matplotlib as mpl

PAPER = "#202830"
INK = "#d6dee1"
ACCENT = "#a4cdb8"
LINE = "#35434d"
SERIES = (
    "#95adbd",
    "#c3a475",
    "#cfaa8a",
    "#c6a27c",
    "#8fb5a0",
    "#75a995",
    "#b6a0bb",
    "#aa8eac",
    "#b7b080",
    "#aaa573",
    "#9ab0c0",
    "#83a7bf",
    "#b89aae",
    "#a589a3",
    "#a6b7bf",
    "#8ea6b1",
    "#88b49e",
    "#a4d2b8",
)


def configure() -> None:
    mpl.rcdefaults()
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": "#a3b0b7",
            "ytick.color": INK,
            "axes.edgecolor": "#61717b",
            "grid.color": LINE,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "normal",
            "axes.titlesize": 12,
        }
    )
