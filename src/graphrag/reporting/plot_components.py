import base64
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from graphrag.pipelines.metrics import pareto
from graphrag.reporting.theme import ACCENT, INK, LINE, PAPER


def scatter(axes, points: list[dict], cost: str, xlabel: str, colors: dict) -> list[str]:
    frontier = pareto(points, cost_metric=cost)
    for row in points:
        axes.scatter(
            row[cost],
            row["recall@10"],
            s=82,
            edgecolors=PAPER,
            linewidths=0.8,
            marker="s" if row["name"] in frontier else "o",
            color=colors[row["name"]],
            zorder=3,
        )
    edge = sorted((row[cost], row["recall@10"]) for row in points if row["name"] in frontier)
    if len(edge) > 1:
        axes.plot(*zip(*edge, strict=True), linestyle="--", alpha=0.65, color=ACCENT)
    axes.set(xlabel=xlabel, ylabel="Recall@10")
    axes.margins(x=0.12, y=0.18)
    axes.grid(alpha=0.7)
    return frontier


def save(figure, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="svg", bbox_inches="tight")
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return "data:image/svg+xml;base64," + base64.b64encode(buffer.getvalue()).decode()


def cost_table(
    axes,
    points: list[dict],
    frontier: list[str],
    colors: dict,
    cost: str = "estimated_prompt_tokens_mean",
) -> None:
    axes.set_axis_off()
    if not points:
        axes.text(0.5, 0.5, "Нет полных замеров", ha="center", transform=axes.transAxes)
        return
    ordered = sorted(points, key=lambda row: (-row["recall@10"], row[cost]))
    values = [
        [
            row["name"],
            f"{row['recall@10']:.4f}",
            f"{row[cost]:.2f}",
            "да" if row["name"] in frontier else "",
        ]
        for row in ordered
    ]
    table = axes.table(
        cellText=values,
        colLabels=["Подход", "Recall@10", "Токены", "Pareto"],
        colWidths=[0.48, 0.18, 0.20, 0.14],
        cellLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)
    for (row, column), cell in table.get_celld().items():
        cell.set_facecolor("#29353e" if row == 0 else PAPER)
        cell.get_text().set_color(INK)
        cell.set_edgecolor(LINE)
        if row == 0:
            cell.get_text().set_weight("bold")
        elif column == 0:
            cell.get_text().set_color(colors[ordered[row - 1]["name"]])
