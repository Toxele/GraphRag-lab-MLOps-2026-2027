from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from graphrag.reporting.plot_components import cost_table, save, scatter
from graphrag.reporting.theme import SERIES, configure


def charts(rows: list[dict], measurements: list[dict], destination: Path) -> dict:
    configure()
    colors = {row["name"]: SERIES[i % len(SERIES)] for i, row in enumerate(rows)}
    quality = {row["name"]: row["splits"]["test"] for row in rows}
    measured = [{**quality[row["name"]], **row} for row in measurements if row["name"] in quality]
    kinds = rows[0]["splits"]["test"]["question_types"] if rows else {}
    answerable = sum(count for kind, count in kinds.items() if kind != "null_query")
    figure = plt.figure(figsize=(16, 10), layout="constrained")
    grid = figure.add_gridspec(2, 2, height_ratios=(1.5, 1))
    axes = [figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[:, 1])]
    table_axes = figure.add_subplot(grid[1, 0])
    frontier = scatter(
        axes[0],
        measured,
        "actual_total_tokens_mean",
        "Токены Bonsai на запрос: input + output",
        colors,
    )
    axes[0].set_title("Качество поиска и фактический расход", pad=18)
    cost_table(table_axes, measured, frontier, colors, "actual_total_tokens_mean")
    if not measured:
        axes[0].text(
            0.5, 0.5, "Выполните graphrag measure", ha="center", transform=axes[0].transAxes
        )
    bars = sorted(rows, key=lambda row: -row["splits"]["test"]["all_evidence@10"])
    values = [row["splits"]["test"]["all_evidence@10"] for row in bars]
    rectangles = axes[1].barh(
        [row["name"] for row in bars], values, color=[colors[row["name"]] for row in bars]
    )
    axes[1].bar_label(
        rectangles, labels=[f"{value:.1%}" for value in values], padding=5, fontsize=10
    )
    axes[1].invert_yaxis()
    axes[1].set(xlim=(0, 1), xlabel="Доля вопросов", title="Все нужные статьи найдены в top-10")
    axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    axes[1].grid(axis="x", alpha=0.7)
    sizes = sorted({row["sample_size"] for row in measured})
    sample = ", ".join(map(str, sizes)) or "0"
    figure.suptitle(
        f"Качество: {answerable} ответимых вопросов test. "
        f"Расход: {sample} одинаковых вопросов на подход. Квадрат: Pareto.",
        fontsize=11,
    )
    primary = save(figure, destination.with_suffix(".png"))
    figure, axes = plt.subplots(1, 2, figsize=(16, 9), layout="constrained")
    estimated = [{"name": row["name"], **row["splits"]["test"]} for row in rows]
    estimated_frontier = scatter(
        axes[0],
        estimated,
        "estimated_prompt_tokens_mean",
        "Оценка входных токенов cl100k_base",
        colors,
    )
    axes[0].set_title("Качество поиска и оценка длины prompt", pad=18)
    cost_table(axes[1], estimated, estimated_frontier, colors)
    axes[1].set_title("Точные значения для всех конфигураций", pad=18)
    figure.suptitle(
        "Расход усреднён по всем вопросам test. Ранний отказ даёт 0 токенов. "
        "Квадрат: Pareto. Близкие точки могут перекрываться.",
        fontsize=10,
    )
    secondary = save(figure, destination.with_name(destination.stem + "-estimated.png"))
    return {"image": primary, "estimated_image": secondary, "frontier": frontier}
