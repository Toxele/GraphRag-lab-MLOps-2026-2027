import html
from pathlib import Path
from string import Template

from graphrag.infrastructure.data import read_json
from graphrag.pipelines.statistics import paired_difference
from graphrag.reporting.costs import cost_section, measurement_points
from graphrag.reporting.plots import charts


def render(source: Path, destination: Path) -> None:
    report = read_json(source)
    rows = report["experiments"]
    costs_path = source.parent / "generation-costs.json"
    measurements = measurement_points(costs_path)
    plots = charts(rows, measurements, destination)
    table = ""
    for row in rows:
        data = row["splits"]["test"]
        values = [
            row["name"],
            *(
                f"{data[key]:.4f}"
                for key in ("recall@5", "recall@10", "mrr@10", "hit@10", "all_evidence@10")
            ),
            f"{data['estimated_prompt_tokens_mean']:.0f}",
            f"{data['null_f1']:.3f}",
            f"{data['null_balanced_accuracy']:.3f}",
        ]
        row_class = ' class="selected"' if row["name"] == report["chosen_on_dev"] else ""
        table += (
            f"<tr{row_class}>"
            + "".join(f"<td>{html.escape(str(value))}</td>" for value in values)
            + "</tr>"
        )
    per_type = ""
    for row in rows:
        values = row["splits"]["test"]["per_type"]
        per_type += (
            "<tr><td>"
            + html.escape(row["name"])
            + "</td>"
            + "".join(
                f"<td>{values.get(kind + '/recall@10', 0):.4f}</td>"
                for kind in ("inference_query", "comparison_query", "temporal_query")
            )
            + "</tr>"
        )

    def best(candidates):
        return max(
            candidates,
            key=lambda row: (
                row["splits"]["dev"]["recall@10"],
                -row["splits"]["dev"]["estimated_prompt_tokens_mean"],
            ),
        )

    graph_row = best([row for row in rows if row["config"]["graph_weight"] > 0])
    hybrid_row = best(
        [
            row
            for row in rows
            if row["config"]["mode"] == "hybrid" and not row["config"]["graph_weight"]
        ]
    )
    graph_name, hybrid_name = graph_row["name"], hybrid_row["name"]
    comparison = paired_difference(
        read_json(source.parent / "predictions.json"), graph_name, hybrid_name
    )
    low, high = comparison["ci95"]
    interval = (
        f"Средняя разница Recall@10 между {graph_name} и {hybrid_name}: "
        f"{comparison['difference']:.4f}. 95% интервал: от {low:.4f} до {high:.4f}. "
        f"Парный bootstrap выполнен на {comparison['n']} ответимых вопросах. "
        "Проверяется разброс по вопросам одного корпуса. "
        "Связь вопросов через общие статьи в этой оценке не учитывается."
    )
    interval += (
        " Интервал включает ноль. Отдельный прирост от связей сущностей пока не подтверждён."
        if low <= 0 <= high
        else " Интервал не включает ноль для этого сравнения."
    )
    index = report["index"]
    by_name = {row["name"]: row["splits"]["test"] for row in rows}
    gate = by_name["hybrid-null-gate"]["null_confusion"]
    template = Template(
        (Path(__file__).parent / "templates/report.html").read_text(encoding="utf-8")
    )
    text = template.substitute(
        styles=(Path(__file__).parent / "templates/report.css").read_text(encoding="utf-8"),
        nodes=f"{index['nodes']:,}".replace(",", " "),
        edges=f"{index['edges']:,}".replace(",", " "),
        points=f"{index['points']:,}".replace(",", " "),
        chosen=html.escape(report["chosen_on_dev"]),
        chosen_recall=f"{by_name[report['chosen_on_dev']]['recall@10']:.4f}",
        baseline_recall=f"{by_name['hybrid-pruned']['recall@10']:.4f}",
        tuned_recall=f"{by_name['hybrid-tuned-pruned']['recall@10']:.4f}",
        hybrid_name=html.escape(hybrid_name),
        graph_name=html.escape(graph_name),
        hybrid_recall=f"{by_name[hybrid_name]['recall@10']:.4f}",
        graph_recall=f"{by_name[graph_name]['recall@10']:.4f}",
        hybrid_mrr=f"{by_name[hybrid_name]['mrr@10']:.4f}",
        graph_mrr=f"{by_name[graph_name]['mrr@10']:.4f}",
        null_tp=gate.get("tp", 0),
        null_total=gate.get("tp", 0) + gate.get("fn", 0),
        false_refusals=gate.get("fp", 0),
        frontier=html.escape(", ".join(plots["frontier"])),
        image=plots["image"],
        estimated_image=plots["estimated_image"],
        measured_count=len(measurements),
        table=table,
        per_type=per_type,
        seed=report["seed"],
        seconds=f"{index['index_seconds']:.1f}",
        costs=cost_section(costs_path)
        .replace("<table>", '<div class="scroll"><table>')
        .replace("</table>", "</table></div>"),
        interval=interval,
    )
    destination.write_text(text, encoding="utf-8")
