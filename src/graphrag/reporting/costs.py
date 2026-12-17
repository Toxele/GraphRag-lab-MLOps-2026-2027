import html
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from graphrag.infrastructure.data import read_json


def measurement_points(path: Path) -> list[dict]:
    if not path.exists():
        return []
    sample = read_json(path)
    if sample.get("complete") is False:
        return []
    expected = set(sample.get("queries", []))
    if not expected:
        return []
    groups = defaultdict(list)
    for row in sample["records"]:
        groups[row["strategy"]].append(row)
    points = []
    for name, rows in groups.items():
        if len(rows) != len(expected) or {row["query"] for row in rows} != expected:
            continue
        if any(
            not isinstance((row.get("usage") or {}).get(key), int)
            for row in rows
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        ):
            continue
        points.append(
            {
                "name": name,
                "sample_size": len(rows),
                "actual_prompt_tokens_mean": mean(row["usage"]["prompt_tokens"] for row in rows),
                "actual_completion_tokens_mean": mean(
                    row["usage"]["completion_tokens"] for row in rows
                ),
                "actual_total_tokens_mean": mean(row["usage"]["total_tokens"] for row in rows),
            }
        )
    return points


def cost_section(path: Path) -> str:
    if not path.exists():
        return "<p>Для замера расхода выполните graphrag measure.</p>"
    sample = read_json(path)
    if sample.get("complete") is False:
        return "<p>Замер расхода выполняется. Дождитесь завершения graphrag measure.</p>"
    groups = defaultdict(list)
    for row in sample["records"]:
        groups[row["strategy"]].append(row)
    rows = ""
    for name, records in groups.items():
        known = [r["usage"] for r in records if r.get("usage")]
        values = [html.escape(name), len(records)]
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            counts = [u[key] for u in known if isinstance(u.get(key), int)]
            values.append(f"{mean(counts):.0f}" if counts else "нет данных")
        rows += "<tr>" + "".join(f"<td>{value}</td>" for value in values) + "</tr>"
    ledger = path.with_name("gateway-usage.jsonl")
    entries = (
        [
            json.loads(line)
            for line in ledger.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if ledger.exists()
        else []
    )
    known = [row["usage"] for row in entries if row.get("usage")]
    prompt = sum(row.get("prompt_tokens", 0) for row in known)
    output = sum(row.get("completion_tokens", 0) for row in known)
    return (
        f"<p>Модель: {html.escape(sample['model'])}. Для каждого подхода берём одни и те же "
        "четыре вопроса test. Выбирается первый вопрос каждого типа в исходном порядке. "
        "Числа получены из поля usage ответов Bonsai.</p>"
        "<table><tr><th>Подход</th><th>Вопросов</th><th>Средний input</th>"
        "<th>Средний output</th><th>Средний total</th></tr>" + rows + "</table>"
        f"<p>Число записей в журнале: {len(entries)}. Входные токены: {prompt:,}. "
        f"Выходные токены: {output:,}. Сюда входят подготовительные прогоны. "
        "Токены из кэша провайдера включены в prompt_tokens. "
        "При отсутствии usage показывается значение 'нет данных'.</p>"
    )
