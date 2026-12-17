import hashlib
from types import SimpleNamespace

import pytest

from graphrag.config import Settings
from graphrag.domain import Strategy
from graphrag.infrastructure.data import read_json, write_json
from graphrag.pipelines import evaluation


@pytest.fixture
def history(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path / "data", artifacts_dir=tmp_path / "artifacts")
    rows = [
        {
            "query": f"{kind}-{i}",
            "question_type": kind,
            "evidence_list": []
            if kind == "null_query"
            else [{"url": "https://example.com/a", "title": "A"}],
        }
        for kind in ("null_query", "inference_query")
        for i in range(4)
    ]
    write_json(settings.data_dir / "raw/MultiHopRAG.json", rows)
    write_json(settings.index_dir / "manifest.json", {"points": 1})
    cache = tmp_path / "features"
    for row in rows:
        write_json(cache / (hashlib.sha256(row["query"].encode()).hexdigest() + ".json"), {})
    engine = SimpleNamespace(
        signature="index",
        feature_cache=cache,
        corpus=[SimpleNamespace(id=0, url="https://example.com/a", title="A")],
        features=lambda query: {"confidence": 0.1 if query.startswith("null") else 0.9},
        search=lambda query, strategy: SimpleNamespace(
            hits=[SimpleNamespace(article_id=0)],
            abstained=False,
            context="text",
            latency_ms=1,
        ),
        context=SimpleNamespace(estimated_prompt_tokens=lambda query, context: 10),
        vectors=SimpleNamespace(client=SimpleNamespace(close=lambda: None)),
    )
    monkeypatch.setattr(evaluation, "Retriever", lambda settings: engine)
    variants = [Strategy(name="baseline"), Strategy(name="trial")]
    monkeypatch.setattr(evaluation, "strategies", lambda: variants)
    evaluation.evaluate(settings)
    return settings, variants


def test_partial_evaluation_preserves_other_results_and_records_provenance(history):
    settings, variants = history
    original = read_json(settings.artifacts_dir / "evaluation.json")
    variants[1] = variants[1].model_copy(update={"context_tokens": 900})
    updated = evaluation.evaluate(settings, ["trial"])
    assert updated["experiments"][0] == original["experiments"][0]
    assert updated["reused_evaluation"]["names"] == ["baseline"]
    assert updated["experiments"][1]["config"]["context_tokens"] == 900
    predictions = read_json(settings.artifacts_dir / "predictions.json")
    keys = [(row["strategy"], row["query"]) for row in predictions]
    assert len(keys) == len(set(keys))


def test_partial_evaluation_rejects_changed_retained_configuration(history):
    settings, variants = history
    variants[0] = variants[0].model_copy(update={"rrf_constant": 30})
    with pytest.raises(ValueError, match="retained strategy"):
        evaluation.evaluate(settings, ["trial"])


def test_partial_evaluation_rejects_different_index(history):
    settings, _ = history
    write_json(settings.index_dir / "manifest.json", {"points": 2})
    with pytest.raises(ValueError, match="different data or index"):
        evaluation.evaluate(settings, ["trial"])


def test_partial_evaluation_rejects_changed_retrieval_code(history, monkeypatch):
    settings, _ = history
    original = evaluation.digest
    monkeypatch.setattr(
        evaluation,
        "digest",
        lambda path: "changed" if path.name == "context.py" else original(path),
    )
    with pytest.raises(ValueError, match="Retrieval code changed"):
        evaluation.evaluate(settings, ["trial"])
