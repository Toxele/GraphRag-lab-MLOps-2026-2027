import httpx
import pytest
from pydantic import SecretStr

from graphrag.config import Settings
from graphrag.domain import SearchResult
from graphrag.infrastructure.gateway import Gateway


def result(abstained=False):
    return SearchResult(
        query="Compare two sources",
        strategy="graph-pruned",
        hits=[],
        context="[1] Article excerpt",
        context_tokens=5,
        abstained=abstained,
    )


@pytest.mark.asyncio
async def test_abstention_uses_no_gateway_or_key(tmp_path):
    gateway = Gateway(Settings(artifacts_dir=tmp_path))
    response = await gateway.answer(result(True))
    assert response["answer"] == "Insufficient information."
    assert response["usage"]["total_tokens"] == 0
    assert not (tmp_path / "gateway-usage.jsonl").exists()
    await gateway.close()


@pytest.mark.asyncio
async def test_usage_is_actual_and_key_is_not_persisted(tmp_path):
    import json

    settings = Settings(artifacts_dir=tmp_path, AGENT__API_KEY=SecretStr("private-test-key"))
    gateway = Gateway(settings)
    await gateway.close()
    gateway.client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Answer [1]"}}],
                    "usage": {"prompt_tokens": 42, "completion_tokens": 4, "total_tokens": 46},
                },
            )
        )
    )
    response = await gateway.answer(result())
    assert response["usage"]["prompt_tokens"] == 42
    saved = (tmp_path / "gateway-usage.jsonl").read_text()
    assert "private-test-key" not in saved and "Article excerpt" not in saved
    assert json.loads(saved)["usage"]["total_tokens"] == 46
    await gateway.close()


@pytest.mark.asyncio
async def test_missing_key_is_explicit(tmp_path):
    gateway = Gateway(Settings(artifacts_dir=tmp_path))
    with pytest.raises(ValueError, match="AGENT__API_KEY"):
        await gateway.answer(result())
    await gateway.close()


@pytest.mark.asyncio
async def test_remote_quota_is_not_reported_as_gateway_outage(tmp_path):
    gateway = Gateway(Settings(artifacts_dir=tmp_path, AGENT__API_KEY=SecretStr("test-key")))
    await gateway.close()
    gateway.client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(429))
    )
    with pytest.raises(RuntimeError, match="quota"):
        await gateway.answer(result())
    await gateway.close()
