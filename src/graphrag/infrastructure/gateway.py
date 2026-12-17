import asyncio
import hashlib
import json
import time
from collections import deque
from datetime import UTC, datetime

import httpx

from graphrag.config import Settings
from graphrag.domain import SearchResult
from graphrag.search.context import SYSTEM, ContextBuilder


class GatewayRateLimited(RuntimeError):
    def __init__(self, message: str, retry_after: int = 60) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class GatewayUnavailable(Exception):
    pass


class Gateway:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = httpx.AsyncClient(timeout=90, follow_redirects=False)
        self.semaphore = asyncio.Semaphore(2)
        self.calls = deque()
        self.reservations = deque()

    async def answer(self, result: SearchResult) -> dict:
        if result.abstained:
            return {
                "answer": "Insufficient information.",
                "source": "retrieval_gate",
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
        if not self.settings.api_key.get_secret_value():
            raise ValueError("Set AGENT__API_KEY to request an answer")
        prompt = f"Question: {result.query}\nArticles:\n{result.context}"
        reservation = ContextBuilder().count(SYSTEM + prompt) * 3 + 600
        async with self.semaphore:
            now = time.monotonic()
            while self.calls and self.calls[0] < now - 60:
                self.calls.popleft()
            while self.reservations and self.reservations[0][0] < now - 60:
                self.reservations.popleft()
            if (
                len(self.calls) >= 20
                or sum(value for _, value in self.reservations) + reservation > 100_000
            ):
                raise GatewayRateLimited("Gateway quota reserved. Retry after 60 seconds")
            self.calls.append(now)
            self.reservations.append((now, reservation))
            response = await self.client.post(
                self.settings.base_url.rstrip("/") + "/chat/completions",
                headers={"Authorization": "Bearer " + self.settings.api_key.get_secret_value()},
                json={
                    "model": self.settings.model,
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.1,
                    "max_tokens": 600,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            if response.status_code == 429:
                raise GatewayRateLimited("Gateway quota exhausted. Retry after 60 seconds")
            response.raise_for_status()
            try:
                body = response.json()
                answer = body["choices"][0]["message"]["content"]
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError("Empty answer")
            except (ValueError, KeyError, IndexError, TypeError) as error:
                raise GatewayUnavailable("Invalid gateway response") from error
        usage = body.get("usage")
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "model": self.settings.model,
            "query_sha256": hashlib.sha256(result.query.encode()).hexdigest(),
            "strategy": result.strategy,
            "usage": usage,
            "estimated_prompt_tokens": ContextBuilder().count(SYSTEM + prompt),
            "cached": False,
        }
        self.settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
        with (self.settings.artifacts_dir / "gateway-usage.jsonl").open(
            "a", encoding="utf-8"
        ) as stream:
            stream.write(json.dumps(record) + "\n")
        return {
            "answer": answer,
            "source": self.settings.model,
            "usage": usage,
        }

    async def close(self) -> None:
        await self.client.aclose()
