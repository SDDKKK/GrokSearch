"""Regression tests for model registry discovery behavior."""

import httpx
import pytest

from grok_search.runtime import models as models_module
from grok_search.runtime.models import ModelRegistry


class FakeAsyncClient:
    """Minimal async HTTP client for deterministic model discovery tests."""

    def __init__(self, responses: list[httpx.Response | Exception]) -> None:
        """Store ordered GET responses and captured calls."""
        self._responses = list(responses)
        self.get_calls: list[dict[str, object]] = []

    async def __aenter__(self):
        """Return this fake client as an async context manager."""
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        """Propagate exceptions raised inside the async context manager."""
        del exc_type, exc, tb
        return False

    async def get(self, url: str, headers=None):
        """Return the next configured GET response."""
        self.get_calls.append({"url": url, "headers": headers})
        response_or_exc = self._responses.pop(0)
        if isinstance(response_or_exc, Exception):
            raise response_or_exc
        return response_or_exc


@pytest.mark.asyncio
async def test_fetch_available_models_falls_back_to_v1_models(monkeypatch) -> None:
    """
    Verify model discovery retries /v1/models after an unusable /models response.

    Args:
        monkeypatch: The pytest monkeypatch fixture.

    Returns:
        None.
    """
    primary_response = httpx.Response(
        200,
        text="not json",
        request=httpx.Request("GET", "https://example.invalid/models"),
    )
    fallback_response = httpx.Response(
        200,
        json={"data": [{"id": "grok-4-fast"}]},
        request=httpx.Request("GET", "https://example.invalid/v1/models"),
    )
    client = FakeAsyncClient([primary_response, fallback_response])

    monkeypatch.setattr(
        models_module.httpx,
        "AsyncClient",
        lambda timeout: client,
    )

    result = await ModelRegistry().fetch_available_models(
        "https://example.invalid",
        "test-key",
    )

    assert result == ["grok-4-fast"]
    assert [call["url"] for call in client.get_calls] == [
        "https://example.invalid/models",
        "https://example.invalid/v1/models",
    ]
