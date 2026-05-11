"""Regression tests for Grok service tool orchestration."""

import pytest

from grok_search.config import config
from grok_search.runtime import ModelRegistry
from grok_search.services.grok import GrokService


class FakeProvider:
    """
    Minimal provider stub that records rank_sources inputs.

    Attributes:
        captured: The captured rank_sources arguments.
    """

    def __init__(self) -> None:
        """
        Initialize captured argument storage.

        Returns:
            None.
        """
        self.captured: dict[str, object] = {}

    async def rank_sources(
        self, query: str, sources_text: str, total: int, ctx=None
    ) -> list[int]:
        """
        Capture provider ranking arguments and return a deterministic order.

        Args:
            query: The user query.
            sources_text: The canonical source text.
            total: The canonical source count.
            ctx: Optional request context.

        Returns:
            A deterministic source ordering.
        """
        del ctx
        self.captured = {
            "query": query,
            "sources_text": sources_text,
            "total": total,
        }
        return [2, 1]


@pytest.mark.asyncio
async def test_rank_sources_canonicalizes_markdown_input_before_provider(
    monkeypatch,
) -> None:
    """
    Verify that GrokService canonicalizes source text before provider ranking.

    Args:
        monkeypatch: The pytest monkeypatch fixture.

    Returns:
        None.
    """
    provider = FakeProvider()
    service = GrokService(config=config, model_registry=ModelRegistry())

    async def fake_resolve_request_model(requested_model: str) -> str:
        """
        Return a deterministic resolved model.

        Args:
            requested_model: The requested model override.

        Returns:
            The resolved test model.
        """
        del requested_model
        return "grok-test"

    monkeypatch.setattr(service, "resolve_request_model", fake_resolve_request_model)
    monkeypatch.setattr(service, "_create_provider", lambda model: provider)

    result = await service.rank_sources(
        "test query",
        "1. [Alpha]( https://example.com/a )\n"
        "2. [Alpha duplicate](https://example.com/a)\n"
        "3. [Beta](https://example.com/b)",
        3,
    )

    assert provider.captured == {
        "query": "test query",
        "sources_text": "1. [Alpha](https://example.com/a)\n2. [Beta](https://example.com/b)",
        "total": 2,
    }
    assert result == {"query": "test query", "order": [2, 1], "total": 2}
