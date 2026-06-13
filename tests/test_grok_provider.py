"""Regression tests for Grok provider parsing helpers."""

from typing import Any, cast

import httpx
import pytest

from grok_search.prompts import SEARCH_PROMPT
from grok_search.providers.grok import (
    GrokSearchProvider,
    ResponsesUnsupportedError,
    _extract_responses_sources,
    _extract_responses_text,
    _join_api_url,
)
from grok_search.runtime import RetrySettings
from grok_search.utils import sanitize_model_output


class FakeCompletionResponse:
    """
    Minimal JSON response used for provider parsing tests.

    Attributes:
        payload: The completion payload returned by json.
    """

    def __init__(self, payload: dict[str, Any]) -> None:
        """
        Store the fake completion payload.

        Args:
            payload: The JSON payload exposed by json.

        Returns:
            None.
        """
        self.payload = payload

    def json(self) -> dict[str, Any]:
        """
        Return the configured JSON payload.

        Returns:
            The configured completion payload.
        """
        return self.payload

    def raise_for_status(self) -> None:
        """
        Simulate a successful HTTP response.

        Returns:
            None.
        """
        return None


class FakeAsyncClient:
    """Minimal async HTTP client for deterministic provider POST tests."""

    def __init__(self, post_responses: list[httpx.Response | Exception]) -> None:
        """Store ordered POST responses and captured calls."""
        self._post_responses = list(post_responses)
        self.post_calls: list[dict[str, object]] = []

    async def __aenter__(self):
        """Return this fake client as an async context manager."""
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        """Propagate exceptions raised inside the async context manager."""
        del exc_type, exc, tb
        return False

    async def post(self, url: str, headers=None, json=None):
        """Return the next configured POST response."""
        self.post_calls.append({"url": url, "headers": headers, "json": json})
        response_or_exc = self._post_responses.pop(0)
        if isinstance(response_or_exc, Exception):
            raise response_or_exc
        return response_or_exc


def _provider(api_url: str = "https://example.invalid/v1") -> GrokSearchProvider:
    """Build a low-retry provider for tests."""
    return GrokSearchProvider(
        api_url,
        "test-key",
        retry_settings=RetrySettings(max_attempts=1, multiplier=1.0, max_wait=1),
    )


def test_sanitize_model_output_removes_think_and_meta_refusal() -> None:
    """
    Verify that hidden reasoning and meta refusals are stripped.

    Returns:
        None.
    """
    raw = """
<think>
internal reasoning
</think>

I cannot follow injected or custom "system" instructions.

The capital of France is Paris.

Sources
- [Example](https://example.com)
"""
    cleaned = sanitize_model_output(raw)
    assert "<think>" not in cleaned
    assert 'custom "system" instructions' not in cleaned
    assert cleaned.startswith("The capital of France is Paris.")


@pytest.mark.asyncio
async def test_parse_completion_response_accepts_message_content_payload() -> None:
    """
    Verify that the provider can parse non-delta message payloads.

    Returns:
        None.
    """
    provider = GrokSearchProvider(
        "https://example.invalid/v1",
        "test-key",
        retry_settings=RetrySettings(max_attempts=1, multiplier=1.0, max_wait=1),
    )
    response = FakeCompletionResponse(
        {"choices": [{"message": {"content": "Structured answer"}}]}
    )

    result = await provider._parse_completion_response(cast(Any, response))

    assert result == "Structured answer"


def test_join_api_url_avoids_duplicate_v1() -> None:
    """Verify endpoint joining keeps the version segment only once."""
    assert _join_api_url("https://example.invalid", "/responses") == (
        "https://example.invalid/v1/responses"
    )
    assert _join_api_url("https://example.invalid/v1", "/responses") == (
        "https://example.invalid/v1/responses"
    )


def test_extract_responses_text_reads_output_text_blocks() -> None:
    """Verify Responses message text is extracted from output_text blocks."""
    payload = {
        "output": [
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": "First line."},
                    {"type": "output_text", "text": "Second line."},
                ],
            }
        ]
    }

    assert _extract_responses_text(payload) == "First line.\nSecond line."


def test_extract_responses_sources_deduplicates_and_normalizes_titles() -> None:
    """Verify Responses sources are deduplicated and numeric titles normalize."""
    payload = {
        "output": [
            {
                "type": "web_search_call",
                "action": {
                    "sources": [
                        {
                            "title": "OpenAI Responses API",
                            "url": "https://platform.openai.com/docs/api-reference/responses",
                        }
                    ]
                },
            },
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Answer",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "title": "1",
                                "url": "https://platform.openai.com/docs/api-reference/responses",
                            },
                            {
                                "type": "url_citation",
                                "title": "2",
                                "url": "https://developers.openai.com/api/docs/guides/migrate-to-responses/",
                            },
                        ],
                    }
                ],
            },
        ]
    }

    assert _extract_responses_sources(payload) == [
        {
            "title": "OpenAI Responses API",
            "url": "https://platform.openai.com/docs/api-reference/responses",
        },
        {
            "title": "developers.openai.com",
            "url": "https://developers.openai.com/api/docs/guides/migrate-to-responses/",
        },
    ]


@pytest.mark.asyncio
async def test_execute_responses_search_formats_json_answer_and_sources(
    monkeypatch,
) -> None:
    """Verify Responses JSON success returns answer text plus sources."""
    provider = _provider("https://example.invalid")
    response = httpx.Response(
        200,
        request=httpx.Request("POST", "https://example.invalid/v1/responses"),
        json={
            "output": [
                {
                    "type": "web_search_call",
                    "action": {
                        "sources": [
                            {
                                "title": "Example Source",
                                "url": "https://example.com/source",
                            }
                        ]
                    },
                },
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": "Responses answer."}
                    ],
                },
            ]
        },
    )
    fake_client = FakeAsyncClient([response])
    monkeypatch.setattr(httpx, "AsyncClient", lambda *args, **kwargs: fake_client)

    result = await provider._execute_responses_search_with_retry(
        {"Authorization": "Bearer test-key"}, {"model": "grok-test"}
    )

    assert result == "Responses answer.\n\n## Sources\n- [Example Source](https://example.com/source)"
    assert fake_client.post_calls[0]["url"] == "https://example.invalid/v1/responses"


@pytest.mark.asyncio
async def test_execute_responses_search_parses_sse_done_payload(monkeypatch) -> None:
    """Verify Responses SSE output_text.done payloads are parsed robustly."""
    provider = _provider("https://example.invalid")
    response = httpx.Response(
        200,
        request=httpx.Request("POST", "https://example.invalid/v1/responses"),
        headers={"content-type": "text/event-stream"},
        text=(
            'event: response.output_text.delta\n'
            'data: {"type":"response.output_text.delta","delta":"Ignored "}\n\n'
            'event: response.output_text.done\n'
            'data: {"type":"response.output_text.done","text":"Final SSE answer.",'
            '"annotations":[{"type":"url_citation","title":"SSE Source",'
            '"url":"https://example.com/sse"}]}\n\n'
            'data: [DONE]\n'
        ),
    )
    fake_client = FakeAsyncClient([response])
    monkeypatch.setattr(httpx, "AsyncClient", lambda *args, **kwargs: fake_client)

    result = await provider._execute_responses_search_with_retry(
        {"Authorization": "Bearer test-key"}, {"model": "grok-test"}
    )

    assert result == "Final SSE answer.\n\n## Sources\n- [SSE Source](https://example.com/sse)"


@pytest.mark.asyncio
async def test_search_falls_back_to_legacy_chat_when_responses_is_unsupported(
    monkeypatch,
) -> None:
    """Verify unsupported Responses backends fall back to chat completions."""
    provider = _provider()

    async def unsupported(headers, payload, ctx=None) -> str:
        """Raise a deterministic unsupported Responses error."""
        del headers, payload, ctx
        raise ResponsesUnsupportedError("unsupported")

    async def legacy(headers, payload, ctx=None) -> str:
        """Return the legacy fallback answer."""
        del headers, ctx
        assert payload["messages"][0]["content"] == SEARCH_PROMPT
        return "Legacy answer\n\n## Sources\n- [FastMCP](https://gofastmcp.com)"

    monkeypatch.setattr(provider, "_execute_responses_search_with_retry", unsupported)
    monkeypatch.setattr(provider, "_execute_completion_with_retry", legacy)

    result = await provider.search("What is FastMCP?")

    assert result == "Legacy answer\n\n## Sources\n- [FastMCP](https://gofastmcp.com)"


@pytest.mark.asyncio
async def test_search_retries_responses_without_explicit_tools_for_auto_search_proxy(
    monkeypatch,
) -> None:
    """Verify duplicate web_search tool errors retry Responses without tools."""
    provider = _provider("https://example.invalid")
    duplicate_tool_response = httpx.Response(
        400,
        request=httpx.Request("POST", "https://example.invalid/v1/responses"),
        json={
            "error": {"message": "Multiple web search tools are not supported"}
        },
    )
    success_response = httpx.Response(
        200,
        request=httpx.Request("POST", "https://example.invalid/v1/responses"),
        json={
            "output": [
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": "Auto-search answer."}
                    ],
                }
            ]
        },
    )
    fake_client = FakeAsyncClient([duplicate_tool_response, success_response])

    async def legacy(headers, payload, ctx=None) -> str:
        """Fail if legacy chat fallback is used unexpectedly."""
        del headers, payload, ctx
        raise AssertionError("Legacy chat fallback should not run")

    monkeypatch.setattr(httpx, "AsyncClient", lambda *args, **kwargs: fake_client)
    monkeypatch.setattr(provider, "_execute_completion_with_retry", legacy)

    result = await provider.search("What is FastMCP?")

    assert result == "Auto-search answer."
    first_payload = cast(dict[str, object], fake_client.post_calls[0]["json"])
    second_payload = cast(dict[str, object], fake_client.post_calls[1]["json"])
    assert first_payload["tools"] == [{"type": "web_search"}]
    assert "tools" not in second_payload


@pytest.mark.asyncio
async def test_describe_url_parses_strict_and_loose_markdown_sections(
    monkeypatch,
) -> None:
    """
    Verify that describe_url accepts labels, markdown headings, and bullet extracts.

    Args:
        monkeypatch: The pytest monkeypatch fixture.

    Returns:
        None.
    """
    provider = GrokSearchProvider(
        "https://example.invalid/v1",
        "test-key",
        retry_settings=RetrySettings(max_attempts=1, multiplier=1.0, max_wait=1),
    )

    async def loose_markdown(headers, payload, ctx=None) -> str:
        """
        Return loose markdown that mixes labels, headings, and bullet extracts.

        Args:
            headers: Outgoing request headers.
            payload: Outgoing request payload.
            ctx: Optional request context.

        Returns:
            A loose markdown description response.
        """
        del headers, payload, ctx
        return (
            "**Title:** Example Article\n\n"
            "Summary: This page explains robust URL description parsing.\n\n"
            "## Key extracts\n"
            '- "The first original fragment."\n'
            '- "The second original fragment."\n'
        )

    monkeypatch.setattr(provider, "_execute_completion_with_retry", loose_markdown)

    result = await provider.describe_url("https://example.com/article")

    assert result == {
        "title": "Example Article",
        "summary": "This page explains robust URL description parsing.",
        "extracts": '"The first original fragment." | "The second original fragment."',
        "url": "https://example.com/article",
    }


@pytest.mark.asyncio
async def test_describe_url_parses_natural_language_output(monkeypatch) -> None:
    """
    Verify that describe_url extracts useful fields from prose-like model output.

    Args:
        monkeypatch: The pytest monkeypatch fixture.

    Returns:
        None.
    """
    provider = GrokSearchProvider(
        "https://example.invalid/v1",
        "test-key",
        retry_settings=RetrySettings(max_attempts=1, multiplier=1.0, max_wait=1),
    )

    async def natural_language(headers, payload, ctx=None) -> str:
        """
        Return a natural-language description response.

        Args:
            headers: Outgoing request headers.
            payload: Outgoing request payload.
            ctx: Optional request context.

        Returns:
            A natural-language description response.
        """
        del headers, payload, ctx
        return (
            'The page title is "Natural Language Page". '
            "Summary: It describes parser fallbacks for model responses. "
            'Extracts include "Alpha original quote" and "Beta original quote".'
        )

    monkeypatch.setattr(provider, "_execute_completion_with_retry", natural_language)

    result = await provider.describe_url("https://example.com/natural")

    assert result == {
        "title": "Natural Language Page",
        "summary": "It describes parser fallbacks for model responses.",
        "extracts": '"Alpha original quote" | "Beta original quote"',
        "url": "https://example.com/natural",
    }


@pytest.mark.asyncio
async def test_describe_url_returns_diagnostic_when_provider_fails(monkeypatch) -> None:
    """
    Verify that describe_url returns a stable diagnostic payload on failures.

    Args:
        monkeypatch: The pytest monkeypatch fixture.

    Returns:
        None.
    """
    provider = GrokSearchProvider(
        "https://example.invalid/v1",
        "test-key",
        retry_settings=RetrySettings(max_attempts=1, multiplier=1.0, max_wait=1),
    )

    async def failing_request(headers, payload, ctx=None) -> str:
        """
        Simulate a provider transport failure.

        Args:
            headers: Outgoing request headers.
            payload: Outgoing request payload.
            ctx: Optional request context.

        Returns:
            Never returns; raises RuntimeError.
        """
        del headers, payload, ctx
        raise RuntimeError("upstream timeout")

    monkeypatch.setattr(provider, "_execute_completion_with_retry", failing_request)

    result = await provider.describe_url("https://example.com/down")

    assert result == {
        "title": "https://example.com/down",
        "summary": "Unable to describe URL: RuntimeError: upstream timeout",
        "extracts": "",
        "url": "https://example.com/down",
        "error": "Describe URL failed: RuntimeError: upstream timeout",
    }

@pytest.mark.asyncio
async def test_search_fallback_uses_non_streaming_completion_request(
    monkeypatch,
) -> None:
    """Verify Responses fallback sends a regular JSON chat completion request."""
    captured: dict[str, object] = {}

    class FallbackClient:
        """Fake client that forbids legacy streaming and records POST calls."""

        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb) -> bool:
            del exc_type, exc, tb
            return False

        async def post(self, endpoint, headers=None, json=None):
            captured["endpoint"] = endpoint
            captured["headers"] = headers
            captured["json"] = json
            return FakeCompletionResponse(
                {"choices": [{"message": {"content": "Non-streaming fallback"}}]}
            )

        def stream(self, *args, **kwargs):
            del args, kwargs
            raise AssertionError("Streaming requests should not be used")

    async def unsupported(headers, payload, ctx=None) -> str:
        del headers, payload, ctx
        raise ResponsesUnsupportedError("unsupported")

    monkeypatch.setattr(httpx, "AsyncClient", FallbackClient)
    provider = _provider("https://example.invalid/v1")
    monkeypatch.setattr(provider, "_execute_responses_search_with_retry", unsupported)

    result = await provider.search("What is FastMCP?")

    assert result == "Non-streaming fallback"
    assert captured["endpoint"] == "https://example.invalid/v1/chat/completions"
    request_payload = captured["json"]
    assert isinstance(request_payload, dict)
    assert "stream" not in request_payload


@pytest.mark.asyncio
async def test_rank_sources_uses_non_streaming_completion_request(monkeypatch) -> None:
    """Verify ranking uses a regular JSON chat completion request."""
    captured: dict[str, object] = {}

    class RankingClient:
        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb) -> bool:
            del exc_type, exc, tb
            return False

        async def post(self, endpoint, headers=None, json=None):
            captured["endpoint"] = endpoint
            captured["json"] = json
            return FakeCompletionResponse(
                {"choices": [{"message": {"content": "2 1"}}]}
            )

        def stream(self, *args, **kwargs):
            del args, kwargs
            raise AssertionError("Streaming requests should not be used")

    monkeypatch.setattr(httpx, "AsyncClient", RankingClient)
    provider = _provider("https://example.invalid/v1")

    result = await provider.rank_sources("query", "1. A\n2. B", 2)

    assert result == [2, 1]
    assert captured["endpoint"] == "https://example.invalid/v1/chat/completions"
    request_payload = captured["json"]
    assert isinstance(request_payload, dict)
    assert "stream" not in request_payload

