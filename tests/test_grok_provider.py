"""Regression tests for Grok provider parsing helpers."""

from typing import Any, cast

import pytest

from grok_search.providers.grok import GrokSearchProvider
from grok_search.runtime import RetrySettings
from grok_search.utils import sanitize_model_output


class FakeStreamResponse:
    """
    Minimal async streaming response used for provider parsing tests.

    Attributes:
        lines: The streamed response lines.
    """

    def __init__(self, lines: list[str]) -> None:
        """
        Store the fake stream lines for later iteration.

        Args:
            lines: The streamed text lines exposed by aiter_lines.

        Returns:
            None.
        """
        self.lines = lines

    async def aiter_lines(self):
        """
        Yield the configured lines as an async iterator.

        Returns:
            An async iterator over the configured lines.
        """
        for line in self.lines:
            yield line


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
async def test_parse_streaming_response_accepts_message_content_payload() -> None:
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
    response = FakeStreamResponse(
        [
            'data: {"choices":[{"message":{"content":"Structured answer"}}]}',
            "data: [DONE]",
        ]
    )

    result = await provider._parse_streaming_response(cast(Any, response))

    assert result == "Structured answer"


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

    monkeypatch.setattr(provider, "_execute_stream_with_retry", loose_markdown)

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

    monkeypatch.setattr(provider, "_execute_stream_with_retry", natural_language)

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

    monkeypatch.setattr(provider, "_execute_stream_with_retry", failing_request)

    result = await provider.describe_url("https://example.com/down")

    assert result == {
        "title": "https://example.com/down",
        "summary": "Unable to describe URL: RuntimeError: upstream timeout",
        "extracts": "",
        "url": "https://example.com/down",
        "error": "Describe URL failed: RuntimeError: upstream timeout",
    }
