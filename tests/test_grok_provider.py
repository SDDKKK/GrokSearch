"""Regression tests for Grok provider parsing helpers."""

from typing import Any, cast

import httpx
import pytest

from grok_search.providers.grok import GrokSearchProvider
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


@pytest.mark.asyncio
async def test_search_uses_non_streaming_completion_request(monkeypatch) -> None:
    """
    Verify that search sends a regular JSON completion request.

    Args:
        monkeypatch: The pytest monkeypatch fixture.

    Returns:
        None.
    """
    captured: dict[str, object] = {}

    class FakeAsyncClient:
        """
        Fake async HTTP client for completion request assertions.
        """

        def __init__(self, *args, **kwargs) -> None:
            """
            Ignore constructor arguments from httpx.AsyncClient.

            Args:
                *args: Positional constructor arguments.
                **kwargs: Keyword constructor arguments.

            Returns:
                None.
            """
            del args, kwargs

        async def __aenter__(self):
            """
            Enter the async context manager.

            Returns:
                The fake client itself.
            """
            return self

        async def __aexit__(self, exc_type, exc, tb) -> bool:
            """
            Exit the async context manager.

            Args:
                exc_type: The exception type, if any.
                exc: The exception instance, if any.
                tb: The traceback object, if any.

            Returns:
                False to propagate exceptions.
            """
            del exc_type, exc, tb
            return False

        async def post(self, endpoint, headers=None, json=None):
            """
            Record the outgoing completion request and return an answer.

            Args:
                endpoint: The requested endpoint URL.
                headers: Outgoing request headers.
                json: Outgoing JSON request body.

            Returns:
                A fake successful response.
            """
            captured["endpoint"] = endpoint
            captured["headers"] = headers
            captured["json"] = json
            return FakeCompletionResponse(
                {"choices": [{"message": {"content": "Non-streaming answer"}}]}
            )

        def stream(self, *args, **kwargs):
            """
            Fail if the provider uses a streaming request path.

            Args:
                *args: Positional stream arguments.
                **kwargs: Keyword stream arguments.

            Raises:
                AssertionError: Always raised because streaming is forbidden.
            """
            del args, kwargs
            raise AssertionError("Streaming requests should not be used")

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    provider = GrokSearchProvider(
        "https://example.invalid/v1",
        "test-key",
        retry_settings=RetrySettings(max_attempts=1, multiplier=1.0, max_wait=1),
    )

    result = await provider.search("What is FastMCP?")

    assert result == "Non-streaming answer"
    assert captured["endpoint"] == "https://example.invalid/v1/chat/completions"
    request_payload = captured["json"]
    assert isinstance(request_payload, dict)
    assert "stream" not in request_payload
