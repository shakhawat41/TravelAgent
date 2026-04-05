"""Unit tests for retry_with_backoff (mocked asyncio.sleep — no real delays)."""

from unittest.mock import AsyncMock, patch

import httpx
import pytest

from travel_planner.services.retry import RetryableError, retry_with_backoff


# ── Helpers ──────────────────────────────────────────────────────────────

def _make_response(status_code: int) -> httpx.Response:
    """Build a minimal httpx.Response with the given status code."""
    return httpx.Response(status_code=status_code, request=httpx.Request("GET", "https://example.com"))


def _http_status_error(status_code: int) -> httpx.HTTPStatusError:
    resp = _make_response(status_code)
    return httpx.HTTPStatusError("error", request=resp.request, response=resp)


# ── Success on first call ────────────────────────────────────────────────

@patch("travel_planner.services.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_returns_result_on_first_success(mock_sleep: AsyncMock) -> None:
    func = AsyncMock(return_value="ok")
    result = await retry_with_backoff(func)
    assert result == "ok"
    func.assert_awaited_once()
    mock_sleep.assert_not_awaited()


# ── Retries on retryable HTTP status codes ───────────────────────────────

@pytest.mark.parametrize("status_code", [429, 500, 502, 503, 504])
@patch("travel_planner.services.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_retries_on_retryable_status_then_succeeds(
    mock_sleep: AsyncMock, status_code: int
) -> None:
    func = AsyncMock(side_effect=[_http_status_error(status_code), "ok"])
    result = await retry_with_backoff(func, max_retries=3)
    assert result == "ok"
    assert func.await_count == 2
    mock_sleep.assert_awaited_once()


# ── Non-retryable HTTP status raises immediately ─────────────────────────

@patch("travel_planner.services.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_raises_immediately_on_non_retryable_status(mock_sleep: AsyncMock) -> None:
    func = AsyncMock(side_effect=_http_status_error(404))
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        await retry_with_backoff(func)
    assert exc_info.value.response.status_code == 404
    func.assert_awaited_once()
    mock_sleep.assert_not_awaited()


# ── Retries on TimeoutException ──────────────────────────────────────────

@patch("travel_planner.services.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_retries_on_timeout_exception(mock_sleep: AsyncMock) -> None:
    func = AsyncMock(side_effect=[httpx.TimeoutException("timed out"), "ok"])
    result = await retry_with_backoff(func, max_retries=2)
    assert result == "ok"
    assert func.await_count == 2


# ── Retries on ConnectError ──────────────────────────────────────────────

@patch("travel_planner.services.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_retries_on_connect_error(mock_sleep: AsyncMock) -> None:
    func = AsyncMock(side_effect=[httpx.ConnectError("refused"), "ok"])
    result = await retry_with_backoff(func, max_retries=2)
    assert result == "ok"
    assert func.await_count == 2


# ── Retries on RetryableError ────────────────────────────────────────────

@patch("travel_planner.services.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_retries_on_retryable_error(mock_sleep: AsyncMock) -> None:
    func = AsyncMock(side_effect=[RetryableError("transient"), "ok"])
    result = await retry_with_backoff(func, max_retries=2)
    assert result == "ok"
    assert func.await_count == 2


# ── Exhausted retries raises last exception ──────────────────────────────

@patch("travel_planner.services.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_raises_after_all_retries_exhausted(mock_sleep: AsyncMock) -> None:
    exc = _http_status_error(503)
    func = AsyncMock(side_effect=exc)
    with pytest.raises(httpx.HTTPStatusError):
        await retry_with_backoff(func, max_retries=2)
    # initial + 2 retries = 3 calls
    assert func.await_count == 3
    assert mock_sleep.await_count == 2


# ── Backoff timing ───────────────────────────────────────────────────────

@patch("travel_planner.services.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_backoff_timing_with_defaults(mock_sleep: AsyncMock) -> None:
    """Verify exponential backoff: 500ms, 1000ms, 2000ms."""
    func = AsyncMock(side_effect=[
        _http_status_error(429),
        _http_status_error(429),
        _http_status_error(429),
        "ok",
    ])
    result = await retry_with_backoff(func, max_retries=3)
    assert result == "ok"
    sleep_args = [call.args[0] for call in mock_sleep.await_args_list]
    assert sleep_args == pytest.approx([0.5, 1.0, 2.0])


@patch("travel_planner.services.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_backoff_capped_at_max(mock_sleep: AsyncMock) -> None:
    """Verify backoff is capped at backoff_max_ms."""
    func = AsyncMock(side_effect=[
        _http_status_error(500),
        _http_status_error(500),
        _http_status_error(500),
        "ok",
    ])
    result = await retry_with_backoff(
        func,
        max_retries=3,
        backoff_base_ms=2000,
        backoff_multiplier=3.0,
        backoff_max_ms=5000,
    )
    assert result == "ok"
    sleep_args = [call.args[0] for call in mock_sleep.await_args_list]
    # 2000ms, min(6000, 5000)=5000ms, min(18000, 5000)=5000ms
    assert sleep_args == pytest.approx([2.0, 5.0, 5.0])


# ── Args / kwargs forwarding ────────────────────────────────────────────

@patch("travel_planner.services.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_forwards_args_and_kwargs(mock_sleep: AsyncMock) -> None:
    func = AsyncMock(return_value="done")
    await retry_with_backoff(func, "a", "b", max_retries=1, key="val")
    func.assert_awaited_once_with("a", "b", key="val")


# ── Unrelated exceptions propagate immediately ──────────────────────────

@patch("travel_planner.services.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_unrelated_exception_propagates(mock_sleep: AsyncMock) -> None:
    func = AsyncMock(side_effect=ValueError("bad input"))
    with pytest.raises(ValueError, match="bad input"):
        await retry_with_backoff(func)
    func.assert_awaited_once()
    mock_sleep.assert_not_awaited()


# ── Zero retries means single attempt ───────────────────────────────────

@patch("travel_planner.services.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_zero_retries_single_attempt(mock_sleep: AsyncMock) -> None:
    func = AsyncMock(side_effect=_http_status_error(500))
    with pytest.raises(httpx.HTTPStatusError):
        await retry_with_backoff(func, max_retries=0)
    func.assert_awaited_once()
    mock_sleep.assert_not_awaited()
