"""Retry utility with exponential backoff for external API calls."""

import asyncio
import logging
from typing import Any, Callable, Coroutine

import httpx

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class RetryableError(Exception):
    """Raised by providers to explicitly trigger retry logic."""


async def retry_with_backoff(
    func: Callable[..., Coroutine[Any, Any, Any]],
    *args: Any,
    max_retries: int = 3,
    backoff_base_ms: float = 500,
    backoff_multiplier: float = 2.0,
    backoff_max_ms: float = 5000,
    **kwargs: Any,
) -> Any:
    """Call *func* with retries and exponential backoff.

    Parameters
    ----------
    func:
        An async callable to invoke as ``await func(*args, **kwargs)``.
    max_retries:
        Maximum number of retry attempts after the initial call.
        The function is called up to ``max_retries + 1`` times total.
    backoff_base_ms:
        Base wait time in milliseconds for the first retry.
    backoff_multiplier:
        Multiplier applied to the base for each successive attempt.
    backoff_max_ms:
        Upper cap on the computed wait time in milliseconds.

    Retryable conditions
    --------------------
    * ``httpx.HTTPStatusError`` with a status code in
      ``{429, 500, 502, 503, 504}``
    * ``httpx.TimeoutException``
    * ``httpx.ConnectError``
    * ``RetryableError``

    Any other exception is raised immediately without retry.
    """
    last_exc: BaseException | None = None

    for attempt in range(max_retries + 1):
        try:
            return await func(*args, **kwargs)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in RETRYABLE_STATUS_CODES:
                raise
            last_exc = exc
        except (httpx.TimeoutException, httpx.ConnectError) as exc:
            last_exc = exc
        except RetryableError as exc:
            last_exc = exc

        if attempt == max_retries:
            break

        wait_ms = min(
            backoff_base_ms * (backoff_multiplier ** attempt),
            backoff_max_ms,
        )
        logger.warning(
            "Retry %d/%d after %.0f ms – %s",
            attempt + 1,
            max_retries,
            wait_ms,
            last_exc,
        )
        await asyncio.sleep(wait_ms / 1000)

    # All retries exhausted – raise the last exception.
    raise last_exc  # type: ignore[misc]
