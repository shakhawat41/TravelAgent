"""Web browser tool for fetching, searching, and extracting web content."""

import asyncio
from typing import Optional

import httpx
from bs4 import BeautifulSoup

from platform.models import SearchResult


class WebBrowserTool:
    """Tool for web content fetching, searching, and HTML text extraction.

    Uses httpx for async HTTP requests, BeautifulSoup for HTML parsing,
    and an asyncio.Semaphore for rate limiting.
    """

    def __init__(
        self,
        timeout: float = 10.0,
        rate_limit: float = 1.0,
        search_api_key: Optional[str] = None,
    ) -> None:
        self.timeout = timeout
        self.rate_limit = rate_limit
        self.search_api_key = search_api_key
        # Semaphore controls concurrent requests; floor to at least 1
        max_concurrent = max(1, int(rate_limit))
        self._semaphore = asyncio.Semaphore(max_concurrent)

    async def fetch(self, url: str) -> str:
        """Fetch a URL and return extracted text content.

        Raises a descriptive error including the HTTP status code and URL
        on any failure.
        """
        async with self._semaphore:
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.get(url, follow_redirects=True)
                    response.raise_for_status()
                    return await self.extract_text(response.text)
            except httpx.HTTPStatusError as exc:
                raise RuntimeError(
                    f"HTTP error {exc.response.status_code} fetching URL: {url}"
                ) from exc
            except httpx.TimeoutException as exc:
                raise RuntimeError(
                    f"Timeout after {self.timeout}s fetching URL: {url}"
                ) from exc
            except httpx.RequestError as exc:
                raise RuntimeError(
                    f"Request error fetching URL: {url} — {exc}"
                ) from exc

    async def search(
        self, query: str, num_results: int = 5
    ) -> list[SearchResult]:
        """Execute a web search and return results.

        Uses a configurable search engine API. Requires ``search_api_key``
        to be set at construction time.  The implementation targets a
        Google-compatible Custom Search JSON API by default.
        """
        if not self.search_api_key:
            raise RuntimeError(
                "search_api_key is required to perform web searches"
            )

        search_url = "https://www.googleapis.com/customsearch/v1"
        params = {
            "key": self.search_api_key,
            "q": query,
            "num": min(num_results, 10),
        }

        async with self._semaphore:
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.get(
                        search_url, params=params, follow_redirects=True
                    )
                    response.raise_for_status()
                    data = response.json()
            except httpx.HTTPStatusError as exc:
                raise RuntimeError(
                    f"HTTP error {exc.response.status_code} searching: {search_url}"
                ) from exc
            except httpx.TimeoutException as exc:
                raise RuntimeError(
                    f"Timeout after {self.timeout}s during web search"
                ) from exc
            except httpx.RequestError as exc:
                raise RuntimeError(
                    f"Request error during web search — {exc}"
                ) from exc

        results: list[SearchResult] = []
        for item in data.get("items", []):
            results.append(
                SearchResult(
                    title=item.get("title", ""),
                    url=item.get("link", ""),
                    snippet=item.get("snippet", ""),
                )
            )
        return results[:num_results]

    async def extract_text(self, html: str) -> str:
        """Parse HTML and extract meaningful text content.

        Strips script, style, nav, and ad-related elements before
        extracting visible text.
        """
        soup = BeautifulSoup(html, "html.parser")

        # Remove boilerplate / non-content elements
        tags_to_remove = [
            "script",
            "style",
            "nav",
            "header",
            "footer",
            "aside",
            "noscript",
            "iframe",
        ]
        for tag_name in tags_to_remove:
            for element in soup.find_all(tag_name):
                element.decompose()

        # Remove ad-related elements by common class/id patterns
        ad_patterns = ["ad", "ads", "advert", "advertisement", "banner", "sponsor"]
        for pattern in ad_patterns:
            for element in soup.find_all(
                attrs={"class": lambda c: c and pattern in str(c).lower()}
            ):
                element.decompose()
            for element in soup.find_all(
                attrs={"id": lambda i: i and pattern in str(i).lower()}
            ):
                element.decompose()

        # Extract text, collapse whitespace
        text = soup.get_text(separator="\n")
        lines = [line.strip() for line in text.splitlines()]
        # Drop empty lines and join
        return "\n".join(line for line in lines if line)
