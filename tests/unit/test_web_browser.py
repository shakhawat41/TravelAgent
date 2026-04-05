"""Unit tests for the WebBrowserTool class."""

import asyncio

import httpx
import pytest
import pytest_asyncio
import respx

from platform.web_browser import WebBrowserTool


@pytest.fixture
def browser():
    """Create a WebBrowserTool with default settings."""
    return WebBrowserTool(timeout=5.0, rate_limit=5.0)


# ------------------------------------------------------------------
# extract_text tests
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extract_text_basic(browser):
    """extract_text should return paragraph text from simple HTML."""
    html = "<html><body><p>Hello world</p></body></html>"
    text = await browser.extract_text(html)
    assert "Hello world" in text


@pytest.mark.asyncio
async def test_extract_text_strips_script_and_style(browser):
    """extract_text should remove script and style content."""
    html = (
        "<html><body>"
        "<script>var x = 1;</script>"
        "<style>.foo { color: red; }</style>"
        "<p>Visible content</p>"
        "</body></html>"
    )
    text = await browser.extract_text(html)
    assert "Visible content" in text
    assert "var x" not in text
    assert "color: red" not in text


@pytest.mark.asyncio
async def test_extract_text_strips_nav(browser):
    """extract_text should remove nav elements."""
    html = (
        "<html><body>"
        "<nav><a href='/'>Home</a><a href='/about'>About</a></nav>"
        "<p>Main content here</p>"
        "</body></html>"
    )
    text = await browser.extract_text(html)
    assert "Main content here" in text
    assert "Home" not in text
    assert "About" not in text


@pytest.mark.asyncio
async def test_extract_text_strips_ad_elements(browser):
    """extract_text should remove elements with ad-related classes/ids."""
    html = (
        '<html><body>'
        '<div class="advertisement">Buy now!</div>'
        '<div id="ad-banner">Sponsored</div>'
        '<p>Real content</p>'
        '</body></html>'
    )
    text = await browser.extract_text(html)
    assert "Real content" in text
    assert "Buy now" not in text
    assert "Sponsored" not in text


@pytest.mark.asyncio
async def test_extract_text_empty_html(browser):
    """extract_text on empty HTML should return empty string."""
    text = await browser.extract_text("")
    assert text == ""


# ------------------------------------------------------------------
# fetch tests (mocked HTTP)
# ------------------------------------------------------------------


@pytest.mark.asyncio
@respx.mock
async def test_fetch_success(browser):
    """fetch should return extracted text from a successful response."""
    html = "<html><body><p>Fetched content</p></body></html>"
    respx.get("https://example.com/page").mock(
        return_value=httpx.Response(200, text=html)
    )
    result = await browser.fetch("https://example.com/page")
    assert "Fetched content" in result


@pytest.mark.asyncio
@respx.mock
async def test_fetch_http_error_includes_status_and_url(browser):
    """fetch should raise RuntimeError with status code and URL on HTTP error."""
    respx.get("https://example.com/missing").mock(
        return_value=httpx.Response(404)
    )
    with pytest.raises(RuntimeError, match="404"):
        await browser.fetch("https://example.com/missing")


@pytest.mark.asyncio
@respx.mock
async def test_fetch_server_error_includes_status_and_url(browser):
    """fetch should include 500 status code and URL in error."""
    respx.get("https://example.com/error").mock(
        return_value=httpx.Response(500)
    )
    with pytest.raises(RuntimeError, match="500") as exc_info:
        await browser.fetch("https://example.com/error")
    assert "https://example.com/error" in str(exc_info.value)


@pytest.mark.asyncio
async def test_fetch_timeout():
    """fetch should raise RuntimeError on timeout."""
    # Use a very short timeout to trigger timeout quickly
    tool = WebBrowserTool(timeout=0.001, rate_limit=5.0)
    with pytest.raises(RuntimeError, match="[Tt]imeout"):
        await tool.fetch("https://httpbin.org/delay/10")


# ------------------------------------------------------------------
# search tests
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_requires_api_key(browser):
    """search should raise RuntimeError when no API key is set."""
    with pytest.raises(RuntimeError, match="search_api_key"):
        await browser.search("test query")


@pytest.mark.asyncio
@respx.mock
async def test_search_returns_results():
    """search should return SearchResult objects from API response."""
    tool = WebBrowserTool(
        timeout=5.0, rate_limit=5.0, search_api_key="test-key"
    )
    mock_response = {
        "items": [
            {
                "title": "Result 1",
                "link": "https://example.com/1",
                "snippet": "First result snippet",
            },
            {
                "title": "Result 2",
                "link": "https://example.com/2",
                "snippet": "Second result snippet",
            },
        ]
    }
    respx.get("https://www.googleapis.com/customsearch/v1").mock(
        return_value=httpx.Response(200, json=mock_response)
    )
    results = await tool.search("test query", num_results=2)
    assert len(results) == 2
    assert results[0].title == "Result 1"
    assert results[0].url == "https://example.com/1"
    assert results[1].snippet == "Second result snippet"


# ------------------------------------------------------------------
# rate limiting tests
# ------------------------------------------------------------------


@pytest.mark.asyncio
@respx.mock
async def test_rate_limiting_semaphore():
    """Rate limiting should constrain concurrent requests via semaphore."""
    tool = WebBrowserTool(timeout=5.0, rate_limit=1.0)
    # Semaphore should be 1 (max(1, int(1.0)))
    assert tool._semaphore._value == 1

    html = "<html><body><p>OK</p></body></html>"
    respx.get("https://example.com/a").mock(
        return_value=httpx.Response(200, text=html)
    )
    respx.get("https://example.com/b").mock(
        return_value=httpx.Response(200, text=html)
    )

    # Both requests should succeed (sequentially due to semaphore=1)
    results = await asyncio.gather(
        tool.fetch("https://example.com/a"),
        tool.fetch("https://example.com/b"),
    )
    assert len(results) == 2
    assert all("OK" in r for r in results)
