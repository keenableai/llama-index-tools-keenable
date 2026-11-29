"""Keenable tool spec for LlamaIndex: web search and page fetch."""

from __future__ import annotations

from typing import List, Optional

from llama_index.core.schema import Document
from llama_index.core.tools.tool_spec.base import BaseToolSpec

from llama_index.tools.keenable._client import (
    KeenableError,
    _redact,
    keenable_fetch,
    keenable_post,
    reject_private_fetch_target,
    resolve_api_key,
)


MAX_OBJECTIVE_CHARS = 1000
MAX_RESULTS_LIMIT = 50


def _check_max_results(max_results: Optional[int]) -> Optional[int]:
    """Return ``max_results`` if it is ``None`` or an int in 1..50, else raise."""
    if max_results is None:
        return None
    # bool is an int subclass; True would otherwise pass as 1.
    if (
        isinstance(max_results, bool)
        or not isinstance(max_results, int)
        or not 1 <= max_results <= MAX_RESULTS_LIMIT
    ):
        msg = (
            f"max_results is {max_results!r}; it must be a whole number from 1 "
            f"to {MAX_RESULTS_LIMIT}."
        )
        raise KeenableError(msg)
    return max_results


class KeenableToolSpec(BaseToolSpec):
    """Keenable web-search and page-fetch tools for LlamaIndex agents.

    Keyless by default: with no API key the keyless public endpoints are used.
    Provide an API key (constructor arg or the ``KEENABLE_API_KEY`` environment
    variable) to use the authenticated endpoints; a key lifts the keyless
    hourly cap, and the per-second limit then applies per organization rather
    than per IP address.

    The API endpoint is read from ``KEENABLE_API_URL`` (HTTPS enforced), never a
    function argument, so the model cannot redirect requests.
    """

    spec_functions = ["search", "fetch"]

    def __init__(
        self,
        api_key: Optional[str] = None,
        mode: str = "pro",
        timeout: float = 30.0,
        max_results: Optional[int] = None,
    ) -> None:
        """Initialize the tool spec.

        Args:
            api_key: Optional Keenable API key. Falls back to ``KEENABLE_API_KEY``;
                with no key the keyless public endpoints are used.
            mode: Default search mode, ``"pro"`` (default).
            timeout: Per-request timeout in seconds.
            max_results: Default number of results per search, 1 to 50. ``None``
                (default) leaves it to the API (10). A per-call ``max_results``
                overrides it.

        """
        self._api_key = resolve_api_key(api_key)
        self._mode = mode
        self._timeout = timeout
        self._max_results = _check_max_results(max_results)

    def search(
        self,
        query: str,
        site: Optional[str] = None,
        published_after: Optional[str] = None,
        published_before: Optional[str] = None,
        acquired_after: Optional[str] = None,
        acquired_before: Optional[str] = None,
        mode: Optional[str] = None,
        objective: Optional[str] = None,
        max_results: Optional[int] = None,
        exclude_domains: Optional[List[str]] = None,
        query_time: Optional[str] = None,
    ) -> List[Document]:
        """
        Search the web with Keenable, a search engine built for AI agents.

        Args:
            query: The search query to run.
            site: Restrict results to a single domain, e.g. ``"github.com"``.
            published_after: Only pages published on/after this time. Use this for
                recent results. Accepts YYYY-MM-DD, an ISO 8601 timestamp, or a
                relative offset back from now such as ``"7d"`` or ``"24h"``.
            published_before: Only pages published on/before this time. Same
                formats as ``published_after``.
            acquired_after: Only pages indexed on/after this date (YYYY-MM-DD).
            acquired_before: Only pages indexed on/before this date (YYYY-MM-DD).
            mode: Override the default search mode for this query (``"pro"``).
            objective: Optional. Use for multi-step or ambiguous searches; omit for
                simple lookups. In one to three plain sentences, say what the
                search is for, what the query leaves out (who, where, when,
                which sources count) and what earlier searches found. Don't
                restate the question or include personal or confidential
                details. At most 1,000 characters.
            max_results: Number of results to return, 1 to 50 (default 10).
                Fewer come back if fewer pages match.
            exclude_domains: Domains to leave out, e.g. ``["pinterest.com"]``.
                Each entry also excludes its subdomains.
            query_time: Rarely needed. Searches the index as it stood at this
                moment (same formats as ``published_after``): pages indexed
                later are left out. It is NOT a recency filter; for recent
                results use ``published_after``.

        Returns:
            A list of Documents, one per result. The text is the result snippet;
            ``metadata`` carries ``url``, ``title``, ``description``,
            ``published_at`` and ``acquired_at``.

        """
        payload: dict = {"query": query, "mode": mode or self._mode}
        for field, value in (
            ("site", site),
            ("published_after", published_after),
            ("published_before", published_before),
            ("acquired_after", acquired_after),
            ("acquired_before", acquired_before),
        ):
            if value:
                payload[field] = value
        # Ranking uses query and objective together; retrieval reads only the
        # query. Blank values are not sent.
        if objective and objective.strip():
            objective = objective.strip()
            if len(objective) > MAX_OBJECTIVE_CHARS:
                msg = (
                    f"objective is {len(objective)} characters; the limit is "
                    f"{MAX_OBJECTIVE_CHARS}. Shorten it to two or three sentences."
                )
                raise KeenableError(msg)
            payload["objective"] = objective

        max_results = _check_max_results(max_results)
        if max_results is None:
            max_results = self._max_results
        if max_results is not None:
            payload["max_results"] = max_results
        if isinstance(exclude_domains, str):
            exclude_domains = [exclude_domains]
        domains = [d.strip() for d in exclude_domains or [] if d and d.strip()]
        if domains:
            payload["exclude_domains"] = domains
        if query_time and query_time.strip():
            payload["query_time"] = query_time.strip()

        data = keenable_post(
            "/v1/search/public", "/v1/search", payload, self._api_key, self._timeout
        )
        results = data.get("results")
        if not isinstance(results, list):
            msg = (
                "Unexpected response from the Keenable search API: "
                f"{_redact(repr(data)[:200], self._api_key)}"
            )
            raise KeenableError(msg)

        documents = []
        for result in results:
            # `snippet` carries the page text; `description` is usually empty, so
            # reading it first would leave the Document holding just the title.
            text = (
                result.get("snippet")
                or result.get("description")
                or result.get("title")
                or ""
            )
            documents.append(Document(text=text, metadata=dict(result)))
        return documents

    def fetch(self, url: str) -> List[Document]:
        """
        Fetch a web page via Keenable and return its main content as markdown.

        Use this to read a page found via :meth:`search`. Rejects non-``http(s)``
        and private/internal URLs before sending.

        Args:
            url: The URL of the page to fetch.

        Returns:
            A single-element list with a Document whose text is the page content;
            ``metadata`` carries ``url``, ``title`` and any other metadata the
            page exposes (``description``, ``author``, ``published_at``).

        """
        if not url.lower().startswith(("http://", "https://")):
            msg = f"Refusing to fetch a non-http(s) URL: {url!r}"
            raise KeenableError(msg)
        reject_private_fetch_target(url)

        data = keenable_fetch(url, self._api_key, self._timeout)
        text = data.get("content") or ""
        return [Document(text=text, metadata=dict(data))]
