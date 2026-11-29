"""Unit tests for the Keenable LlamaIndex tool spec (offline).

The HTTP transport is faked at the ``requests`` boundary, so these exercise
endpoint selection, attribution headers, the SSRF guard, HTTPS enforcement,
error mapping, and Document construction without a network.
"""

import pytest

from llama_index.core.schema import Document
from llama_index.core.tools.tool_spec.base import BaseToolSpec
from llama_index.tools.keenable import KeenableToolSpec
from llama_index.tools.keenable import _client
from llama_index.tools.keenable._client import (
    KeenableError,
    keenable_post,
    reject_private_fetch_target,
    resolve_api_key,
    resolve_base_url,
)


class _FakeResponse:
    def __init__(self, status_code=200, json_body=None, text="", raise_on_json=False):
        self.status_code = status_code
        self._json = json_body
        self.text = text
        self._raise_on_json = raise_on_json

    @property
    def ok(self):
        return 200 <= self.status_code < 300

    def json(self):
        if self._raise_on_json:
            raise ValueError("no json")
        return self._json


class _Recorder:
    """Records the last request issued through the faked requests module."""

    last = {}

    def post(self, url, json=None, headers=None, timeout=None):
        _Recorder.last = {"method": "POST", "url": url, "json": json, "headers": headers}
        return self._response

    def __init__(self, response):
        self._response = response


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("KEENABLE_API_KEY", raising=False)
    monkeypatch.delenv("KEENABLE_API_URL", raising=False)


def _patch(monkeypatch, response):
    rec = _Recorder(response)
    monkeypatch.setattr(_client.requests, "post", rec.post)


# --------------------------------------------------------------------------- #
# Tool spec wiring
# --------------------------------------------------------------------------- #


def test_is_base_tool_spec():
    assert BaseToolSpec.__name__ in [b.__name__ for b in KeenableToolSpec.__mro__]


def test_spec_functions():
    assert KeenableToolSpec.spec_functions == ["search", "fetch"]


def test_to_tool_list():
    tools = KeenableToolSpec().to_tool_list()
    names = {t.metadata.name for t in tools}
    assert {"search", "fetch"} <= names


# --------------------------------------------------------------------------- #
# resolve_base_url + SSRF + key
# --------------------------------------------------------------------------- #


def test_base_url_default_https():
    assert resolve_base_url() == "https://api.keenable.ai"


def test_base_url_http_public_rejected(monkeypatch):
    monkeypatch.setenv("KEENABLE_API_URL", "http://api.keenable.ai")
    with pytest.raises(KeenableError):
        resolve_base_url()


def test_base_url_http_loopback_ok(monkeypatch):
    monkeypatch.setenv("KEENABLE_API_URL", "http://localhost:8000")
    assert resolve_base_url() == "http://localhost:8000"


@pytest.mark.parametrize(
    "bad_base",
    [
        "https://169.254.169.254",  # AWS/GCP metadata, link-local
        "https://metadata.google.internal",  # GCP metadata host
        "https://[fe80::1]",  # IPv6 link-local
        "https://10.0.0.1",  # RFC1918 private
        "https://192.168.1.1",  # RFC1918 private
        "https://172.16.0.1",  # RFC1918 private
        "https://127.0.0.1",  # loopback over https
        "https://2130706433",  # decimal-encoded loopback
        "https://0x7f000001",  # hex-encoded loopback
    ],
)
def test_base_url_rejects_private_and_metadata(monkeypatch, bad_base):
    monkeypatch.setenv("KEENABLE_API_URL", bad_base)
    with pytest.raises(KeenableError):
        resolve_base_url()


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost/x",
        "http://127.0.0.1/x",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/x",
        "http://metadata.google.internal/x",
        "https:///nohost",
    ],
)
def test_reject_private_fetch_target(url):
    with pytest.raises(KeenableError):
        reject_private_fetch_target(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://2130706433/secret",  # decimal form of 127.0.0.1
        "http://0x7f000001/secret",  # hex form of 127.0.0.1
        "http://0177.0.0.1/secret",  # octal-dotted form of 127.0.0.1
        "http://127.0.0.1./secret",  # trailing dot on IP literal
        "http://localhost./secret",  # trailing dot on hostname
        "http://LOCALHOST/secret",  # case
    ],
)
def test_reject_ssrf_bypass_encodings(url):
    with pytest.raises(KeenableError):
        reject_private_fetch_target(url)


def test_public_fetch_target_allowed():
    reject_private_fetch_target("https://example.com/article")
    reject_private_fetch_target("https://8.8.8.8/x")  # public numeric IP is fine


def test_ipv6_public_address_allowed():
    # A globally routable IPv6 address must pass the guard.
    reject_private_fetch_target("https://[2606:4700:4700::1111]/x")


def test_resolve_api_key(monkeypatch):
    monkeypatch.setenv("KEENABLE_API_KEY", "env-key")
    assert resolve_api_key("  ") == "env-key"
    assert resolve_api_key("explicit") == "explicit"
    monkeypatch.delenv("KEENABLE_API_KEY")
    assert resolve_api_key("") is None


# --------------------------------------------------------------------------- #
# Transport: endpoint selection, attribution, errors
# --------------------------------------------------------------------------- #


def test_keyless_uses_public_path_and_attribution(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    keenable_post("/v1/search/public", "/v1/search", {"query": "x"}, None, 30.0)
    sent = _Recorder.last
    assert sent["url"].endswith("/v1/search/public")
    assert sent["headers"]["X-Keenable-Title"] == "LlamaIndex"
    assert "X-API-Key" not in sent["headers"]
    assert sent["headers"]["User-Agent"].startswith("keenable-llamaindex/")


def test_keyed_uses_authenticated_path(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    keenable_post("/v1/search/public", "/v1/search", {"query": "x"}, "secret", 30.0)
    sent = _Recorder.last
    assert sent["url"].endswith("/v1/search")
    assert sent["headers"]["X-API-Key"] == "secret"


@pytest.mark.parametrize(
    ("status", "needle"),
    [(401, "authentication"), (402, "credits"), (429, "rate limit"), (500, "500")],
)
def test_error_status_mapping(monkeypatch, status, needle):
    _patch(monkeypatch, _FakeResponse(status_code=status, json_body={"message": "boom"}))
    with pytest.raises(KeenableError) as exc:
        keenable_post("/v1/search/public", "/v1/search", {"query": "x"}, None, 30.0)
    assert needle in str(exc.value).lower()


@pytest.mark.parametrize("status", [401, 402, 429, 500])
def test_error_body_redacts_echoed_key(monkeypatch, status):
    # A server that echoes the X-API-Key in its error body must not leak it into
    # the KeenableError text — redacted for every status, not just 401.
    key = "sk-leak-123"
    _patch(monkeypatch, _FakeResponse(status_code=status, json_body={"message": f"got key={key}"}))
    with pytest.raises(KeenableError) as exc:
        keenable_post("/v1/search/public", "/v1/search", {"query": "x"}, key, 30.0)
    assert key not in str(exc.value)
    assert "***" in str(exc.value)


def test_transport_error_does_not_use_exception_repr(monkeypatch):
    # Transport errors surface type + message, not the raw repr (which could
    # carry connection metadata from a wrapped exception).
    class _Boom(_client.requests.RequestException):
        def __repr__(self):
            return "Boom(secret-in-repr)"

    def _raise(*_a, **_k):
        raise _Boom("connection failed")

    monkeypatch.setattr(_client.requests, "post", _raise)
    with pytest.raises(KeenableError) as exc:
        keenable_post("/v1/search/public", "/v1/search", {"query": "x"}, None, 30.0)
    assert "secret-in-repr" not in str(exc.value)
    assert "_Boom: connection failed" in str(exc.value)


def test_transport_error_redacts_api_key(monkeypatch):
    # Belt-and-suspenders: if an exception string ever carried the key, redact it.
    key = "sk-transport-secret-XYZ"

    def _raise(*_a, **_k):
        raise _client.requests.ConnectionError(f"failed with header key={key}")

    monkeypatch.setattr(_client.requests, "post", _raise)
    with pytest.raises(KeenableError) as exc:
        keenable_post("/v1/search/public", "/v1/search", {"query": "x"}, key, 30.0)
    assert key not in str(exc.value)
    assert "***" in str(exc.value)


def test_non_json_raises(monkeypatch):
    _patch(monkeypatch, _FakeResponse(text="<html>", raise_on_json=True))
    with pytest.raises(KeenableError):
        keenable_post("/v1/search/public", "/v1/search", {"query": "x"}, None, 30.0)


# --------------------------------------------------------------------------- #
# search / fetch -> Document
# --------------------------------------------------------------------------- #


def test_search_returns_documents(monkeypatch):
    body = {
        "results": [
            {"title": "T1", "url": "https://e1.com", "description": "d1"},
            {"title": "T2", "url": "https://e2.com", "description": "d2"},
        ]
    }
    _patch(monkeypatch, _FakeResponse(json_body=body))
    docs = KeenableToolSpec().search("typescript", site="github.com", mode="pro")
    assert len(docs) == 2
    assert all(isinstance(d, Document) for d in docs)
    assert docs[0].text == "d1"
    assert docs[0].metadata["url"] == "https://e1.com"
    sent = _Recorder.last["json"]
    assert sent["query"] == "typescript"
    assert sent["site"] == "github.com"
    assert sent["mode"] == "pro"


def test_search_objective_sent_trimmed(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    KeenableToolSpec().search("q", objective="  Find the 2026 figure.  ")
    assert _Recorder.last["json"]["objective"] == "Find the 2026 figure."


@pytest.mark.parametrize("value", [None, "", "   "])
def test_search_blank_objective_not_sent(monkeypatch, value):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    KeenableToolSpec().search("q", objective=value)
    assert "objective" not in _Recorder.last["json"]


def test_search_overlong_objective_rejected_before_request(monkeypatch):
    _Recorder.last = {}
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    with pytest.raises(KeenableError, match="1000"):
        KeenableToolSpec().search("q", objective="x" * 1001)
    assert _Recorder.last == {}


def test_search_objective_at_limit_sent(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    KeenableToolSpec().search("q", objective=" " + "x" * 1000 + " ")
    assert len(_Recorder.last["json"]["objective"]) == 1000


def test_search_new_filters_sent_when_set(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    KeenableToolSpec().search(
        "q",
        max_results=3,
        exclude_domains=[" github.com ", "", "pinterest.com"],
        query_time=" 2026-06-01 ",
    )
    sent = _Recorder.last["json"]
    assert sent["max_results"] == 3
    assert sent["exclude_domains"] == ["github.com", "pinterest.com"]
    assert sent["query_time"] == "2026-06-01"


def test_search_new_filters_omitted_when_unset(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    KeenableToolSpec().search("q")
    sent = _Recorder.last["json"]
    for field in ("max_results", "exclude_domains", "query_time"):
        assert field not in sent


@pytest.mark.parametrize(
    ("exclude_domains", "query_time"),
    [([], ""), (["", "  "], "   "), (None, None)],
)
def test_search_blank_new_filters_not_sent(monkeypatch, exclude_domains, query_time):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    KeenableToolSpec().search(
        "q", exclude_domains=exclude_domains, query_time=query_time
    )
    sent = _Recorder.last["json"]
    assert "exclude_domains" not in sent
    assert "query_time" not in sent


def test_search_exclude_domains_single_string_wrapped(monkeypatch):
    # A bare string must not be split into characters.
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    KeenableToolSpec().search("q", exclude_domains="github.com")
    assert _Recorder.last["json"]["exclude_domains"] == ["github.com"]


@pytest.mark.parametrize("value", [1, 50])
def test_search_max_results_bounds_accepted(monkeypatch, value):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    KeenableToolSpec().search("q", max_results=value)
    assert _Recorder.last["json"]["max_results"] == value


@pytest.mark.parametrize("value", [0, 51, -1, True, 2.5, "5"])
def test_search_bad_max_results_rejected_before_request(monkeypatch, value):
    _Recorder.last = {}
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    with pytest.raises(KeenableError, match="1 to 50"):
        KeenableToolSpec().search("q", max_results=value)
    assert _Recorder.last == {}


def test_constructor_max_results_default_and_override(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    tool = KeenableToolSpec(max_results=5)
    tool.search("q")
    assert _Recorder.last["json"]["max_results"] == 5
    tool.search("q", max_results=20)
    assert _Recorder.last["json"]["max_results"] == 20


@pytest.mark.parametrize("value", [0, 51])
def test_constructor_bad_max_results_rejected(value):
    with pytest.raises(KeenableError, match="1 to 50"):
        KeenableToolSpec(max_results=value)


def test_tool_schema_exposes_new_filters():
    search_tool = next(
        t for t in KeenableToolSpec().to_tool_list() if t.metadata.name == "search"
    )
    props = search_tool.metadata.get_parameters_dict()["properties"]
    assert {"max_results", "exclude_domains", "query_time"} <= set(props)
    assert "not a recency filter" in search_tool.metadata.description.lower()


def test_search_text_prefers_snippet_over_empty_description(monkeypatch):
    """The API returns both fields, and `description` is usually the empty one.

    Reading `description` first left every Document's text as its bare title, which
    is what shipped in 0.1.2 and earlier — near useless for retrieval.
    """
    body = {
        "results": [
            {
                "title": "T1",
                "url": "https://e1.com",
                "description": "",
                "snippet": "the page text",
            }
        ]
    }
    _patch(monkeypatch, _FakeResponse(json_body=body))
    docs = KeenableToolSpec().search("q")
    assert docs[0].text == "the page text"
    # The raw result still reaches metadata untouched, both fields included.
    assert docs[0].metadata["snippet"] == "the page text"
    assert docs[0].metadata["description"] == ""


def test_search_text_falls_back_to_description_then_title(monkeypatch):
    body = {"results": [{"title": "T", "url": "https://e.com", "description": "d"}]}
    _patch(monkeypatch, _FakeResponse(json_body=body))
    assert KeenableToolSpec().search("q")[0].text == "d"

    _patch(monkeypatch, _FakeResponse(json_body={"results": [{"title": "OnlyTitle", "url": "https://e.com"}]}))
    docs = KeenableToolSpec().search("q")
    assert docs[0].text == "OnlyTitle"


def test_search_bad_payload_raises(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body={"unexpected": True}))
    with pytest.raises(KeenableError):
        KeenableToolSpec().search("q")


def test_search_bad_payload_redacts_key(monkeypatch):
    # A 200 body that lacks a valid `results` but echoes the key must not leak it.
    key = "sk-echo-in-200-body"
    _patch(monkeypatch, _FakeResponse(json_body={"results": None, "debug": f"key={key}"}))
    with pytest.raises(KeenableError) as exc:
        KeenableToolSpec(api_key=key).search("q")
    assert key not in str(exc.value)
    assert "***" in str(exc.value)


def _page_body(**page):
    return {"request_id": "r", "results": [{"url": "https://e.com", **page}]}


def test_fetch_returns_document(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body=_page_body(title="T", content="body")))
    docs = KeenableToolSpec().fetch("https://e.com")
    assert len(docs) == 1
    assert docs[0].text == "body"
    assert docs[0].metadata["title"] == "T"


def test_fetch_keyless_posts_to_public_path(monkeypatch):
    _patch(monkeypatch, _FakeResponse(json_body=_page_body(content="x")))
    KeenableToolSpec().fetch("https://e.com")
    assert _Recorder.last["method"] == "POST"
    assert _Recorder.last["url"].endswith("/v1/fetch/public")
    assert _Recorder.last["json"] == {"urls": ["https://e.com"]}
    assert "X-API-Key" not in _Recorder.last["headers"]
    assert _Recorder.last["headers"]["X-Keenable-Title"] == "LlamaIndex"


def test_fetch_keyed_path(monkeypatch):
    monkeypatch.setenv("KEENABLE_API_KEY", "secret")
    _patch(monkeypatch, _FakeResponse(json_body=_page_body(content="x")))
    KeenableToolSpec().fetch("https://e.com")
    assert _Recorder.last["method"] == "POST"
    assert _Recorder.last["url"].endswith("/v1/fetch")
    assert not _Recorder.last["url"].endswith("/public")
    assert _Recorder.last["json"] == {"urls": ["https://e.com"]}
    assert _Recorder.last["headers"]["X-API-Key"] == "secret"


def test_fetch_keyless_page_error_raises(monkeypatch):
    body = {"results": [{"url": "https://e.com", "error": {"status": 404, "message": "page not found"}}]}
    _patch(monkeypatch, _FakeResponse(json_body=body))
    with pytest.raises(KeenableError, match="404.*page not found"):
        KeenableToolSpec().fetch("https://e.com")


def test_fetch_page_error_raises(monkeypatch):
    monkeypatch.setenv("KEENABLE_API_KEY", "secret")
    body = {"results": [{"url": "https://e.com", "error": {"status": 404, "message": "page not found"}}]}
    _patch(monkeypatch, _FakeResponse(json_body=body))
    with pytest.raises(KeenableError, match="404.*page not found"):
        KeenableToolSpec().fetch("https://e.com")


def test_fetch_without_results_raises(monkeypatch):
    monkeypatch.setenv("KEENABLE_API_KEY", "secret")
    _patch(monkeypatch, _FakeResponse(json_body={"results": []}))
    with pytest.raises(KeenableError):
        KeenableToolSpec().fetch("https://e.com")


@pytest.mark.parametrize("bad_url", ["ftp://e.com/x", "http://127.0.0.1/x", "not-a-url"])
def test_fetch_rejects_bad_urls(bad_url):
    with pytest.raises(KeenableError):
        KeenableToolSpec().fetch(bad_url)
