# LlamaIndex Tools Integration: Keenable

[Keenable](https://keenable.ai) is a web search and page-fetch API built for AI
agents. This package provides `KeenableToolSpec`, a LlamaIndex tool spec with
two tools, `search` and `fetch`, usable from any LlamaIndex agent.

**Keyless by default**: with no API key the keyless public endpoints are used.
Provide a key to use the authenticated endpoints; a key lifts the keyless
hourly cap.

## Install

```bash
pip install llama-index-tools-keenable
```

## Usage

```python
from llama_index.tools.keenable import KeenableToolSpec
from llama_index.agent.openai import OpenAIAgent

# No api_key -> keyless public endpoints. Pass api_key=... or set
# KEENABLE_API_KEY to use the authenticated endpoints.
keenable_tool = KeenableToolSpec()

agent = OpenAIAgent.from_tools(keenable_tool.to_tool_list())
agent.chat("Find recent TypeScript best practices and summarize the top result")
```

Call the tools directly:

```python
docs = keenable_tool.search("typescript best practices", site="github.com")
page = keenable_tool.fetch(docs[0].metadata["url"])
print(page[0].text)
```

`search` accepts optional per-query filters (`site`, `exclude_domains`,
`published_after/before`, `acquired_after/before`, `query_time`, `max_results`,
`mode`, `objective`) and returns one `Document` per result. `max_results` is 1 to 50
(default 10; set a default for every call with `KeenableToolSpec(max_results=...)`).
`exclude_domains` drops each listed domain and its subdomains. `published_after/before`
take `YYYY-MM-DD`, an ISO 8601 timestamp or a relative offset such as `7d`; use
`published_after` for recent results. `query_time` (same formats) searches the index
as it stood at that moment, leaving out pages indexed later; it is not a recency filter.
`objective` (optional, at most 1,000 characters) says what the search is for (what the
query leaves out, what earlier searches found); pass it for multi-step or ambiguous questions; blank values are not sent. Keenable ranks results by `query` and `objective` together; retrieval reads only `query`, so put the words that matter in `query`. `fetch`
returns the page's main content as markdown.

## Configuration

- **API key (optional).** Constructor `api_key=...` or the `KEENABLE_API_KEY`
  environment variable. Blank → keyless public endpoints.
- **Endpoint (optional).** `KEENABLE_API_URL` overrides the base URL (HTTPS
  enforced; plain `http` only for loopback). The endpoint is never a tool
  argument the model can set, so it cannot be used to redirect requests.

The `fetch` tool rejects non-`http(s)` schemes and private/internal hosts
client-side before sending.

## License

MIT © Keenable
