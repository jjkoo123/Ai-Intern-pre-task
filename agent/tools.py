"""The agent's TOOLS.

A tool is a normal Python function that the AI model is allowed to call.
The @tool decorator turns it into something the model understands:
- the function NAME becomes the tool name,
- the DOCSTRING becomes the description the model reads to decide when to use it,
- the TYPE HINTS (query: str) become the arguments the model must fill in.

Two tools:
1. web_search      - live results from the internet (DuckDuckGo, no API key)
2. document_search - searches our own local documents in data/docs/

Error handling rule used in this file:
- Something BROKE (no internet, timeout, missing folder) -> raise ToolError.
  The researcher node catches it and falls back to another tool.
- Nothing was FOUND -> return an empty list. That is normal, not an error.
"""

import re                  # regular expressions, used to split text into words
import time                # to limit how long web search may take
from pathlib import Path   # easy, cross-platform file paths

from ddgs import DDGS                     # free DuckDuckGo web search
from langchain_core.tools import tool     # the @tool decorator

from agent.state import Source            # our format for one piece of evidence

# Folder paths, worked out from THIS file's location so they work anywhere:
# this file is agent/tools.py -> .parent = agent/ -> .parent = project folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "data" / "docs"

MAX_RESULTS = 3  # keep results short so the AI model's prompt stays small
LONG_QUERY_WORDS = 4  # queries with 4+ keywords need 2 matching words (see below)

# Search engines to try, in order (all free, no API key, via the ddgs library).
# Single engines come first because each is quick; "auto" asks many engines
# at once and can be slow, so it is only the last resort.
SEARCH_BACKENDS = ("google", "bing", "brave", "yahoo", "auto")
ENGINE_TIMEOUT = 5  # seconds; give up on one slow engine and try the next
SEARCH_TIME_LIMIT = 20  # seconds; stop trying more engines after this


class ToolError(Exception):
    """A tool failed. The agent catches this instead of crashing."""


# ---------------------------------------------------------------------------
# Tool 1: web search
# ---------------------------------------------------------------------------
@tool
def web_search(query: str) -> list[Source]:
    """Search the internet for up-to-date information. Use for specific
    products, companies, prices, comparisons, recent events, or anything not
    covered by the 3 local notes."""
    sources: list[Source] = []
    failures: list[str] = []
    start = time.monotonic()

    # BUG FIX: free search engines are flaky. For the same query one engine
    # may find nothing, block cloud servers, or return only broken
    # "/go/v1/..." links. So we try several engines in turn and stop as soon
    # as we have enough real links (or run out of time).
    for backend in SEARCH_BACKENDS:
        if time.monotonic() - start > SEARCH_TIME_LIMIT:
            break  # don't keep the user waiting too long
        try:
            # Each result is a dict like {"title", "href", "body"}.
            # Ask for extra results because some links get filtered out below.
            results = DDGS(timeout=ENGINE_TIMEOUT).text(
                query, max_results=MAX_RESULTS * 2, backend=backend)
        except Exception as exc:  # nothing found, network down, rate limit, ...
            if "No results found" not in str(exc):
                failures.append(f"{backend}: {exc}")  # a real failure
            continue  # try the next engine

        for r in results:
            link = r.get("href", "")  # .get avoids a crash if a key is missing
            # Only keep real web addresses (so every citation can be opened),
            # skip ads, and skip links we already have from an earlier engine.
            is_ad = "/aclick" in link  # search-engine ad links, not real pages
            if (link.startswith("http") and not is_ad
                    and link not in {s["location"] for s in sources}):
                sources.append(Source(
                    title=r.get("title", "Untitled"),
                    location=link,
                    snippet=r.get("body", ""),
                    tool="web_search",
                ))
        if len(sources) >= MAX_RESULTS:
            break  # enough results, no need to ask more engines

    if not sources and failures:
        # Every engine really failed (not just "nothing found"): turn it into
        # OUR error type so the researcher node can fall back to the documents.
        raise ToolError(f"web_search failed for '{query}': {failures[0]}")
    return sources[:MAX_RESULTS]  # may be [] -> "nothing found" is normal


# ---------------------------------------------------------------------------
# Tool 2: document search (simple keyword matching, no extra libraries)
# ---------------------------------------------------------------------------
# Very common words that would match everything, so we ignore them.
STOPWORDS = {
    "the", "and", "for", "are", "with", "what", "how", "why", "does", "this",
    "that", "from", "into", "can", "about", "which", "when", "who", "use",
}


def _keywords(text: str) -> set[str]:
    """Lower-case words of 3+ letters, without stopwords."""
    # Example: "How do AI agents help ERP?" -> {"agents", "help", "erp"}
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) >= 3 and w not in STOPWORDS}


@tool
def document_search(query: str) -> list[Source]:
    """Search the small local library: 3 short notes on LangGraph basics,
    the general idea of AI agents in factory systems, and evaluating sources.
    It has nothing on specific products, companies, prices or news."""
    # Find every Markdown file in data/docs/ (sorted so results are stable).
    files = sorted(DOCS_DIR.glob("*.md"))
    if not files:
        raise ToolError(f"document_search failed: no documents found in {DOCS_DIR}")

    query_words = _keywords(query)
    # BUG FIX: with "1 shared word is enough", one common word like "python"
    # made unrelated paragraphs count as matches. Long queries now need 2
    # shared words; short queries (e.g. "MES ERP agents") still need only 1.
    min_score = 2 if len(query_words) >= LONG_QUERY_WORDS else 1
    scored: list[tuple[int, Source]] = []  # (score, source) pairs

    for file in files:
        text = file.read_text(encoding="utf-8").strip()
        if not text:
            continue  # BUG FIX: an empty file used to crash with IndexError
        title = text.splitlines()[0].lstrip("# ").strip()  # first line = title
        # Show a short path like "data/docs/x.md" (or just the name if the
        # docs folder is outside the project, which used to crash).
        location = str(file.relative_to(PROJECT_ROOT)) if file.is_relative_to(PROJECT_ROOT) else file.name

        # Each paragraph (separated by a blank line) is one searchable chunk.
        for paragraph in text.split("\n\n")[1:]:  # [1:] skips the title line
            # Score = how many keywords the paragraph shares with the query.
            # "&" on two sets = the words that appear in BOTH.
            score = len(query_words & _keywords(paragraph))
            if score >= min_score:
                scored.append((score, Source(
                    title=title,
                    location=location,
                    snippet=paragraph.strip(),
                    tool="document_search",
                )))

    # Best matches first (highest score), then keep only the top few.
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [source for _, source in scored[:MAX_RESULTS]]


# ---------------------------------------------------------------------------
# Tool registry: our simple "function calling mechanism".
# The AI model replies with a tool NAME + arguments; we look the name up here
# and run the matching function.
# ---------------------------------------------------------------------------
TOOLS = {
    "web_search": web_search,
    "document_search": document_search,
}


def run_tool(name: str, query: str) -> list[Source]:
    """Run a tool by name. Any problem is raised as ToolError, so the agent
    can always fall back to another tool instead of crashing."""
    # The model might ask for a tool that doesn't exist.
    if name not in TOOLS:
        raise ToolError(f"Unknown tool '{name}'. Available: {list(TOOLS)}")
    try:
        # .invoke() is how LangChain runs a @tool; arguments go in a dict.
        return TOOLS[name].invoke({"query": query})
    except ToolError:
        raise  # already our error type: pass it on unchanged
    except Exception as exc:  # BUG FIX: unexpected errors used to crash the agent
        raise ToolError(f"{name} failed unexpectedly: {type(exc).__name__}: {exc}") from exc


# Runs only with:  python -m agent.tools
# Calls each tool the same way the agent will, through run_tool().
if __name__ == "__main__":
    for tool_name, question in [
        ("document_search", "How do AI agents help with ERP and WMS?"),
        ("web_search", "LangGraph checkpointer"),
        ("calculator", "1 + 1"),  # does not exist on purpose -> shows error handling
    ]:
        print(f"\n=== {tool_name}: {question}")
        try:
            for source in run_tool(tool_name, question):
                print(f"- {source['title']} ({source['location']})")
                print(f"  {source['snippet'][:120]}...")
        except ToolError as error:
            print("Handled error:", error)
