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


class ToolError(Exception):
    """A tool failed. The agent catches this instead of crashing."""


# ---------------------------------------------------------------------------
# Tool 1: web search
# ---------------------------------------------------------------------------
@tool
def web_search(query: str) -> list[Source]:
    """Search the internet for up-to-date information. Use for recent events,
    general knowledge, or anything not covered by the local documents."""
    try:
        # Ask DuckDuckGo. Each result is a dict like {"title", "href", "body"}.
        results = DDGS().text(query, max_results=MAX_RESULTS)
    except Exception as exc:  # network down, rate limit, timeout, ...
        if "No results found" in str(exc):
            return []  # BUG FIX: "nothing found" is normal, not a failure
        # A real failure: turn it into OUR error type so the agent can handle it.
        raise ToolError(f"web_search failed for '{query}': {exc}") from exc

    # Convert each raw result into our own Source format (see state.py).
    # .get(key, default) avoids a crash if a key is missing.
    return [
        Source(
            title=r.get("title", "Untitled"),
            location=r.get("href", ""),
            snippet=r.get("body", ""),
            tool="web_search",
        )
        for r in results
        # BUG FIX: some results come back as broken relative links ("/go/v1/...").
        # Only keep real web addresses so every citation can be opened.
        if r.get("href", "").startswith("http")
    ]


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
    """Search the local document library (notes on LangGraph, AI agents in
    manufacturing ERP/WMS/MES systems, and how to evaluate sources)."""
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
