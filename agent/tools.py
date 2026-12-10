"""The agent's TOOLS.

A tool is a normal Python function that the AI model is allowed to call.
The @tool decorator turns it into something the model understands:
- the function NAME becomes the tool name,
- the DOCSTRING becomes the description the model reads to decide when to use it,
- the TYPE HINTS (query: str) become the arguments the model must fill in.

Three tools:
1. web_search      - live results from the internet (Tavily first, then free
                     search engines as a backup; no API key needed)
2. document_search - searches our own local documents in data/docs/
3. factory_data    - looks up a (sample) factory's own stock, orders and
                     machines: company data a public chatbot cannot see

Error handling rule used in this file:
- Something BROKE (no internet, timeout, missing folder) -> raise ToolError.
  The researcher node catches it and falls back to another tool.
- Nothing was FOUND -> return an empty list. That is normal, not an error.
"""

import os                  # read the optional TAVILY_API_KEY setting
import re                  # regular expressions, used to split text into words
import sqlite3             # a small database built into Python
import time                # to limit how long web search may take
from pathlib import Path   # easy, cross-platform file paths
from typing import Literal # "only these exact values are allowed"

import httpx                              # sends the web request to Tavily
from ddgs import DDGS                     # free search engines (backup)
from langchain_core.tools import tool     # the @tool decorator

from agent.state import Source            # our format for one piece of evidence

# Folder paths, worked out from THIS file's location so they work anywhere:
# this file is agent/tools.py -> .parent = agent/ -> .parent = project folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "data" / "docs"
FACTORY_DATA_FILE = PROJECT_ROOT / "data" / "sample_factory.sql"

MAX_RESULTS = 3  # keep results short so the AI model's prompt stays small
LONG_QUERY_WORDS = 4  # queries with 4+ keywords need 2 matching words (see below)

# Search engines to try, in order (all free, no API key, via the ddgs library).
# Single engines come first because each is quick; "auto" asks many engines
# at once and can be slow, so it is only the last resort. Yahoo is second
# because it returns real links; Bing and Brave often return only
# "/go/v1/..." redirect links, which we have to throw away.
SEARCH_BACKENDS = ("google", "yahoo", "bing", "brave", "auto")
ENGINE_TIMEOUT = 5  # seconds; give up on one slow engine and try the next
SEARCH_TIME_LIMIT = 20  # seconds; stop trying more engines after this

# Tavily: a search service made for AI agents. Unlike the free engines above,
# it answers requests from cloud servers (where the free engines often return
# nothing). It works without an account ("keyless" mode, rate-limited);
# with an optional free TAVILY_API_KEY you get your own 1,000 searches/month.
TAVILY_URL = "https://api.tavily.com/search"
TAVILY_TIMEOUT = 10  # seconds


class ToolError(Exception):
    """A tool failed. The agent catches this instead of crashing."""


def _tavily_search(query: str) -> list[Source]:
    """Ask Tavily for web results. Raises an exception if the request fails."""
    key = os.getenv("TAVILY_API_KEY", "").strip()
    # With a key: use our own account. Without one: Tavily's keyless mode.
    headers = ({"Authorization": f"Bearer {key}"} if key
               else {"X-Tavily-Access-Mode": "keyless"})
    response = httpx.post(
        TAVILY_URL, headers=headers, timeout=TAVILY_TIMEOUT,
        # "basic" depth costs 1 credit per search (the cheapest).
        json={"query": query, "max_results": MAX_RESULTS * 2,
              "search_depth": "basic"})
    response.raise_for_status()  # 401 bad key, 429/432 limit reached, ...
    return [Source(title=r.get("title") or "Untitled",
                   location=r.get("url", ""),
                   # Tavily's text can contain Markdown and line breaks.
                   snippet=" ".join(r.get("content", "").replace("#", " ").split()),
                   tool="web_search")
            for r in response.json().get("results", [])
            if r.get("url", "").startswith("http")]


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

    # BUG FIX: on the live (cloud) site every free engine returned 0 results,
    # so web questions always got "no information". Tavily is tried first
    # because it works from cloud servers; the free engines stay as a backup.
    try:
        sources = [s for s in _tavily_search(query)
                   if _is_relevant(query, s["title"] + " " + s["snippet"])]
    except Exception as exc:  # no internet, limit reached, Tavily down, ...
        failures.append(f"tavily: {exc}")
    if sources:
        return sources[:MAX_RESULTS]

    start = time.monotonic()

    # BUG FIX: free search engines are flaky. For the same query one engine
    # may find nothing, block cloud servers, or return only broken
    # "/go/v1/..." links. So we try several engines in turn and stop as soon
    # as we have enough real links (or run out of time). If every engine
    # finds nothing at the same moment (it happens), we go through the list
    # a second time while there is time left.
    for backend in SEARCH_BACKENDS * 2:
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
                    and link not in {s["location"] for s in sources}
                    and _is_relevant(query, r.get("title", "") + " " + r.get("body", ""))):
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


# Short words that still matter (normally words under 3 letters are skipped).
SHORT_KEYWORDS = {"ai"}


def _keywords(text: str) -> set[str]:
    """Lower-case words of 3+ letters (plus "ai"), without stopwords."""
    # Example: "How do AI agents help ERP?" -> {"ai", "agents", "help", "erp"}
    # BUG FIX: "AI" used to be skipped as too short, so "How do AI agents
    # help ERP and MES?" matched no paragraph in our own notes.
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words
            if (len(w) >= 3 or w in SHORT_KEYWORDS) and w not in STOPWORDS}


def _is_relevant(query: str, result_text: str) -> bool:
    """Does a web result (title + snippet) really match the search query?"""
    # BUG FIX: on the cloud server, search engines sometimes returned pages
    # that share only ONE word with the query, e.g. the Wikipedia "Flying"
    # page for "commercial flying car models available". We accepted them,
    # stopped searching, and the answer said "no information". Now a query
    # with 3+ keywords needs 2 shared words, so junk is skipped and the next
    # engine is tried.
    def simple(words: set[str]) -> set[str]:
        # "cars" -> "car", "features" -> "feature", so plurals still match.
        return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words}

    query_words = simple(_keywords(query))
    if not query_words:
        return True  # e.g. a non-English query: nothing to compare, keep it
    needed = 2 if len(query_words) >= 3 else 1
    return len(query_words & simple(_keywords(result_text))) >= needed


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
# Tool 3: factory data (the company's OWN systems: ERP, WMS, MES)
# ---------------------------------------------------------------------------
# The model can only choose one of these lookups. It never writes SQL itself:
# every query below is fixed and read-only, so the AI can't change or delete
# data, and a badly written query can't break anything.
FactoryLookup = Literal["low_stock", "all_stock", "open_orders", "machines", "daily_report"]

# lookup -> (title, SQL query, how to turn one row into one line of text)
FACTORY_QUERIES = {
    "low_stock": (
        "Items at or below reorder level (WMS)",
        "SELECT name, sku, quantity, reorder_level, unit, location FROM stock "
        "WHERE quantity <= reorder_level ORDER BY 1.0 * quantity / reorder_level",
        lambda r: f"{r['name']} ({r['sku']}): {r['quantity']} {r['unit']} left, "
                  f"reorder level {r['reorder_level']}, shelf {r['location']}",
    ),
    "all_stock": (
        "All stock in the warehouse (WMS)",
        "SELECT name, sku, quantity, reorder_level, unit, location FROM stock ORDER BY sku",
        lambda r: f"{r['name']} ({r['sku']}): {r['quantity']} {r['unit']}, "
                  f"reorder level {r['reorder_level']}, shelf {r['location']}",
    ),
    "open_orders": (
        "Customer orders not shipped yet (ERP)",
        # days_left < 0 means the order is already late.
        "SELECT order_id, customer, product, quantity, due_date, status, "
        "CAST(julianday(due_date) - julianday(date('now', '+8 hours')) AS INTEGER) AS days_left "
        "FROM orders WHERE status != 'shipped' ORDER BY due_date",
        lambda r: f"{r['order_id']} for {r['customer']}: {r['quantity']} x {r['product']}, "
                  f"due {r['due_date']} "
                  + (f"(LATE by {-r['days_left']} day(s))" if r["days_left"] < 0
                     else f"(in {r['days_left']} day(s))")
                  + f", status: {r['status']}",
    ),
    "machines": (
        "Machine status and downtime today (MES)",
        "SELECT machine_id, name, status, downtime_minutes_today, last_issue "
        "FROM machines ORDER BY downtime_minutes_today DESC",
        lambda r: f"{r['machine_id']} {r['name']}: {r['status']}, "
                  f"{r['downtime_minutes_today']} min downtime today, "
                  f"last issue: {r['last_issue']}",
    ),
}
# The daily report = the three lookups a manager checks every morning.
DAILY_REPORT = ["low_stock", "open_orders", "machines"]


@tool
def factory_data(query: FactoryLookup) -> list[Source]:
    """Look up OUR factory's own data (stock, customer orders, machines).
    Use it for questions about our warehouse, our orders or our production,
    e.g. "what is low on stock?", "which orders are late?", "which machine
    had the most downtime?" or "give me today's factory report".
    query must be one of: low_stock, all_stock, open_orders, machines,
    daily_report (= low stock + open orders + machines together)."""
    if not FACTORY_DATA_FILE.exists():
        raise ToolError(f"factory_data failed: {FACTORY_DATA_FILE.name} not found")

    lookups = DAILY_REPORT if query == "daily_report" else [query]
    # A fresh in-memory database for every call, built from the sample file.
    # Nothing is ever saved, so the data can't be changed by mistake.
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row  # rows act like dicts: row["name"]
    try:
        connection.executescript(FACTORY_DATA_FILE.read_text(encoding="utf-8"))
        # '+8 hours' = Malaysia time (servers usually run on UTC time).
        today = connection.execute("SELECT date('now', '+8 hours')").fetchone()[0]
        sources: list[Source] = []
        for lookup in lookups:
            title, sql, describe = FACTORY_QUERIES[lookup]
            rows = connection.execute(sql).fetchall()
            # "Nothing found" is still a useful answer here (e.g. no late
            # orders), so we always return a source that says so.
            lines = [describe(row) for row in rows] or ["None."]
            sources.append(Source(
                title=f"Factory database (sample data): {title}, as of {today}",
                location=f"data/{FACTORY_DATA_FILE.name} ({lookup})",
                snippet="\n".join(lines),
                tool="factory_data",
            ))
        return sources
    finally:
        connection.close()  # always close, even if something failed


# ---------------------------------------------------------------------------
# Tool registry: our simple "function calling mechanism".
# The AI model replies with a tool NAME + arguments; we look the name up here
# and run the matching function.
# ---------------------------------------------------------------------------
TOOLS = {
    "web_search": web_search,
    "document_search": document_search,
    "factory_data": factory_data,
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
        ("factory_data", "daily_report"),
        ("calculator", "1 + 1"),  # does not exist on purpose -> shows error handling
    ]:
        print(f"\n=== {tool_name}: {question}")
        try:
            for source in run_tool(tool_name, question):
                print(f"- {source['title']} ({source['location']})")
                print(f"  {source['snippet'][:120]}...")
        except ToolError as error:
            print("Handled error:", error)
