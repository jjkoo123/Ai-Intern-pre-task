# Write-up: Research Assistant Agent with LangGraph

## 1. Architecture

```mermaid
flowchart TD
    user([User message]) --> planner
    planner -->|plan is empty:<br/>answer from memory| responder
    planner -->|has sub-questions| researcher
    researcher -->|more sub-questions left| researcher
    researcher -->|all done| responder
    researcher -.->|tool call| tools[(web_search<br/>document_search)]
    tools -.->|sources| researcher
    responder --> answer([Answer + sources])
    memory[(SQLite checkpointer)] -.-|saves state after every node| planner
```

A LangGraph `StateGraph` with three nodes and two conditional edges:

- **planner**: Gemini structured output (a Pydantic `ResearchPlan`) decides whether research is needed, rewrites follow-ups into a standalone topic, and splits it into at most 3 sub-questions.
- **researcher**: runs once per sub-question. Gemini picks the tool and query via `bind_tools`; the code runs it through a tool registry and stores structured `Source` records.
- **responder**: answers from the collected sources only, citing them as `[n]`.

**State** (`ResearchState`) holds `messages`, `topic`, `plan`, `current_step`, `sources`, `tool_calls` and `errors`. A **SQLite checkpointer** saves it after every node, keyed by `thread_id`, so conversations survive restarts. The same graph runs in the terminal (`main.py`) and in a Streamlit web demo (`app.py`).

## 2. Design decisions and trade-offs

- **Two kinds of state update.** `messages` uses the `add_messages` reducer, so the conversation accumulates; `sources`, `errors` and `tool_calls` are reset each turn, so an answer only cites evidence found for *that* question.
- **A research loop, one sub-question per visit.** Keeps each tool call focused and progress visible, at the cost of more model calls (about 4–5 per question) and higher latency.
- **The model chooses tools; the code stays in control.** Execution goes through `run_tool()`, which validates the name, handles failures and logs every call.
- **Citations are added by code.** The model cites `[n]`; the code appends the real source list, so references cannot be invented.
- **Keyword search for local documents.** Fast, transparent and dependency-free, but it cannot match synonyms or meaning.
- **SQLite instead of in-memory checkpointer.** No server needed, and memory persists between sessions.
- **`gemini-3.5-flash-lite`.** About 8 s per call versus 40–65 s for `gemini-3.5-flash` under high demand, with sufficient quality. Changeable via `LLM_MODEL`.

## 3. Error handling

| Failure | Behaviour |
|---|---|
| Web search fails | Tries several search engines; if all fail, falls back to `document_search` |
| Unknown tool name from the model | `run_tool` raises `ToolError`; the fallback tool is used |
| Planner call fails | Researches the original question directly |
| Answer call fails (e.g. quota) | Short readable message plus any sources found |
| Missing API key | Clear instructions instead of a stack trace |

Every handled problem is recorded in `errors`, shown live, and passed to the responder so the answer can be honest about missing information.

## 4. What I would improve with more time

- **Semantic search** with embeddings and a vector store.
- **Fewer, parallel model calls** to cut latency and quota use.
- **A reviewer node** that checks the answer against the sources and loops back if unsupported.
- **Summarising long conversations** so the prompt stays small.
- **Automated tests** and an evaluation set of research questions.
- **Better sources:** full page content, ranked by reliability and date.

## 5. Challenges I faced and how I solved them

### Challenge 1: a slow model and wrong citations

**Problem:** my first two-turn test took over five minutes, and an answer about Python 3.14 cited my local *LangGraph* notes.

**Investigation:** timing each part separately showed document search ~0 s, web search ~6 s, but one Gemini call ~40 s, even for "Say OK" and even via a direct REST call. `gemini-3.5-flash` was under high demand; flash-lite answered in ~8 s. For the citation, the tool-call log showed that "no results" from web search was treated as a failure, triggering the document fallback, which accepted any paragraph sharing one keyword ("python").

**Fixes:** switched to flash-lite with a timeout and limited retries; treated "no results" as empty, not an error; required two shared keywords for longer queries. The same test then took about 40 s with correct sources.

### Challenge 2: it worked on my laptop, but web search found nothing online

**Problem:** on the deployed Streamlit demo, "What's new in Python 3.14?" got "I don't have information on this".

**Investigation:** the "How I researched this" panel showed `web_search(...) -> 0 result(s)`. Testing each engine in the `ddgs` library separately showed that free search engines are unreliable: many returned nothing (which one worked varied by query), and others returned only `/go/v1/...` redirect links, which my code correctly filters out.

**Fix:** `web_search` now tries several engines in turn, keeps only real, unique `http` links, and stops at three results or 20 seconds. Test queries returned real links in 1.6–4.7 s, and the live demo cited docs.python.org.

**Lessons:** measure each component before guessing, test failure paths and the deployed environment, and keep the agent's steps visible: the tool-call log turned a vague "bad answer" into a precise cause within seconds.
