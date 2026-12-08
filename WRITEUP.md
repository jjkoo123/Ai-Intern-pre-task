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

The agent is a LangGraph `StateGraph` with three nodes and two conditional edges.

- **planner** uses Gemini structured output (a Pydantic `ResearchPlan`) to decide whether the message needs research, to rewrite follow-up questions into a standalone topic using the conversation history, and to split the topic into at most 3 sub-questions.
- **researcher** runs once per sub-question. Gemini is given both tools with `bind_tools` and chooses which to call and with what query. The code runs the calls through a small tool registry and stores the results as structured `Source` records.
- **responder** writes the final answer from the collected sources only, citing them as `[n]`.

**State** (`ResearchState`) holds `messages`, `topic`, `plan`, `current_step`, `sources`, `tool_calls` and `errors`. A **SQLite checkpointer** saves it after every node, keyed by a `thread_id`, so a conversation can continue after the program restarts.

## 2. Design decisions and trade-offs

**Two kinds of state update.** `messages` uses the `add_messages` reducer so the conversation accumulates across turns. `sources`, `errors` and `tool_calls` have no reducer and are reset by the planner each turn. This keeps the conversation in memory while making sure an answer only cites evidence found for *that* question, not leftovers from earlier turns.

**One sub-question per researcher visit (a loop), not one big search.** Looping with a conditional edge keeps each tool call focused and makes the agent's progress visible step by step. The trade-off is more model calls (about 4–5 per question) and higher latency than a single call.

**The model chooses tools, the code stays in control.** Gemini decides *which* tool to call, but execution goes through `run_tool()`, which validates the tool name, handles failures and records every call. If the model picks no tool, the researcher defaults to web search.

**Citations are added by code, not by the model.** The model cites `[n]` inline, and the code appends the real source list (title, URL or file path, snippet). This prevents invented references. Only sources the answer actually cites are listed.

**Simple keyword search for local documents.** `document_search` scores paragraphs by shared keywords. It is fast, transparent and has no extra dependencies, but it cannot match synonyms or meaning.

**SQLite checkpointer instead of in-memory.** `MemorySaver` would lose everything when the program exits. `SqliteSaver` needs no server and demonstrates real persistence between sessions.

**Model choice: `gemini-3.5-flash-lite`.** I measured `gemini-3.5-flash` at 40–65 s per call during high demand, versus about 8 s for flash-lite. For planning, tool selection and summarising sources, the lite model's quality was sufficient, and the model can be changed with one setting (`LLM_MODEL`).

## 3. Error handling

| Failure | Behaviour |
|---|---|
| Web search fails (network, rate limit) | Tries several search engines in turn; if all fail, `ToolError` is raised and the researcher falls back to `document_search` |
| Unknown tool name from the model | `run_tool` raises `ToolError` and the researcher uses the fallback tool |
| Planner call fails | Researches the original question directly |
| Answer call fails (e.g. quota exceeded) | Returns a short, readable message plus any sources found |
| Missing API key at start-up | Clear instructions instead of a stack trace |

Every handled problem is recorded in `errors`, shown live in the terminal and passed to the responder so the answer can be honest about missing information.

## 4. What I would improve with more time

- **Semantic search:** replace keyword matching with embeddings and a vector store, so documents match by meaning.
- **Fewer model calls:** let the planner propose tools for all sub-questions at once, or run sub-questions in parallel, to cut latency and quota use.
- **Answer quality check:** add a "reviewer" node that checks whether the answer is supported by the sources and loops back to research if not.
- **Long conversations:** summarise old messages so the prompt doesn't keep growing.
- **Automated tests:** unit tests for tools and routing functions, and an evaluation set of research questions.
- **Better sources:** fetch full page content instead of search snippets, and rank sources by reliability and date.

## 5. Challenges I faced and how I solved them

### Challenge 1: a slow model and wrong citations

**Problem:** my first end-to-end test with a follow-up question took more than five minutes, and the answer about Python 3.14 cited my local *LangGraph* notes, which had nothing to do with the question.

**Investigation:** I timed each part separately. A local document search took ~0 s and a web search ~6 s, but one Gemini call took ~40 s, even for "Say OK" with minimal thinking. A direct REST call (bypassing LangChain) was just as slow, and the network connection itself was fast, so the delay was on the model side. Testing other models showed `gemini-3.5-flash` was under high demand, while `gemini-3.5-flash-lite` answered in ~8 s.

For the wrong citation, the tool-call log showed the chain of events: the web search library *raised an exception* when it found no results, my code treated that as a failure, and fell back to document search. That search accepted any paragraph sharing just one keyword, so the word "python" matched the LangGraph notes.

**Fixes:**
1. Switched the default model to flash-lite and added a 60 s timeout with limited retries.
2. Treated "no results" as an empty result, not an error.
3. Required two shared keywords for longer queries, so a single common word no longer counts as a match.
4. Filtered out broken relative links from web results, and stopped the model from duplicating the source list.

The same two-turn test then finished in about 40 s with relevant, correctly cited sources.

**Lesson:** measure each component separately before guessing, and test the failure paths, not only the happy path.

### Challenge 2: it worked on my laptop, but web search found nothing online

**Problem:** after deploying the web demo to Streamlit Community Cloud, I tested it the way an interviewer would. The question "What's new in Python 3.14?" got the answer "I don't have information on this", although the topic is easy to find online.

**Investigation:** the "How I researched this" panel showed the cause immediately: `web_search(...) -> 0 result(s)`, twice. Calling each search engine of the `ddgs` library separately showed that free search engines are unreliable in two ways. Many returned "No results found" (which engine worked changed from query to query), and others returned only redirect links like `/go/v1/...`, which my earlier fix correctly filters out. So the tool ended up with nothing.

**Fix:** `web_search` now tries several engines in turn (auto, yahoo, bing, google, brave), keeps only real `http` links, removes duplicate URLs, and stops as soon as it has three results or after 20 seconds. It raises `ToolError` only if every engine really fails, so the document fallback still works. My four test queries then returned three real links each in 1.6–4.7 s, and the live demo answered the Python question with citations from docs.python.org.

**Lesson:** test in the deployed environment, not only locally; don't depend on a single free external service; and make the agent's steps visible, because the tool-call log turned a vague "bad answer" into a precise "0 results" within seconds.
