# Write-up: Research Assistant Agent with LangGraph

## 1. Architecture

```mermaid
flowchart LR
    user([Question]) --> planner
    memory[(SQLite<br/>checkpointer)] -.-|saves state| planner
    planner -->|no research needed| responder
    planner -->|sub-questions| researcher
    researcher -->|next one| researcher
    researcher -->|all done| responder
    researcher <-.->|tool calls| tools[(web_search<br/>document_search<br/>factory_data)]
    responder --> answer([Answer +<br/>sources])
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
- **A read-only factory database.** A public chatbot can't see a company's own data, so `factory_data` reads sample stock, orders and machine tables (standing in for WMS, ERP and MES). Gemini only picks one of five fixed lookups and never writes SQL, so it can't change data.
- **Citations are added by code.** The model cites `[n]`; the code appends the real source list, so references cannot be invented.
- **Simple choices where they suffice.** Keyword search for local documents (fast and transparent, but no synonyms) and a SQLite checkpointer (no server, survives restarts).
- **`gemini-3.5-flash-lite`.** About 8 s per call versus 40–65 s for `gemini-3.5-flash` under high demand, with sufficient quality. Changeable via `LLM_MODEL`.

## 3. Error handling

| Failure | Behaviour |
|---|---|
| A search fails or finds nothing | Web search tries Tavily, then free engines as a backup; then the other search tool is tried |
| Unknown tool name from the model | `run_tool` raises `ToolError`; the fallback tool is used |
| Planner call fails | Researches the original question directly |
| Answer call fails (e.g. quota) | Short readable message plus any sources found |
| Missing API key | Clear instructions instead of a stack trace |

Handled problems are logged in `errors`, shown live, and passed to the responder so the answer admits missing information.

## 4. What I would improve with more time

- **Semantic search** with embeddings, and full page content instead of snippets.
- **Fewer, parallel model calls** to cut latency and quota use.
- **A reviewer node** that checks the answer against the sources and loops back if unsupported.
- **Automated tests**, an evaluation set, and summarising long conversations.

## 5. Challenges I faced and how I solved them

1. **Letting users use the chatbot without an API key.** Asking every visitor for their own Gemini key would stop most people from trying it. **Solution:** deployed on Streamlit Cloud with my key stored as a secret (never in the code), limited to 15 questions per visit.
2. **The chatbot was very slow.** My first two-turn test took over five minutes; one Gemini call took ~40 s. **Solution:** timed each part, switched to the faster flash-lite model (~8 s per call), added a timeout and capped the plan at 3 sub-questions.
3. **Some research errors caused false information.** When web search found nothing, a fallback cited unrelated notes, and a report claimed a stopped machine caused late orders. **Solution:** empty results are no longer errors, longer document searches need two shared keywords, citations are checked by code, and a cause must be shown by the data.
4. **Hard or heavy questions caused errors.** "Compare SAP, Odoo and Dynamics 365" got "I cannot compare" because one search found nothing; online, the free search engines returned nothing. **Solution:** the other search tool is tried when one finds nothing; web search now uses Tavily, which works from cloud servers, with free engines as backup.
5. **Asking many questions used up the Gemini daily limit fast.** Each question uses 3–5 Gemini calls. **Solution:** 15 questions per visit, blank questions ignored, and usage checked in Google AI Studio.
6. **No professional knowledge of building an AI chatbot.** **Solution:** learned by building in small steps, used an AI assistant to explain concepts, and tested every change myself (88 offline checks, 12 trap questions with real Gemini).

**Lesson:** measure before guessing, and keep the agent's steps visible: the "How I researched this" panel turned vague bad answers into precise causes.
