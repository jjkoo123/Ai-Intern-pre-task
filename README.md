# Research Assistant Agent (LangGraph)

[![Open the live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ai-intern-pre-task-dbdjwbg2kgkjbespvdygmm.streamlit.app/)
&nbsp; **No install and no API key needed: click the button to chat with the agent in your browser.**

A research assistant (web page + command line) built with **LangGraph** and **Google Gemini**.
Give it a research topic and it plans sub-questions, chooses which tool to use (web search, a local document library, or a sample factory database), researches each sub-question, and writes an answer with **numbered citations**. Conversations are **saved to SQLite**, so it remembers earlier turns, even after a restart.

> Design decisions, trade-offs and lessons learned are in [WRITEUP.md](WRITEUP.md).

## Live demo (no install, no API key)

**Try it in your browser: [https://ai-intern-pre-task-dbdjwbg2kgkjbespvdygmm.streamlit.app/](https://ai-intern-pre-task-dbdjwbg2kgkjbespvdygmm.streamlit.app/)**

The web page (`app.py`) runs the same agent with a chat window, shows each research step live, and keeps memory for your session. The sidebar lists your conversations (each one is a separate LangGraph `thread_id`), so you can switch back to an earlier one and continue it. The API key is stored as a server secret, so visitors never see it or need their own. (If the page says it is waking up, wait about 30 seconds: free apps sleep when idle.)

## Features

| Requirement | How it is met |
|---|---|
| Takes a research topic as input | Chat loop in `main.py` |
| Uses at least 2 tools | `web_search` (Tavily, with free search engines as a backup), `document_search` (local docs in `data/docs/`) and `factory_data` (sample factory database) |
| Tool / function calling | Gemini picks tools via `bind_tools`; a registry (`run_tool`) runs them by name |
| Maintains conversation state across turns | `messages` field with the `add_messages` reducer |
| State persistence between interactions | `SqliteSaver` checkpointer + `thread_id` (survives restarts) |
| Provides sources | Answers cite `[1]`, `[2]`; the source list is added by code, so it is never invented |
| 3+ distinct nodes | `planner`, `researcher`, `responder` |
| Conditional edges | "Research needed?" after the planner, "More sub-questions?" loop after the researcher |
| Graceful error handling | Tool failure → fallback tool; model failure → fallback plan / clear message; no crashes |

## Architecture

```mermaid
flowchart TD
    user([User message]) --> planner
    planner -->|plan is empty:<br/>answer from memory| responder
    planner -->|has sub-questions| researcher
    researcher -->|more sub-questions left| researcher
    researcher -->|all done| responder
    researcher -.->|tool call| tools[(web_search<br/>document_search<br/>factory_data)]
    tools -.->|sources| researcher
    responder --> answer([Answer + sources])
    memory[(SQLite checkpointer<br/>memory.sqlite)] -.-|saves state after every node| planner
```

- **planner**: reads the conversation, decides whether research is needed, rewrites follow-ups ("risks of *it*?") into a standalone topic, and splits it into up to 3 sub-questions (Gemini structured output).
- **researcher**: handles one sub-question per visit. Gemini chooses the tool(s) and query; the code runs them, falls back to the other tool on failure or when it finds nothing, and collects sources.
- **responder**: writes the answer using only the collected sources, citing them as `[n]`, then appends the source list.

### Factory data: why not just ask Gemini?

A public chatbot can search the web, but it can't see a company's own data. `factory_data` shows the real value of a custom agent: it reads a **sample factory database** (`data/sample_factory.sql`, made-up data) with three tables that stand in for a company's own systems:

| Table | Stands in for | Example question |
|---|---|---|
| `stock` | WMS (warehouse) | "What is low on stock?" |
| `orders` | ERP (customer orders) | "Which orders are late, and why?" |
| `machines` | MES (production floor) | "Which machine had the most downtime?" |

Ask **"Give me today's factory report"** and the agent checks all three, puts the urgent problems first, links causes (e.g. a shortage causing a late order) and suggests next actions. The tool is **read-only by design**: Gemini only chooses one of five fixed lookups and never writes SQL, and the data is loaded into a temporary in-memory database on every call, so nothing can be changed.

## Project structure

```
.
├── main.py                 # chat loop, SQLite memory, live progress output
├── app.py                  # web chat page (Streamlit), same agent
├── agent/
│   ├── state.py            # ResearchState: what the agent remembers
│   ├── tools.py            # web_search, document_search, factory_data, tool registry
│   ├── nodes.py            # planner, researcher, responder
│   └── graph.py            # nodes + (conditional) edges
├── data/docs/              # local documents searched by document_search
├── data/sample_factory.sql # sample factory data (stock, orders, machines) for factory_data
├── requirements.txt
├── .env.example            # template for your API key
├── .devcontainer/          # GitHub Codespaces setup (run in the browser)
└── .vscode/launch.json     # press F5 in VS Code to start the chat
```

## Quick start in the browser (no install)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/jjkoo123/Ai-Intern-pre-task)

1. Click the button above (or **Code → Codespaces → Create codespace on main**).
2. When asked, paste your **Google Gemini API key** ([get one free](https://aistudio.google.com/apikey)). It is saved as an encrypted Codespaces secret, not in the code.
3. Wait for the setup to finish (it installs everything automatically), then run `python main.py` in the terminal, or press **F5**.

## Setup on your own computer

Requires **Python 3.11+** (tested on 3.13) and a free **Google Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
# 1. Clone and enter the project
git clone https://github.com/jjkoo123/Ai-Intern-pre-task.git
cd Ai-Intern-pre-task

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your API key
cp .env.example .env             # then open .env and fill in GOOGLE_API_KEY
```

The default model is `gemini-3.5-flash-lite`. To use a different model or provider, set `LLM_MODEL` in `.env` (e.g. `google_genai:gemini-3.5-flash`); other providers need their LangChain package installed.

## Usage

```bash
python main.py                   # continue the "default" conversation
python main.py --thread demo     # use a separate, named conversation
```

While chatting: type a question, `new` for a fresh conversation, or `quit` to exit (memory is kept).

**Web interface:** `streamlit run app.py` (or press **F5** in VS Code and pick *Web page (Streamlit)*), then open http://localhost:8501. It reads the key from `.env` (locally) or from the app's Secrets (on Streamlit Community Cloud: `GOOGLE_API_KEY = "..."`).

**In VS Code:** open the project folder and press **F5** (or **Run → Start Debugging**) and pick *Chat with Research Assistant*. The chat starts in VS Code's terminal.

You can also run a single question without the chat loop: `python -m agent.graph`

### Example session

```
You: What are the risks of using AI agents in warehouses?
  [planner] topic: Risks of using AI agents in warehouses
            1. What are the safety and operational risks of AI agents in warehouse automation?
            2. What security and reliability challenges do warehouses face when deploying AI?
  [researcher] sub-question 1/2:
      tool call: document_search('safety operational risks AI agents warehouse automation ...') -> 2 result(s)
  [researcher] sub-question 2/2:
      tool call: document_search('AI agents in warehouses security reliability challenges risks') -> 1 result(s)

Agent:
The risks of using AI agents in operations include:
* Presenting wrong answers confidently [2]
* Acting on outdated data [2]
* Having unclear responsibility [2]
To mitigate these risks, good practices include showing sources, keeping a human
approval step for important actions, and logging what the agent did [2].

Sources:
[2] AI Agents in Manufacturing Systems - data/docs/ai_agents_in_manufacturing.md
```

A follow-up such as *"Summarise what we discussed"* is answered from memory without new searches, including after quitting and restarting the program.

## Notes

- `.env` (your key) and `memory.sqlite` (saved conversations) are git-ignored.
- On the Gemini free tier, each question uses about 4–5 model calls; daily request limits apply per model.
