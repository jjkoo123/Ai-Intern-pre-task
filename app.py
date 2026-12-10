"""Web chat page for the research agent, built with Streamlit.

Run on your computer:   streamlit run app.py
Online: deployed on Streamlit Community Cloud. The Gemini key is stored in the
app's Secrets settings on the server, so visitors can use the agent without
their own key and never see it.

The agent itself (agent/) is exactly the same as in the terminal version
(main.py); this file only adds a web interface around it.
"""

import hashlib
import html
import importlib
import os
import sqlite3
import uuid
from pathlib import Path

import streamlit as st

# Page title and icon in the browser tab. Must be the first Streamlit call.
st.set_page_config(page_title="Research Assistant Agent", page_icon="🔎")

# --- API key ----------------------------------------------------------------
# Online: the key comes from the app's Secrets settings (never from the repo).
# Locally: there is no secrets file, so agent/nodes.py loads it from .env.
try:
    # TAVILY_API_KEY is optional: web search also works without it.
    for name in ("GOOGLE_API_KEY", "TAVILY_API_KEY"):
        if name in st.secrets:
            os.environ[name] = st.secrets[name]
except Exception:
    pass  # no secrets file -> fall back to .env

# Import the agent AFTER the key is set up.
from langchain_core.messages import HumanMessage  # noqa: E402
from langchain_core.runnables import RunnableConfig  # noqa: E402
from langgraph.checkpoint.sqlite import SqliteSaver  # noqa: E402

import agent  # noqa: E402
import agent.graph  # noqa: E402
import agent.nodes  # noqa: E402
import agent.state  # noqa: E402
import agent.tools  # noqa: E402
from agent.nodes import get_llm, short_error  # noqa: E402

# Each visitor can ask this many questions per visit (all conversations
# together). Protects the free Gemini quota if many people use the page.
MAX_QUESTIONS = 15
MAX_QUESTION_LENGTH = 2000  # characters; a huge question would waste quota
MEMORY_FILE = Path(__file__).resolve().parent / "web_memory.sqlite"
REPO_URL = "https://github.com/jjkoo123/Ai-Intern-pre-task"
EXAMPLES = [
    "Give me today's factory report.",
    "How can AI agents help factories using ERP and MES systems, and what are the risks?",
    "What's new in Python 3.14?",
    "What is a checkpointer in LangGraph?",
]


def agent_code_version() -> str:
    """A fingerprint of the agent code on disk (same method as agent.code_fingerprint)."""
    files = sorted((Path(__file__).resolve().parent / "agent").glob("*.py"))
    return hashlib.md5(b"".join(f.read_bytes() for f in files)).hexdigest()


# BUG FIX: after a new push, the online server re-ran app.py but kept the OLD
# agent code in memory. Passing the code fingerprint as an argument makes
# Streamlit build a fresh graph whenever agent/*.py changes, and if the code
# in memory is older than the code on disk, the agent modules are reloaded
# first so the new graph really uses the NEW code.
@st.cache_resource  # build ONE graph + database connection, shared by all visitors
def load_graph(code_version: str):
    if getattr(agent, "LOADED_FINGERPRINT", None) != code_version:
        # Reload in dependency order: package -> state -> tools -> nodes -> graph.
        for module in (agent, agent.state, agent.tools, agent.nodes, agent.graph):
            importlib.reload(module)
    # check_same_thread=False: Streamlit serves visitors from different threads.
    # SqliteSaver uses its own lock, so sharing the connection is safe.
    connection = sqlite3.connect(MEMORY_FILE, check_same_thread=False)
    return agent.graph.build_graph(SqliteSaver(connection))


def md(text: str) -> str:
    """Escape '$' so Streamlit doesn't treat prices like $5 as math formulas."""
    return text.replace("$", "\\$")


def show_answer(text: str) -> None:
    """Show an answer, with its source list formatted as a neat list."""
    body, _, sources = text.partition("\n\nSources:\n")
    st.markdown(md(body))
    if sources:
        lines = ["**Sources**"]
        # SECURITY FIX: titles and snippets come from other websites. Escape
        # them, so any HTML inside (e.g. <img onerror=...>) is shown as plain
        # text instead of running on our page. Only our own <small> tag is HTML.
        for line in sources.splitlines():
            if line.startswith("["):            # "[1] Title - link"
                lines.append(f"- {md(html.escape(line))}")
            elif line.strip():                  # the quoted snippet under it
                lines.append(f"  <small>{md(html.escape(line.strip()))}</small>")
        st.markdown("\n".join(lines), unsafe_allow_html=True)


def show_trace(lines: list[str]) -> None:
    """Show how the agent researched an answer (planner, tool calls, errors)."""
    with st.expander("🔍 How I researched this"):
        st.markdown("\n".join(f"- {md(line)}" for line in lines))


# --- Conversations of this visitor ------------------------------------------
# Each conversation is its own LangGraph thread_id: the checkpointer keeps a
# separate memory per thread, so switching back to an old conversation
# continues it with everything it remembered.
# session_state lives as long as the browser tab, so refreshing the page
# starts fresh (and visitors never see each other's conversations).
if "conversations" not in st.session_state:
    st.session_state.conversations = {}  # thread_id -> {"title", "traces"}
    st.session_state.questions = 0       # questions asked in this visit


def new_conversation() -> None:
    """Start a new, empty conversation (a new thread_id) and switch to it."""
    thread_id = f"web-{uuid.uuid4().hex[:8]}"
    # title: the first question (set when it is asked)
    # traces: message index -> research steps shown under that answer
    st.session_state.conversations[thread_id] = {"title": None, "traces": {}}
    st.session_state.thread_id = thread_id


def switch_to(thread_id: str) -> None:
    st.session_state.thread_id = thread_id


if "thread_id" not in st.session_state:
    new_conversation()
current = st.session_state.conversations[st.session_state.thread_id]


# --- Sidebar: what this is and how it works --------------------------------
with st.sidebar:
    st.header("🔎 Research Assistant")
    st.markdown(
        "A **LangGraph** agent:\n"
        "1. **Planner** splits your question into sub-questions\n"
        "2. **Researcher** picks a tool for each one: *web search*, "
        "*local documents* or the *factory database*\n"
        "3. **Responder** writes an answer with numbered sources\n\n"
        "It remembers the conversation, so you can ask follow-ups like "
        "*\"what are the risks of **it**?\"*\n\n"
        "The factory database is **sample data** of a made-up factory "
        "(stock, orders, machines), standing in for a company's own "
        "ERP/WMS/MES systems."
    )
    st.button(
        "🆕 New conversation", on_click=new_conversation, width="stretch",
        disabled=current["title"] is None,  # already on an empty one
    )

    # List this visitor's conversations, newest first. Click one to go back.
    started = [(tid, c) for tid, c in st.session_state.conversations.items() if c["title"]]
    if started:
        st.markdown("**Your conversations**")
        for thread_id, conversation in reversed(started):
            title = conversation["title"]
            st.button(
                title if len(title) <= 40 else title[:40] + "...",
                key=f"conversation-{thread_id}",
                on_click=switch_to, args=(thread_id,),
                type="primary" if thread_id == st.session_state.thread_id else "secondary",
                width="stretch",
            )
    st.caption(f"Questions used in this visit: {st.session_state.questions}/{MAX_QUESTIONS}")
    st.markdown(f"[Source code on GitHub]({REPO_URL})")

st.title("Research Assistant Agent")

# --- Make sure the AI model can start (API key present) ---------------------
try:
    get_llm()
except Exception as exc:
    st.error(
        "The AI model isn't set up: no Gemini API key was found.\n\n"
        "- **Online (Streamlit Cloud):** add `GOOGLE_API_KEY` in the app's "
        "**Settings → Secrets**.\n"
        "- **On your computer:** copy `.env.example` to `.env` and fill in "
        "`GOOGLE_API_KEY`.\n\n"
        f"Details: {short_error(exc)}"
    )
    st.stop()

graph = load_graph(agent_code_version())
config: RunnableConfig = {"configurable": {"thread_id": st.session_state.thread_id}}

# --- Show the conversation so far (loaded from the checkpointer) -----------
history = graph.get_state(config).values.get("messages", [])
for index, message in enumerate(history):
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(md(message.text))
    else:
        with st.chat_message("assistant"):
            show_answer(message.text)
            if index in current["traces"]:
                show_trace(current["traces"][index])

# --- Example questions for a quick start -----------------------------------
question = None
if not history:
    st.markdown("**Try an example:**")
    for example in EXAMPLES:
        if st.button(example, width="stretch"):
            question = example

limit_reached = st.session_state.questions >= MAX_QUESTIONS
typed = st.chat_input(
    f"Question limit reached ({MAX_QUESTIONS} per visit). Thanks for trying it!"
    if limit_reached else "Ask a research question...",
    disabled=limit_reached,
    max_chars=MAX_QUESTION_LENGTH,
)
question = typed or question
# BUG FIX: a question of only spaces used to run the agent and use quota.
# Also cut anything over the length limit (the box limits typing, this
# also covers other ways of sending text).
question = (question or "").strip()[:MAX_QUESTION_LENGTH]

# --- Run the agent for a new question ---------------------------------------
if question and not limit_reached:
    st.session_state.questions += 1
    if current["title"] is None:
        current["title"] = question  # name the conversation after its first question
    with st.chat_message("user"):
        st.markdown(md(question))

    with st.chat_message("assistant"):
        trace: list[str] = []
        answer = None
        plan: list[str] = []
        seen_calls = seen_errors = 0
        with st.status("Researching...", expanded=True) as status:
            try:
                # Same streaming loop as main.py: one update per finished node.
                for update in graph.stream(
                    {"messages": [HumanMessage(question)]}, config, stream_mode="updates"
                ):
                    for node, changes in update.items():
                        if node == "planner":
                            plan = changes["plan"]
                            if plan:
                                line = f"**Planner** topic: {changes['topic']}"
                                trace.append(line)
                                st.markdown(md(line))
                                for i, sub_question in enumerate(plan, start=1):
                                    line = f"Sub-question {i}: {sub_question}"
                                    trace.append(line)
                                    st.markdown(md(f"- {line}"))
                            else:
                                line = "**Planner**: no research needed, answering from memory"
                                trace.append(line)
                                st.markdown(line)
                        elif node == "researcher":
                            for call in changes["tool_calls"][seen_calls:]:
                                line = f"**Tool call**: `{call}`"
                                trace.append(line)
                                st.markdown(md(f"- {line}"))
                            seen_calls = len(changes["tool_calls"])
                            for error in changes["errors"][seen_errors:]:
                                line = f"**Handled error**: {error}"
                                trace.append(line)
                                st.markdown(md(f"- {line}"))
                            seen_errors = len(changes["errors"])
                        elif node == "responder":
                            answer = changes["messages"][-1].text
                status.update(label="How I researched this", state="complete", expanded=False)
            except Exception as exc:
                status.update(label="Something went wrong", state="error")
                st.error(f"Sorry, something went wrong: {short_error(exc)}")

        if answer:
            show_answer(answer)
            # Remember the steps so they still show after the page refreshes.
            answer_index = len(graph.get_state(config).values["messages"]) - 1
            current["traces"][answer_index] = trace
            # Redraw the page from memory: hides the example buttons and shows
            # the research steps under the answer.
            st.rerun()
