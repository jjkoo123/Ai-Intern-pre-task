"""Web chat page for the research agent, built with Streamlit.

Run on your computer:   streamlit run app.py
Online (live demo): https://ai-intern-pre-task-dbdjwbg2kgkjbespvdygmm.streamlit.app/
Deployed on Streamlit Community Cloud. The Gemini key is stored in the
app's Secrets settings on the server, so visitors can use the agent without
their own key and never see it.

The agent itself (agent/) is exactly the same as in the terminal version
(main.py); this file only adds a web interface around it.
"""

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
    if "GOOGLE_API_KEY" in st.secrets:
        os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
except Exception:
    pass  # no secrets file -> fall back to .env

# Import the agent AFTER the key is set up.
from langchain_core.messages import HumanMessage  # noqa: E402
from langchain_core.runnables import RunnableConfig  # noqa: E402
from langgraph.checkpoint.sqlite import SqliteSaver  # noqa: E402

from agent.graph import build_graph  # noqa: E402
from agent.nodes import get_llm, short_error  # noqa: E402

# Each visitor can ask this many questions per conversation. Protects the
# free Gemini quota if many people use the public page.
MAX_QUESTIONS = 15
MEMORY_FILE = Path(__file__).resolve().parent / "web_memory.sqlite"
REPO_URL = "https://github.com/jjkoo123/Ai-Intern-pre-task"
EXAMPLES = [
    "How can AI agents help factories using ERP and MES systems, and what are the risks?",
    "What's new in Python 3.14?",
    "What is a checkpointer in LangGraph?",
]


@st.cache_resource  # build ONE graph + database connection, shared by all visitors
def load_graph():
    # check_same_thread=False: Streamlit serves visitors from different threads.
    # SqliteSaver uses its own lock, so sharing the connection is safe.
    connection = sqlite3.connect(MEMORY_FILE, check_same_thread=False)
    return build_graph(SqliteSaver(connection))


def md(text: str) -> str:
    """Escape '$' so Streamlit doesn't treat prices like $5 as math formulas."""
    return text.replace("$", "\\$")


def show_answer(text: str) -> None:
    """Show an answer, with its source list formatted as a neat list."""
    body, _, sources = text.partition("\n\nSources:\n")
    st.markdown(md(body))
    if sources:
        lines = ["**Sources**"]
        for line in sources.splitlines():
            if line.startswith("["):            # "[1] Title - link"
                lines.append(f"- {md(line)}")
            elif line.strip():                  # the quoted snippet under it
                lines.append(f"  <small>{md(line.strip())}</small>")
        st.markdown("\n".join(lines), unsafe_allow_html=True)


def show_trace(lines: list[str]) -> None:
    """Show how the agent researched an answer (planner, tool calls, errors)."""
    with st.expander("🔍 How I researched this"):
        st.markdown("\n".join(f"- {md(line)}" for line in lines))


# --- One conversation per browser session ----------------------------------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"web-{uuid.uuid4().hex[:8]}"
    st.session_state.questions = 0   # questions asked in this conversation
    st.session_state.traces = {}     # message index -> research steps


def new_conversation() -> None:
    st.session_state.thread_id = f"web-{uuid.uuid4().hex[:8]}"
    st.session_state.questions = 0
    st.session_state.traces = {}


# --- Sidebar: what this is and how it works --------------------------------
with st.sidebar:
    st.header("🔎 Research Assistant")
    st.markdown(
        "A **LangGraph** agent:\n"
        "1. **Planner** splits your question into sub-questions\n"
        "2. **Researcher** picks a tool for each one: "
        "*web search* or *local documents*\n"
        "3. **Responder** writes an answer with numbered sources\n\n"
        "It remembers the conversation, so you can ask follow-ups like "
        "*\"what are the risks of **it**?\"*"
    )
    st.button("🆕 New conversation", on_click=new_conversation, width="stretch")
    st.caption(f"Questions in this conversation: {st.session_state.questions}/{MAX_QUESTIONS}")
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

graph = load_graph()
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
            if index in st.session_state.traces:
                show_trace(st.session_state.traces[index])

# --- Example questions for a quick start -----------------------------------
question = None
if not history:
    st.markdown("**Try an example:**")
    for example in EXAMPLES:
        if st.button(example, width="stretch"):
            question = example

limit_reached = st.session_state.questions >= MAX_QUESTIONS
typed = st.chat_input(
    "Question limit reached. Start a new conversation in the sidebar."
    if limit_reached else "Ask a research question...",
    disabled=limit_reached,
)
question = typed or question

# --- Run the agent for a new question ---------------------------------------
if question and not limit_reached:
    st.session_state.questions += 1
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
            st.session_state.traces[answer_index] = trace
            # Redraw the page from memory: hides the example buttons and shows
            # the research steps under the answer.
            st.rerun()
