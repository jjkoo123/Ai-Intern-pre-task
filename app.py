"""Web chat page for the research agent, built with Streamlit.

Run on your computer:   streamlit run app.py
Online: deployed on Streamlit Community Cloud. The Gemini key is stored in the
app's Secrets settings on the server, so visitors can use the agent without
their own key and never see it.

The agent itself (agent/) is exactly the same as in the terminal version
(main.py); this file only adds a web interface around it.
"""

import hashlib
import os
import sqlite3
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock
from zoneinfo import ZoneInfo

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

# Each visitor can ask this many questions per visit (all conversations
# together). Protects the free Gemini quota if many people use the page.
MAX_QUESTIONS = 15
# All visitors together can ask this many questions per day. Each question
# uses about 5 Gemini calls, so this keeps the free daily quota from running
# out (check your real limit in Google AI Studio and adjust if needed).
DAILY_QUESTIONS = 100
# Gemini's daily quota resets at midnight US Pacific time.
QUOTA_TIMEZONE = ZoneInfo("America/Los_Angeles")
LOCAL_TIMEZONE = ZoneInfo("Asia/Kuala_Lumpur")
MEMORY_FILE = Path(__file__).resolve().parent / "web_memory.sqlite"
REPO_URL = "https://github.com/jjkoo123/Ai-Intern-pre-task"
EXAMPLES = [
    "How can AI agents help factories using ERP and MES systems, and what are the risks?",
    "What's new in Python 3.14?",
    "What is a checkpointer in LangGraph?",
]


def agent_code_version() -> str:
    """A fingerprint of the agent code. It changes whenever agent/*.py changes."""
    files = sorted((Path(__file__).resolve().parent / "agent").glob("*.py"))
    return hashlib.md5(b"".join(f.read_bytes() for f in files)).hexdigest()


# BUG FIX: the cached graph kept the OLD node functions after a new push.
# Passing the code fingerprint as an argument makes Streamlit build a fresh
# graph whenever the agent code changes.
@st.cache_resource  # build ONE graph + database connection, shared by all visitors
def load_graph(code_version: str):
    # check_same_thread=False: Streamlit serves visitors from different threads.
    # SqliteSaver uses its own lock, so sharing the connection is safe.
    connection = sqlite3.connect(MEMORY_FILE, check_same_thread=False)
    return build_graph(SqliteSaver(connection))


@st.cache_resource  # ONE counter shared by all visitors (refreshing can't reset it)
def daily_usage() -> dict:
    # The lock stops two visitors from updating the count at the same moment.
    # Note: it starts from 0 again if the server restarts.
    return {"day": None, "count": 0, "lock": Lock()}


def questions_used_today(add_one: bool = False) -> int:
    """How many questions all visitors asked today (optionally count one more)."""
    usage = daily_usage()
    today = datetime.now(QUOTA_TIMEZONE).date()
    with usage["lock"]:
        if usage["day"] != today:  # a new day -> start counting from 0
            usage["day"], usage["count"] = today, 0
        if add_one:
            usage["count"] += 1
        return usage["count"]


def reset_time() -> str:
    """When the daily count resets, in Malaysia time, e.g. '4 PM'."""
    tomorrow = datetime.now(QUOTA_TIMEZONE).date() + timedelta(days=1)
    midnight = datetime.combine(tomorrow, datetime.min.time(), QUOTA_TIMEZONE)
    return midnight.astimezone(LOCAL_TIMEZONE).strftime("%-I %p")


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
        "2. **Researcher** picks a tool for each one: "
        "*web search* or *local documents*\n"
        "3. **Responder** writes an answer with numbered sources\n\n"
        "It remembers the conversation, so you can ask follow-ups like "
        "*\"what are the risks of **it**?\"*"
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
    left_today = max(DAILY_QUESTIONS - questions_used_today(), 0)
    st.progress(left_today / DAILY_QUESTIONS,
                text=f"Questions left today (all visitors): {left_today}/{DAILY_QUESTIONS}")
    st.caption(f"Resets daily at {reset_time()} Malaysia time.")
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

daily_limit_reached = questions_used_today() >= DAILY_QUESTIONS
visit_limit_reached = st.session_state.questions >= MAX_QUESTIONS
limit_reached = daily_limit_reached or visit_limit_reached
if daily_limit_reached:
    placeholder = f"Today's demo limit is used up. Please try again after {reset_time()} (Malaysia time)."
elif visit_limit_reached:
    placeholder = f"Question limit reached ({MAX_QUESTIONS} per visit). Thanks for trying it!"
else:
    placeholder = "Ask a research question..."
typed = st.chat_input(placeholder, disabled=limit_reached)
question = typed or question

# --- Run the agent for a new question ---------------------------------------
if question and not limit_reached:
    st.session_state.questions += 1
    questions_used_today(add_one=True)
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
