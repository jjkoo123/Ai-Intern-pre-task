"""Chat with the research agent in the terminal.

Memory: every step is saved to memory.sqlite by a CHECKPOINTER.
A "thread" is one conversation. Using the same thread id again (even after
closing the program) continues that conversation with full memory.

Usage:
    python main.py                  # continue the "default" conversation
    python main.py --thread demo    # use (or create) a conversation named "demo"

Commands while chatting:
    new   -> start a fresh conversation (new thread)
    quit  -> exit (memory is kept for next time)
"""

import argparse            # reads command-line options like --thread
import uuid                # makes random ids for new conversations
from pathlib import Path   # file paths

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig  # the type of the "config" dict
from langgraph.checkpoint.sqlite import SqliteSaver  # saves state into a SQLite file

from agent.graph import build_graph
from agent.nodes import get_llm, short_error

# BUG FIX: always keep memory next to this file. A plain "memory.sqlite" was
# created in whatever folder you ran from, so memory seemed to "disappear".
MEMORY_FILE = str(Path(__file__).resolve().parent / "memory.sqlite")
# The same agent as a web page, online, no API key needed (see app.py).
LIVE_DEMO_URL = "https://ai-intern-pre-task-dbdjwbg2kgkjbespvdygmm.streamlit.app/"


def ask(graph, question: str, config: RunnableConfig) -> None:
    """Run one turn and print each node's progress as it happens."""
    plan: list[str] = []   # the planner's sub-questions (to show "1/3", "2/3", ...)
    seen_errors = 0        # how many errors we've already printed
    seen_calls = 0         # how many tool calls we've already printed

    # stream(..., stream_mode="updates") gives us each node's update in order,
    # as soon as that node finishes, e.g. {"planner": {"plan": [...], ...}}.
    for update in graph.stream(
        {"messages": [HumanMessage(question)]}, config, stream_mode="updates"
    ):
        for node, changes in update.items():
            if node == "planner":
                plan = changes["plan"]
                if plan:
                    print(f"  [planner] topic: {changes['topic']}")
                    for i, sub_question in enumerate(plan, start=1):
                        print(f"            {i}. {sub_question}")
                else:
                    print("  [planner] no research needed, answering from memory")

            elif node == "researcher":
                step = changes["current_step"]
                print(f"  [researcher] sub-question {step}/{len(plan)}:")
                # The lists keep growing, so only print the NEW entries.
                for call in changes["tool_calls"][seen_calls:]:
                    print(f"      tool call: {call}")
                seen_calls = len(changes["tool_calls"])
                for error in changes["errors"][seen_errors:]:
                    print(f"  [handled error] {error}")
                seen_errors = len(changes["errors"])

            elif node == "responder":
                # The answer is the last message the responder added.
                print("\nAgent:\n" + changes["messages"][-1].text + "\n")


def main() -> None:
    # Read the --thread option (default: "default").
    parser = argparse.ArgumentParser(description="Research Assistant Agent (LangGraph)")
    parser.add_argument("--thread", default="default", help="conversation id to use")
    thread_id = parser.parse_args().thread

    # ERROR HANDLING: give a clear message if the model can't be set up
    # (most often: .env missing or GOOGLE_API_KEY empty).
    try:
        get_llm()
    except Exception as exc:
        print(f"Could not start the AI model: {exc}")
        print("Check that .env exists and GOOGLE_API_KEY is filled in (see .env.example).")
        print(f"No key? Try the live web demo instead: {LIVE_DEMO_URL}")
        return

    # The checkpointer saves the state after every node into the SQLite file.
    # "with" makes sure the database is closed properly when we exit.
    with SqliteSaver.from_conn_string(MEMORY_FILE) as checkpointer:
        graph = build_graph(checkpointer)

        print("Research Assistant. Type a research topic or question.")
        print("Commands: 'new' = fresh conversation, 'quit' = exit.")
        print(f"Web version: {LIVE_DEMO_URL}\n")

        while True:  # keep chatting until the user quits
            # thread_id tells the checkpointer WHICH conversation to load/save.
            # Typed as RunnableConfig so the type checker knows its exact shape.
            config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
            # Load the saved state of this conversation to show how much is remembered.
            history = graph.get_state(config).values.get("messages", [])
            if history:
                print(f"(conversation '{thread_id}': {len(history)} earlier messages remembered)")

            try:
                question = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):  # Ctrl+D or Ctrl+C at the prompt
                print("\nBye! Your conversation is saved.")
                break

            if not question:          # empty line -> ask again
                continue
            if question.lower() in {"quit", "exit"}:
                print("Bye! Your conversation is saved.")
                break
            if question.lower() == "new":
                # A new random thread id = a new, empty conversation.
                thread_id = f"chat-{uuid.uuid4().hex[:6]}"
                print(f"Started a new conversation: '{thread_id}'\n")
                continue

            # BUG FIX: Ctrl+C or an unexpected error during one question used
            # to crash the whole chat. Now only that question is cancelled.
            try:
                ask(graph, question, config)
            except KeyboardInterrupt:
                print("\n(cancelled this question)\n")
            except Exception as exc:
                print(f"\n(something went wrong with this question: {short_error(exc)})\n")


# Only run main() when this file is started directly (python main.py),
# not when another file imports it.
if __name__ == "__main__":
    main()
