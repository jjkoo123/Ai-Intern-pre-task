"""The agent's STATE: the shared "notebook" every node reads and writes.

How LangGraph updates the state:
- A node returns a dict with ONLY the fields it wants to change.
- By default, a returned value REPLACES the old value.
- A field can have a "reducer" (added with Annotated[...]) that MERGES the
  new value into the old one instead of replacing it.
"""

# TypedDict: describes a dictionary with fixed keys and value types.
# Annotated: lets us attach extra info (here: a reducer) to a type.
from typing import Annotated, TypedDict

# AnyMessage = any chat message type (user message, AI message, ...).
from langchain_core.messages import AnyMessage

# add_messages = a ready-made reducer that APPENDS new messages to the list.
from langgraph.graph.message import add_messages


class Source(TypedDict):
    """One piece of evidence the agent found, so it can cite it later."""

    title: str     # e.g. the web page title or document title
    location: str  # a URL for web results, a file path for local documents
    snippet: str   # the short piece of text that was found
    tool: str      # which tool found it: "web_search", "document_search" or "factory_data"


class InputState(TypedDict):
    """What the user gives the graph each turn: just their new message(s).

    The other fields of ResearchState are filled in by the nodes, so callers
    don't have to pass them.
    """

    messages: Annotated[list[AnyMessage], add_messages]


class ResearchState(TypedDict):
    """Everything the agent remembers while it works."""

    # The whole conversation (user questions + agent answers).
    # `add_messages` is a REDUCER: new messages are APPENDED, not replaced.
    # Together with the checkpointer this gives multi-turn memory.
    messages: Annotated[list[AnyMessage], add_messages]

    # The research topic for the CURRENT turn (taken from the latest question).
    topic: str

    # Sub-questions the planner breaks the topic into, e.g.
    # ["What is X?", "How is X used today?", "What are the risks of X?"]
    plan: list[str]

    # Which sub-question the researcher works on next (0 = first one).
    # The conditional edge uses this to decide:
    # "more sub-questions left? -> research again, otherwise -> answer".
    current_step: int

    # Evidence collected for the current turn. No reducer, so a node must
    # return the FULL updated list. The planner resets it to [] each new turn.
    sources: list[Source]

    # A log of every tool call made this turn, e.g. "web_search('python 3.14')".
    # Lets us SHOW the tool calls (for the demo and for debugging).
    tool_calls: list[str]

    # Problems we handled instead of crashing (e.g. "web search timed out").
    # Kept so the final answer can be honest about missing information.
    errors: list[str]


# This block only runs when you start this file directly:  python -m agent.state
# It is a small demo of "reducer vs. no reducer"; the agent itself never runs it.
if __name__ == "__main__":
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.graph import END, START, StateGraph

    # A tiny state with one field WITH a reducer and one WITHOUT.
    class DemoState(TypedDict):
        messages: Annotated[list[AnyMessage], add_messages]  # WITH reducer
        topic: str                                           # WITHOUT reducer

    # A node that returns ONE new message and a NEW topic.
    def reply(state: DemoState) -> dict:
        return {
            "messages": [AIMessage("LangGraph is a library for building agents.")],
            "topic": "Solar energy",
        }

    # Build the smallest graph: START -> reply -> END
    builder = StateGraph(DemoState)
    builder.add_node("reply", reply)
    builder.add_edge(START, "reply")
    builder.add_edge("reply", END)
    demo_graph = builder.compile()

    # Start with one question and the topic "LangGraph".
    result = demo_graph.invoke(
        {"messages": [HumanMessage("What is LangGraph?")], "topic": "LangGraph"}
    )

    # messages: the old question is KEPT and the new answer is ADDED
    print("messages WITH reducer ->", [m.content for m in result["messages"]])
    # topic: the old value "LangGraph" is REPLACED by "Solar energy"
    print("topic WITHOUT reducer ->", result["topic"])
