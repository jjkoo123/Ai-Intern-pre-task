"""The GRAPH: connecting the nodes with edges.

    START -> planner --(plan empty?)--------------------------> responder -> END
                     \\--(has sub-questions)--> researcher --(more left?)--+
                                                    ^                      |
                                                    +-------- yes ---------+
                                                    (none left -> responder)
"""

# Literal["a", "b"] means "the value is exactly 'a' or 'b'".
# LangGraph reads it to know which nodes a routing function can go to.
from typing import Literal

from langchain_core.messages import HumanMessage

# StateGraph = the graph builder. START / END = the graph's entry and exit points.
from langgraph.graph import END, START, StateGraph

# The three node functions and the state definitions from our other files.
from agent.nodes import planner, researcher, responder
from agent.state import InputState, ResearchState


# ---------------------------------------------------------------------------
# Routing functions: these ARE the agent's decisions (conditional edges).
# Each one looks at the state and returns the NAME of the next node.
# ---------------------------------------------------------------------------
def route_after_planner(state: ResearchState) -> Literal["researcher", "responder"]:
    """Did the planner decide research is needed?"""
    # A non-empty plan means "there are sub-questions to research".
    # An empty plan means "answer straight away" (e.g. "thanks!" or "summarise").
    return "researcher" if state["plan"] else "responder"


def route_after_researcher(state: ResearchState) -> Literal["researcher", "responder"]:
    """Are there sub-questions left? Loop back to research the next one."""
    # Example: plan has 3 sub-questions. After the 1st visit current_step = 1,
    # 1 < 3 -> research again. After the 3rd visit current_step = 3,
    # 3 < 3 is False -> go to the responder.
    if state["current_step"] < len(state["plan"]):
        return "researcher"
    return "responder"


def build_graph(checkpointer=None):
    """Build the agent. Pass a checkpointer to give it memory."""
    # ResearchState = everything the nodes share.
    # input_schema=InputState = callers only need to pass {"messages": [...]}.
    builder = StateGraph(ResearchState, input_schema=InputState)

    # Register each node: a name + the Python function that runs for it.
    builder.add_node("planner", planner)
    builder.add_node("researcher", researcher)
    builder.add_node("responder", responder)

    # Normal edge: always go from START to the planner.
    builder.add_edge(START, "planner")
    # Conditional edges: the routing function decides where to go next.
    builder.add_conditional_edges("planner", route_after_planner)
    builder.add_conditional_edges("researcher", route_after_researcher)
    # Normal edge: after the answer is written, the turn is finished.
    builder.add_edge("responder", END)

    # compile() turns the blueprint into a runnable graph.
    # With a checkpointer, the state is saved after every node (= memory).
    return builder.compile(checkpointer=checkpointer)


# Runs only with:  python -m agent.graph
# One question, no memory. Needs GOOGLE_API_KEY in .env.
if __name__ == "__main__":
    graph = build_graph()
    result = graph.invoke(
        {"messages": [HumanMessage("How can AI agents help factories using ERP and MES systems?")]}
    )
    print("Plan:", result["plan"])                                 # the sub-questions
    print("Problems handled:", result["errors"] or "none")         # any handled errors
    print("\n" + result["messages"][-1].text)                      # the final answer
