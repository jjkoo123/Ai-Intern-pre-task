"""The NODES: the three "workers" of the agent.

    planner    -> reads the question, decides IF research is needed and
                  splits the topic into small sub-questions
    researcher -> handles ONE sub-question per visit: the AI model picks the
                  tool(s), we run them and save the sources
    responder  -> writes the final answer with numbered citations

Every node follows the same LangGraph rule:
    receive the current state -> return a dict with ONLY the fields it changes.
"""

import os                          # read settings from environment variables
import re                          # regular expressions, used for citations
from functools import lru_cache    # remembers a function's result (see get_llm)
from pathlib import Path           # file paths

from dotenv import load_dotenv                     # loads the .env file
from langchain.chat_models import init_chat_model  # creates a chat model from "provider:model"
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field              # defines the planner's reply format

from agent.state import ResearchState, Source
from agent.tools import ToolError, document_search, factory_data, run_tool, web_search

# Read LLM_MODEL and GOOGLE_API_KEY from the project's .env file (an explicit
# path, so it works no matter which folder the program is started from).
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# flash-lite: answered in ~8s in testing, while gemini-3.5-flash took 40-65s
# per call because of high demand. Change it in .env with LLM_MODEL.
DEFAULT_MODEL = "google_genai:gemini-3.5-flash-lite"
MAX_SUB_QUESTIONS = 3  # limits cost and keeps the research loop short


@lru_cache(maxsize=1)  # create the model once, then reuse it on every call
def get_llm():
    """Return the chat model. Change LLM_MODEL in .env to switch provider,
    e.g. "openai:gpt-5" or "anthropic:claude-sonnet-5-5" (needs that provider's package)."""
    return init_chat_model(
        os.getenv("LLM_MODEL") or DEFAULT_MODEL,  # use .env value, else the default
        timeout=60,      # give up on a single call after 60s instead of hanging
        max_retries=2,   # retry briefly on temporary errors (e.g. "high demand")
    )


def short_error(exc: Exception) -> str:
    """Turn a long API error into one readable line for the user."""
    text = str(exc)
    # 429 / RESOURCE_EXHAUSTED = we used too many requests (free-tier limit).
    if "RESOURCE_EXHAUSTED" in text or "429" in text:
        return ("Gemini quota/rate limit reached (free tier). "
                "Try again later, or set another model in LLM_MODEL in .env.")
    # 503 / UNAVAILABLE = Google's servers are too busy right now.
    if "UNAVAILABLE" in text or "503" in text or "high demand" in text:
        return "Gemini is overloaded right now (503). Try again in a minute."
    # BUG FIX: 504 / DEADLINE_EXCEEDED (Gemini took longer than our 60 s
    # limit) used to show the raw error JSON to the user.
    if "DEADLINE_EXCEEDED" in text or "504" in text or "timed out" in text.lower():
        return "Gemini took too long to answer (504). Try again in a minute."
    # Anything else: keep only the first line, without any raw JSON details,
    # max 150 characters.
    first_line = text.splitlines()[0].split(" {")[0] if text else ""
    return first_line[:150] or type(exc).__name__


def latest_question(messages: list[AnyMessage]) -> str:
    """The text of the most recent message the user sent."""
    # Walk the conversation backwards and return the first user message found.
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.text
    return ""


# ---------------------------------------------------------------------------
# Node 1: planner
# ---------------------------------------------------------------------------
class ResearchPlan(BaseModel):
    """The planner's decision. The model must reply in exactly this shape
    (this is called "structured output"). The descriptions below are sent
    to the model as instructions for each field."""

    needs_research: bool = Field(
        description="False only if the message can be answered from the "
        "conversation alone, e.g. greetings, thanks, or 'summarise that'."
    )
    topic: str = Field(
        description="The research topic as a standalone phrase. Replace words "
        "like 'it' or 'that' using the earlier conversation."
    )
    sub_questions: list[str] = Field(
        description=f"1 to {MAX_SUB_QUESTIONS} short, specific questions to "
        "research. Empty if needs_research is false."
    )


# The "system message": instructions the model sees before the conversation.
PLANNER_PROMPT = """You are the planner of a research assistant.
Read the conversation and plan how to research the user's LATEST message.
Use the earlier conversation to understand follow-up questions.
If the user asks about OUR factory's own data (our stock, orders, machines or
a factory/daily report), say "our factory" in every sub-question, so the
researcher knows to use the factory database, not the web."""


def planner(state: ResearchState) -> dict:
    question = latest_question(state["messages"])
    try:
        # with_structured_output: force the model to reply as a ResearchPlan.
        structured_llm = get_llm().with_structured_output(ResearchPlan)
        # Send the instructions + the WHOLE conversation, so follow-ups like
        # "what are the risks of it?" can be understood.
        plan = structured_llm.invoke([SystemMessage(PLANNER_PROMPT), *state["messages"]])
        if not isinstance(plan, ResearchPlan):
            raise ValueError("planner did not return a ResearchPlan")
    except Exception as exc:
        # ERROR HANDLING: if planning fails, research the question as-is.
        return {
            "topic": question,
            "plan": [question],
            "current_step": 0,
            "sources": [],
            "tool_calls": [],
            "errors": [f"Planner failed, researched the question directly: {short_error(exc)}"],
        }

    # Keep at most 3 sub-questions; no research needed -> empty plan.
    sub_questions = plan.sub_questions[:MAX_SUB_QUESTIONS] if plan.needs_research else []
    if plan.needs_research and not sub_questions:
        # BUG FIX: research was needed but no sub-questions were given, which
        # used to skip research silently. Research the topic itself instead.
        sub_questions = [plan.topic or question]

    # Start a fresh turn: reset step counter, sources, tool log and errors.
    return {
        "topic": plan.topic,
        "plan": sub_questions,  # an empty plan means "skip research"
        "current_step": 0,
        "sources": [],  # new turn -> start with a clean list of sources
        "tool_calls": [],
        "errors": [],
    }


# ---------------------------------------------------------------------------
# Node 2: researcher
# ---------------------------------------------------------------------------
RESEARCHER_PROMPT = """You are a researcher. Call the best tool(s) to answer
the sub-question.
- factory_data: anything about OUR factory's own stock, customer orders,
  machines, or a daily report.
- document_search: only 3 short notes (LangGraph basics, the general idea of
  AI agents in factory systems, and evaluating sources).
- web_search: specific products, companies, prices, comparisons, news or
  anything recent. Keep each search query short (3-6 words) and about ONE
  thing; to compare products, search each one separately.
You may call more than one tool."""


# Which tool to try when a search fails or finds nothing.
BACKUP_TOOL = {"web_search": "document_search", "document_search": "web_search"}


def researcher(state: ResearchState) -> dict:
    # Which sub-question are we on? (0 = the first one)
    step = state["current_step"]
    sub_question = state["plan"][step]
    # Copy the lists, then add to the copies (never change the state directly).
    sources: list[Source] = list(state["sources"])
    errors: list[str] = list(state["errors"])
    tool_log: list[str] = list(state["tool_calls"])

    # 1) TOOL CALLING: the model replies with which tool(s) to use + the query.
    calls: list[tuple[str, str]] = []  # list of (tool name, search query)
    try:
        # bind_tools: tell the model which tools exist (name, description, args).
        llm_with_tools = get_llm().bind_tools([web_search, document_search, factory_data])
        response = llm_with_tools.invoke([
            SystemMessage(RESEARCHER_PROMPT),
            HumanMessage(f"Topic: {state['topic']}\nSub-question: {sub_question}"),
        ])
        if isinstance(response, AIMessage):
            # response.tool_calls looks like:
            # [{"name": "web_search", "args": {"query": "..."}, "id": "..."}]
            calls = [
                (call["name"], call["args"].get("query", sub_question))
                for call in response.tool_calls
            ]
    except Exception as exc:
        errors.append(f"Tool selection failed, defaulted to web_search: {short_error(exc)}")
    if not calls:  # the model chose no tool -> use web search by default
        calls = [("web_search", sub_question)]

    # 2) Run each chosen tool. ERROR HANDLING: if a search fails OR finds
    #    nothing, try the other search tool once. factory_data has no backup:
    #    the web can't know our factory's own stock or orders.
    for tool_name, query in calls:
        try:
            found = run_tool(tool_name, query)
            tool_log.append(f"{tool_name}('{query}') -> {len(found)} result(s)")
        except ToolError as exc:
            errors.append(str(exc))  # remember what went wrong
            found = []
        backup = BACKUP_TOOL.get(tool_name)
        if not found and backup:
            try:
                found = run_tool(backup, query)
                tool_log.append(f"{backup}('{query}') -> {len(found)} result(s) [fallback]")
            except ToolError as backup_exc:
                errors.append(str(backup_exc))  # both tools failed
                found = []
        for source in found:
            # Skip duplicates. A web page counts once even if two searches
            # returned different snippets of it (so the list never shows the
            # same link twice); a document paragraph counts once per paragraph.
            if source["tool"] == "web_search":
                is_new = source["location"] not in {s["location"] for s in sources}
            else:
                is_new = source not in sources
            if is_new:
                sources.append(source)

    # 3) Save the results and move on to the next sub-question (step + 1).
    return {"sources": sources, "current_step": step + 1,
            "errors": errors, "tool_calls": tool_log}


# ---------------------------------------------------------------------------
# Node 3: responder
# ---------------------------------------------------------------------------
RESPONDER_PROMPT = """You are a helpful research assistant. Answer the user's
LATEST message.
- If sources are listed below, base facts ONLY on them and cite them inline
  like [1] or [2]. Do not invent sources.
- If there are no sources, answer from the conversation so far and do NOT use
  [n] numbers (numbers from earlier answers no longer apply).
- If information is missing or sources disagree, say so honestly.
- For questions about our factory's data (e.g. a daily report), act like an
  assistant to the manager: put the most urgent problems first, point out
  how problems are linked, and suggest next actions. Don't just repeat every
  row. Only call something a cause when the data shows it (e.g. an order
  "waiting for materials" and that same item is low on stock). If a link is
  only a guess, say it is possible and should be checked.
- Reply in the SAME language the user's latest message is written in
  (English question -> English answer, Chinese -> Chinese). Never switch
  to any other language.
- Be clear and well structured. Stay under about 250 words.
- Do NOT write your own "Sources" list at the end; it is added automatically."""


# A citation group like "[2]", "[3, 5]" or "[1-3]": only digits, commas,
# spaces or dashes inside square brackets.
CITATION = re.compile(r"\[([\d,\s\-–]+)\]")
# Code in the answer, `like_this[0]` or a ```block```. Brackets inside code
# are NOT citations, so we leave code alone.
CODE = re.compile(r"```.*?```|`[^`\n]*`", re.S)
MAX_RANGE = 50  # a citation range longer than this is not a real citation


def _group_numbers(group: str) -> list[int]:
    """The numbers in one citation group: "1-3, 5" -> [1, 2, 3, 5]."""
    numbers: list[int] = []
    for part in group.split(","):                # "1-3, 5" -> ["1-3", " 5"]
        ends = [int(n) for n in re.findall(r"\d+", part)]
        # BUG FIX: a huge range like [1-99999999] used to build a list of
        # 100 million numbers and freeze for seconds. Only expand small ranges.
        if len(ends) == 2 and 0 <= ends[1] - ends[0] <= MAX_RANGE:   # a range like 1-3
            numbers.extend(range(ends[0], ends[1] + 1))
        else:                                       # a single number (or a silly range)
            numbers.extend(ends)
    return numbers


def _outside_code(text: str, change) -> str:
    """Apply change() only to the parts of the text that are NOT code."""
    pieces = CODE.split(text)           # the text between code parts
    codes = CODE.findall(text)          # the code parts themselves
    result = change(pieces[0])
    for code, piece in zip(codes, pieces[1:]):
        result += code + change(piece)  # keep code exactly as it was
    return result


def cited_numbers(answer: str) -> set[int]:
    """Find citation numbers in the answer: [2], [3, 5] and ranges like [1-3].
    BUG FIX: ranges used to be missed, so those sources were not listed."""
    prose = CODE.sub(" ", answer)  # ignore brackets inside code
    return {n for group in CITATION.findall(prose) for n in _group_numbers(group)}


def drop_invalid_citations(answer: str, source_count: int) -> str:
    """Remove citation numbers that don't point to one of THIS turn's sources.

    BUG FIX: when a search found nothing, the model sometimes reused a number
    like [2] from an earlier answer, which pointed to no source at all.
    BUG FIX: code like `my_list[0]` lost its [0]; code is now left alone.
    """
    def fix(match: re.Match) -> str:
        space, group = match.group(1), match.group(2)
        numbers = _group_numbers(group)
        valid = [n for n in numbers if 1 <= n <= source_count]
        if valid == numbers:
            return match.group(0)            # all fine: keep it exactly as written
        if not valid:
            return ""                        # nothing valid: remove it (and its space)
        return space + "[" + ", ".join(str(n) for n in valid) + "]"  # keep valid ones

    # "[ \t]?" also removes the space before a citation we delete:
    # "CEO of Nvidia [2]." -> "CEO of Nvidia."
    pattern = re.compile(r"([ \t]?)" + CITATION.pattern)
    return _outside_code(answer, lambda prose: pattern.sub(fix, prose))


def responder(state: ResearchState) -> dict:
    sources = state["sources"]
    # Number the sources for the model: "[1] Title (link)\nsnippet", ...
    numbered = "\n\n".join(
        f"[{i}] {s['title']} ({s['location']})\n{s['snippet']}"
        for i, s in enumerate(sources, start=1)
    )
    context = f"\n\nSources:\n{numbered}" if sources else "\n\nSources: none"
    # Tell the model about problems, so it can be honest about missing info.
    if state["errors"]:
        context += "\n\nProblems during research:\n" + "\n".join(state["errors"])

    try:
        # Instructions + sources first, then the whole conversation.
        answer = get_llm().invoke([SystemMessage(RESPONDER_PROMPT + context), *state["messages"]]).text
    except Exception as exc:
        # ERROR HANDLING: still reply, and still show what was found.
        answer = f"Sorry, I couldn't write an answer this time. {short_error(exc)}"
        if sources:
            answer += "\n\nThis is what I found while researching:"

    # BUG FIX: the model sometimes copies the "Sources:" section from its earlier
    # answers. Cut off any list it wrote, so ours below is the only one.
    answer = re.split(r"\n\s*\**Sources:?\**\s*\n", answer)[0].rstrip()
    answer = drop_invalid_citations(answer, len(sources))

    # Always add the source list ourselves, so citations never go missing.
    # Only list sources the answer actually cites (e.g. [2], [3, 5] or [1-3]);
    # if it cites none, list them all so nothing is hidden.
    cited = cited_numbers(answer)
    shown = [(i, s) for i, s in enumerate(sources, start=1) if i in cited] or \
            list(enumerate(sources, start=1))
    if sources:
        # A short preview of each source on ONE line (database results have
        # one row per line, so line breaks are replaced with " | ").
        preview = lambda s: " | ".join(s["snippet"].splitlines())[:80]
        answer += "\n\nSources:\n" + "\n".join(
            f"[{i}] {s['title']} - {s['location']}\n    \"{preview(s)}...\""
            for i, s in shown
        )
    # Return the answer as a new AI message. The add_messages reducer APPENDS
    # it to the conversation, so it is remembered for the next turn.
    return {"messages": [AIMessage(answer)]}
