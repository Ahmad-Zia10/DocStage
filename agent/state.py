from typing import Annotated, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]   # conversation history: appended, never replaced
    question: str            # standalone question for this turn (set before anything reads it)
    intent: str              # "docs_question" or "out_of_scope"
    query: str               # what we search with (rewritten on retries)
    attempts: int            # how many searches this turn
    docs: list[Document]     # chunks from the latest search
    relevant: bool           # grader verdict on those chunks
    answer: str              # final answer


def initial_state(question: str) -> dict:
    """Start of every turn: add the user's message, reset the per-turn fields."""
    return {
        "messages": [HumanMessage(question)],
        "question": question,
        "query": question,
        "attempts": 0,
    }