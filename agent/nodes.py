from typing import Literal

from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field

import config
from rag import retrieve, generate
from agent.prompts import CLASSIFY_PROMPT, GRADE_PROMPT, REWRITE_PROMPT, CONDENSE_PROMPT


class Intent(BaseModel):
    """Which way to route the question."""
    intent: Literal["docs_question", "out_of_scope"] = Field(
        description="'docs_question' if the FastAPI docs could answer it, else 'out_of_scope'"
    )


class Grade(BaseModel):
    """Do the excerpts answer the question?"""
    answers_question: Literal["yes", "no"] = Field(
        description="'yes' if the excerpts answer the question, otherwise 'no'"
    )


# ------------------------------------------------------------------ nodes

def contextualize_question(state):
    """Turn a follow-up like 'and how do I set one?' into a standalone question."""
    history = state["messages"][:-1][-config.HISTORY_MESSAGES:]   # earlier turns only
    if not history:
        return {}   # first turn: nothing to resolve, skip the LLM call

    lines = [f"{m.type}: {m.content[:300]}" for m in history]    # trim long answers
    prompt = CONDENSE_PROMPT.format(history="\n".join(lines), question=state["question"])
    standalone = config.get_llm().invoke(prompt).content.strip()
    return {"question": standalone, "query": standalone}


def classify_question(state):
    prompt = CLASSIFY_PROMPT.format(question=state["question"])
    result = config.get_llm().with_structured_output(Intent).invoke(prompt)
    return {"intent": result.intent}


def refuse(state):
    text = "I can only answer questions about FastAPI and its documentation."
    return {"docs": [], "answer": text, "messages": [AIMessage(text)]}


def retrieve_docs(state):
    return {"docs": retrieve(state["query"]), "attempts": state["attempts"] + 1}


def grade_docs(state):
    context = "\n\n---\n\n".join(d.page_content for d in state["docs"])
    prompt = GRADE_PROMPT.format(context=context, question=state["question"])
    grade = config.get_llm().with_structured_output(Grade).invoke(prompt)
    return {"relevant": grade.answers_question == "yes"}


def rewrite_query(state):
    prompt = REWRITE_PROMPT.format(question=state["question"], query=state["query"])
    return {"query": config.get_llm().invoke(prompt).content.strip()}


def generate_answer(state):
    text = generate(state["question"], state["docs"])
    return {"answer": text, "messages": [AIMessage(text)]}


def escalate(state):
    text = (
        f"I couldn't find a reliable answer in the FastAPI docs after "
        f"{state['attempts']} searches (last search: \"{state['query']}\"). "
        "Try rephrasing the question, or check the docs directly."
    )
    return {"docs": [], "answer": text, "messages": [AIMessage(text)]}


# ----------------------------------------------------------------- routers

def route_after_classify(state) -> Literal["retrieve", "refuse"]:
    return "retrieve" if state["intent"] == "docs_question" else "refuse"


def route_after_grade(state) -> Literal["generate", "rewrite", "escalate"]:
    if state["relevant"]:
        return "generate"
    if state["attempts"] <= config.MAX_REWRITES:
        return "rewrite"
    return "escalate"