from typing import Literal

from pydantic import BaseModel, Field

import config
from rag import retrieve, generate
from agent.prompts import CLASSIFY_PROMPT, GRADE_PROMPT, REWRITE_PROMPT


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

def classify_question(state):
    prompt = CLASSIFY_PROMPT.format(question=state["question"])
    result = config.get_llm().with_structured_output(Intent).invoke(prompt)
    return {"intent": result.intent}


def refuse(state):
    return {"docs": [], "answer": "I can only answer questions about FastAPI and its documentation."}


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
    return {"answer": generate(state["question"], state["docs"])}


def escalate(state):
    return {
        "docs": [],
        "answer": (
            f"I couldn't find a reliable answer in the FastAPI docs after "
            f"{state['attempts']} searches (last search: \"{state['query']}\"). "
            "Try rephrasing the question, or check the docs directly."
        ),
    }


# ----------------------------------------------------------------- routers

def route_after_classify(state) -> Literal["retrieve", "refuse"]:
    return "retrieve" if state["intent"] == "docs_question" else "refuse"


def route_after_grade(state) -> Literal["generate", "rewrite", "escalate"]:
    if state["relevant"]:
        return "generate"
    if state["attempts"] <= config.MAX_REWRITES:
        return "rewrite"
    return "escalate"