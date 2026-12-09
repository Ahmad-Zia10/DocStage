from langchain_core.documents import Document

import config
from agent.nodes import route_after_grade, route_after_classify, grade_docs, contextualize_question
from langchain_core.messages import HumanMessage


# Routers: pure functions, no API calls
def test_relevant_docs_go_to_generate():
    assert route_after_grade({"relevant": True, "attempts": 1}) == "generate"

def test_irrelevant_docs_rewrite_while_tries_left():
    assert route_after_grade({"relevant": False, "attempts": 1}) == "rewrite"

def test_irrelevant_docs_escalate_when_out_of_tries():
    state = {"relevant": False, "attempts": config.MAX_REWRITES + 1}
    assert route_after_grade(state) == "escalate"

def test_out_of_scope_is_refused():
    assert route_after_classify({"intent": "out_of_scope"}) == "refuse"


# Grader: calls the LLM (one Groq call each)
def test_grader_rejects_irrelevant_docs():
    state = {"question": "How do I read a cookie?", "docs": [Document(page_content="meow")]}
    assert grade_docs(state)["relevant"] is False

def test_grader_accepts_relevant_docs():
    doc = Document(page_content="To read cookies, declare a parameter with Cookie(), "
                                "the same way you use Query and Path.")
    state = {"question": "How do I read a cookie?", "docs": [doc]}
    assert grade_docs(state)["relevant"] is True

def test_first_turn_skips_contextualize():
    state = {"messages": [HumanMessage("How do I read a cookie?")],
             "question": "How do I read a cookie?"}
    assert contextualize_question(state) == {}