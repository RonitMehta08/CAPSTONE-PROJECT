"""Explicit care routes with a short audit record for each tool call."""

import re

from src.llm import MIN_SCORE, build_prompt, mock_llm
from src.memory import tokens
from src.text import classify_ticket
from src.tools import (
    ORDER_ID,
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

REFERENCE = re.compile(
    r"\b(?:ORD(?!ERS?\b|ERED\b|ERING\b)[\w-]*|(?i:ord)(?=[-\d_])[\w-]*)\b"
)
LATE = re.compile(
    r"\b(late|lateness|delay\w*|compensat\w*|wait\w*|overdue)\b", re.IGNORECASE
)
POLICY = re.compile(
    r"\b(policy|rules?|refund|payment|cancel\w*|promo|cash|gold|fee|credit|missing|quality|account|app)\b",
    re.IGNORECASE,
)


def perceive(message):
    ids = REFERENCE.findall(message)
    return {
        "text": message,
        "ids": ids,
        "order_id": ids[-1] if ids else None,
        "category": classify_ticket(message)[0] if message.strip() else None,
    }


def reason(request, facts):
    text = request["text"]
    if not text.strip():
        return "Please enter a message so I can help.", None
    if any(not ORDER_ID.fullmatch(value) for value in request["ids"]):
        return "Please use ORD followed by exactly six digits.", None
    if len(set(request["ids"])) > 1:
        return "Please send one order ID at a time.", None
    oid = request["order_id"]
    if not oid and LATE.search(text):
        oid = facts.get("order_id", None)
    if oid:
        return "order", oid
    if re.search(
        r"\b(what did I ask|earlier|previous question)\b", text, re.IGNORECASE
    ):
        return "recall", None
    if re.search(
        r"\b(remind me|what is my name|which order|what city)\b", text, re.IGNORECASE
    ):
        return "facts", None
    if (
        re.match(r"(hi|hello|i am |my name is )\b", text, re.IGNORECASE)
        and "?" not in text
        and not POLICY.search(text)
    ):
        return "welcome", None
    return "policy", None


def run_agent(message, session):
    """Perceive, validate, execute read-only tools and ground the response."""
    request = perceive(message)
    route, oid = reason(request, session.facts)
    trace = []
    recalled = session.recall(message) if message.strip() else []
    session.remember(message, request["order_id"] if route == "order" else None)
    view = session.history_for_prompt()

    def call(tool, thought, **args):
        observation = tool(**args)
        trace.append(
            {
                "thought": thought,
                "action": tool.__name__,
                "action_input": args,
                "observation": observation,
            }
        )
        return observation

    def finish(answer, invalid=False):
        session.reply(answer)
        return {
            "answer": answer,
            "trace": trace,
            "category": request["category"],
            "recalled": recalled,
            "buffer_tokens": tokens(view),
            "dropped": len(view) < len(session.buffer) - 1,
            "invalid": invalid,
        }

    chunks = []
    facts = session.facts
    name = facts.get("name", "there")
    if route == "order":
        details = call(
            get_order_details, "Validate the order before further checks.", order_id=oid
        )
        if "error" in details:
            return finish(
                f"Sorry, I could not find {oid}. Please check the order ID.", True
            )
        result = call(
            check_delay_compensation, "Apply the P01 delay bands.", order_id=oid
        )
        call(predict_refund_risk, "Flag possible human follow-up.", order_id=oid)
        delay, amount = result["delay_min"], result["amount_inr"]
        timing = (
            f"a delay of {delay} minutes"
            if delay >= 0
            else f"delivery {-delay} minutes early"
        )
        summary = f"{oid} shows {timing}. The wallet credit is INR {amount}."
        if amount:
            summary += " It is added automatically within 24 hours."
        chunks.append({"id": result["policy_id"], "text": summary})
    elif route in {"recall", "facts", "welcome"}:
        if route == "recall":
            if recalled:
                hit = recalled[0]
                summary = f"On turn {hit['turn']} you asked “{hit['text']}”"
            else:
                summary = "There are no earlier questions in this session."
        elif route == "welcome":
            summary = f"Hello {name}. How can I help with your order?"
        else:
            summary = (
                f"Name: {facts.get('name', 'unknown')}. City: {facts.get('city', 'unknown')}. "
                f"Order: {facts.get('order_id', 'unknown')}."
            )
        chunks.append({"id": "MEMORY", "text": summary})
    elif route != "policy":
        return finish(route, True)

    topical = POLICY.search(message) or (
        request["category"] != "late_delivery"
        and "?" in message
        and not LATE.search(message)
    )
    if route == "policy" or (route == "order" and topical):
        hits = call(
            search_policy,
            f"Search the handbook for this {request['category']} ticket.",
            query=message,
        )["results"]
        if hits[0]["score"] >= MIN_SCORE:
            if route == "order" and not LATE.search(message):
                chunks = hits + chunks
            else:
                chunks.extend(hits)
    context = {
        "facts": facts,
        "buffer": view,
        "recalled": recalled,
        "tools": [entry["observation"] for entry in trace],
    }
    return finish(mock_llm(build_prompt(message, chunks, context)))
