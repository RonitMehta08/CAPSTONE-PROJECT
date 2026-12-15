"""Explicit care routes with a short audit record for each tool call."""

import re

from src.intents import issue_type, policy_query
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
POLICY = re.compile(
    r"\b(policy|rules?|refund\w*|payment|cancel\w*|promo|cash|gold|fee|credit|missing|quality|account|app|claim|compensat\w*)\b",
    re.IGNORECASE,
)


def perceive(message):
    ids = REFERENCE.findall(message)
    return {
        "text": message,
        "ids": ids,
        "order_id": ids[-1] if ids else None,
        "issue": issue_type(message),
        "category": classify_ticket(message)[0] if message.strip() else None,
    }


def reason(request, facts):
    text = request["text"]
    if not text.strip():
        return "Please enter a message so I can help.", None
    if any(not ORDER_ID.fullmatch(value) for value in request["ids"]):
        return "Please use ORD followed by exactly six digits.", None
    if request["ids"]:
        return "order", list(dict.fromkeys(request["ids"]))
    if re.search(
        r"\b(what did I ask|what was my previous question|what did I say earlier)\b",
        text,
        re.IGNORECASE,
    ):
        return "recall", None
    if re.search(
        r"\b(remind me|what is my name|which order|what city)\b", text, re.IGNORECASE
    ):
        return "facts", None
    remembered = facts.get("order_id", None)
    if remembered and request["issue"] == "delivery":
        return "order", [remembered]
    if (
        re.match(r"(hi|hello|i am |my name is )\b", text, re.IGNORECASE)
        and "?" not in text
        and request["issue"] is None
        and not POLICY.search(text)
    ):
        return "welcome", None
    return "policy", None


def run_agent(message, session):
    """Perceive, validate, execute read-only tools and ground the response."""
    request = perceive(message)
    route, ids = reason(request, session.facts)
    trace = []
    recalled = session.recall(message) if message.strip() else []
    session.remember(message, update_facts=False)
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

    if route not in {"order", "facts", "recall", "welcome", "policy"}:
        return finish(route, True)
    if route == "order":
        for oid in ids:
            details = call(
                get_order_details,
                "Validate the order before further checks.",
                order_id=oid,
            )
            if "error" in details:
                return finish(
                    f"Sorry, I could not find {oid}. Please check the order ID.", True
                )

    session.update_facts(message, request["order_id"])
    facts = session.facts
    chunks = []
    if route == "order":
        credits = []
        for oid in ids:
            result = call(
                check_delay_compensation, "Apply the P01 delay bands.", order_id=oid
            )
            call(predict_refund_risk, "Flag possible human follow-up.", order_id=oid)
            credits.append(result)
        summary = describe_credits(credits)
        if len(credits) == 1 and credits[0]["amount_inr"]:
            summary += " It is added automatically within 24 hours."
        chunks.append({"id": credits[0]["policy_id"], "text": summary})
    elif route in {"recall", "facts", "welcome"}:
        if route == "recall":
            if recalled:
                hit = recalled[0]
                summary = f"On turn {hit['turn']} you asked “{hit['text']}”"
            else:
                summary = "There are no earlier questions in this session."
        elif route == "welcome":
            name = facts.get("name", "there")
            summary = f"Hello {name}. How can I help with your order?"
        else:
            summary = (
                f"Name: {facts.get('name', 'unknown')}. City: {facts.get('city', 'unknown')}. "
                f"Order: {facts.get('order_id', 'unknown')}."
            )
        chunks.append({"id": "MEMORY", "text": summary})
    issue = request["issue"]
    topical = (
        POLICY.search(message)
        or issue in {"payment", "escalation"}
        or (
            "?" in message
            and (request["category"] != "late_delivery" or issue == "delivery")
        )
    )
    if issue == "outside" and route in {"order", "policy"}:
        # A remembered food order must not supply travel compensation.
        chunks = []
    elif route == "policy" or (route == "order" and topical):
        hits = call(
            search_policy,
            f"Search the handbook for this {request['category']} ticket.",
            query=policy_query(message, issue),
        )["results"]
        if hits[0]["score"] >= MIN_SCORE:
            if route == "order" and issue != "delivery":
                chunks = hits + chunks
            else:
                chunks.extend(hits)
        elif route == "order" and issue != "delivery":
            chunks = []
    context = {
        "facts": facts,
        "buffer": view,
        "recalled": recalled,
        "tools": [entry["observation"] for entry in trace],
    }
    return finish(mock_llm(build_prompt(message, chunks, context)))


def describe_credits(credits):
    if len(credits) > 1:
        rows = [
            f"{c['order_id']} delay {c['delay_min']} minutes, INR {c['amount_inr']}."
            for c in credits[:8]
        ]
        if len(credits) > 8:
            rows.append("Additional results are in the tool trace.")
        return " ".join(rows)
    item = credits[0]
    delay = item["delay_min"]
    timing = (
        f"a delay of {delay} minutes"
        if delay >= 0
        else f"delivery {-delay} minutes early"
    )
    return f"{item['order_id']} shows {timing}. The wallet credit is INR {item['amount_inr']}."
