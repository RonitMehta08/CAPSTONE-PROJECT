"""Disambiguate the event a customer is waiting for before retrieving policy."""

import re


def pattern(expression):
    return re.compile(r"\b(?:" + expression + r")\b", re.IGNORECASE)


CASE = pattern(r"ticket|complaint|issue|case|support|care")
TRAVEL = pattern(r"trains?|flights?|airlines?|buses|bus|railway|boarding pass")
ORDER_CONTEXT = pattern(r"food|meal|order|delivery|rider|restaurant|courier|dinner")
UNRESOLVED = pattern(
    r"unresolved|unsolved|unanswered|no (?:answer|response|reply|update|resolution)"
    r"|(?:no one|nobody|not|never|hasn't|haven't|isn't|wasn't|didn't)"
    r"(?:\s+\w+){0,3}\s+(?:repl\w*|solv\w*|resolv\w*|respond\w*|help\w*|fix\w*)"
    r"|still (?:open|pending)|without (?:an? )?(?:answer|response|reply)"
)
ESCALATE = pattern(
    r"escalat\w*|senior (?:care|agent|executive)|speak to (?:a )?supervisor"
)
MONEY = pattern(
    r"refunds?|payments?|reversals?|money back|debited|credited|transaction"
)
MONEY_STATUS = pattern(
    r"(?:refund|payment|reversal)\s+(?:(?:is|was|has been|still)\s+)*(?:late|delayed|overdue|pending|status|timeline)"
    r"|(?:late|delayed|overdue|pending)\s+(?:(?:upi|card|wallet)\s+)?(?:refund|payment|reversal)"
    r"|(?:waiting|waited) for (?:my |the |a )?(?:refund|payment|reversal|money)"
    r"|(?:refund|money).{0,35}(?:credited|processed|reflect|bank account)"
    r"|(?:where|when|how long).{0,35}(?:refund|reversal|money back)"
)
COMPENSATION = pattern(r"compensat\w*|wallet credit|late fee credit")
LATE = pattern(
    r"late|lateness|delay\w*|overdue|taking forever|hasn't arrived|not arrived"
    r"|(?:after|past|beyond|over|missed)\s+(?:(?:the|my|its|original|promised|estimated|scheduled)\s+)*"
    r"(?:eta|delivery time|arrival time|time slot|time|deadline)"
    r"|(?:later|longer) than (?:the )?(?:promised|expected|estimate\w*)"
)
DELIVERY = pattern(r"deliver\w*|food|rider|eta|arriv\w*|reached|meal|dinner|courier")
REMEDY = pattern(
    r"claim|compensat\w*|entitled|anything for|what (?:do|will|can) i get|credit"
)
WAIT = pattern(
    r"wait(?:ed|ing)?|took forever|took too long|hours? (?:to arrive|to reach)"
)


def issue_type(text):
    """Return only high-confidence distinctions. Other topics use raw search."""
    text = " ".join(text.replace("’", "'").split())
    if TRAVEL.search(text) and not ORDER_CONTEXT.search(text):
        return "outside"
    if ESCALATE.search(text) or (CASE.search(text) and UNRESOLVED.search(text)):
        return "escalation"
    if MONEY_STATUS.search(text) or (
        MONEY.search(text) and WAIT.search(text) and not DELIVERY.search(text)
    ):
        return "payment"
    if COMPENSATION.search(text) or LATE.search(text):
        return "delivery"
    if re.fullmatch(
        r"(?:so )?what (?:do|will|can) i get(?: for (?:it|that|this))?[?!.]*",
        text,
        re.IGNORECASE,
    ):
        return "delivery"
    if (
        WAIT.search(text)
        and not MONEY.search(text)
        and (DELIVERY.search(text) or REMEDY.search(text))
    ):
        return "delivery"
    return None


def policy_query(message, issue):
    """Supply handbook vocabulary, never a policy ID, entitlement or amount."""
    if issue == "delivery" and (
        DELIVERY.search(message)
        or COMPENSATION.search(message)
        or re.search(r"\border\b", message, re.IGNORECASE)
    ):
        return f"Late delivery compensation after the promised ETA. {message}"
    if issue == "escalation":
        return (
            f"Escalation of an unresolved care ticket to a senior executive. {message}"
        )
    return message
