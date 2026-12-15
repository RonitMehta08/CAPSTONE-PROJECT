"""Replay the assignment without mocking any tool."""

import pandas as pd

from src.agent import run_agent
from src.common import DOCS, report, table
from src.evaluate_rag import OUTSIDE, QUESTIONS
from src.llm import REFUSAL
from src.memory import Memory
from src.rag import retrieve

DIALOGUE = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", 104, 100),
    ("Order ORD000047 arrived late", 58, 50),
    ("ORD000009 reached after a long wait", 30, 50),
    ("ORD000001 was a bit late", 29, 0),
    ("ORD000002 was fine, just checking the status", 8, 0),
    ("ORD999999 never reached me", None, None),
    ("Where is ORD00026?", None, None),
    ("How long does a card refund take?", None, None),
    ("   ", None, None),
]


def actions(result):
    return [r["action"] for r in result["trace"]]


def policy_replay():
    """Audit end-to-end routing alongside the unchanged raw search."""
    rows = []
    correct = refused = 0
    for i, query in enumerate(QUESTIONS + OUTSIDE, 1):
        result = run_agent(query, Memory())
        answer = result["answer"]
        expected = f"[P{i:02}]" if i <= len(QUESTIONS) else "refuse"
        actual = "refuse" if answer == REFUSAL else answer.split()[-1]
        if expected == actual:
            if i <= len(QUESTIONS):
                correct += 1
            else:
                refused += 1
        search = next(r for r in result["trace"] if r["action"] == "search_policy")
        first = search["observation"]["results"][0]
        rows.append(
            [
                query,
                expected,
                retrieve(query)[0]["id"],
                search["action_input"]["query"] != query,
                first["score"],
                actual,
            ]
        )
    frame = pd.DataFrame(
        rows,
        columns=["question", "expected", "raw first", "expanded", "cosine", "agent"],
    )
    return f"""## Policy routing check

The plain section retriever in Part D uses unmodified questions. For delivery
delays and unresolved cases, the agent can add handbook terms to the search
query. No policy ID, amount or time limit is inserted. The trace records the
query sent to the tool. The cosine cutoff and first-source rule still apply.

{table(frame)}

The agent cited the expected section for **{correct}/{len(QUESTIONS)}** policy
questions and refused **{refused}/{len(OUTSIDE)}** unrelated questions.
These prompts exposed the earlier failures and informed the rules. This is
a regression check on known prompts, not an independent performance estimate.
"""


def follow_up_replay():
    session = Memory()
    run_agent(DIALOGUE[1], session)
    rows = []
    for question in [
        "Can I get a refund because it was late?",
        "It arrived over an hour after the promised ETA. What can I claim?",
        "When will my delayed UPI refund be credited?",
        "My complaint has gone unanswered for days. Can I escalate it?",
        "Why is the train late?",
    ]:
        result = run_agent(question, session)
        rows.append([question, ", ".join(actions(result)) or "none", result["answer"]])
    return table(pd.DataFrame(rows, columns=["follow-up", "tools", "response"]))


def scenarios():
    rows = []
    for i, (message, delay, amount) in enumerate(SCENARIOS, 1):
        result = run_agent(message, Memory())
        tools = actions(result)
        answer = result["answer"]
        if i <= 5:
            observed = result["trace"][1]["observation"]
            match = (
                tools[:2] == ["get_order_details", "check_delay_compensation"]
                and observed["delay_min"] == delay
                and observed["amount_inr"] == amount
                and f"{delay} minutes" in answer
                and f"INR {amount}" in answer
                and answer.endswith("[P01]")
            )
        elif i == 6:
            match = (
                tools == ["get_order_details"]
                and result["trace"][0]["observation"].get("error") == "Order not found"
            )
        elif i == 8:
            match = (
                tools == ["search_policy"]
                and answer.endswith("[P02]")
                and "5 to 7 business days" in answer
            )
        else:
            match = not tools and result["invalid"]
        rows.append(
            [
                message.strip() or "(three spaces)",
                ", ".join(tools) or "none",
                f"{delay} min / INR {amount}" if delay is not None else "—",
                answer,
                match,
            ]
        )
    return pd.DataFrame(
        rows, columns=["request", "tools in order", "expected", "response", "match"]
    )


def main():
    session = Memory()
    log = []
    for i, message in enumerate(DIALOGUE, 1):
        result = run_agent(message, session)
        hits = ", ".join(
            f"turn {h['turn']} ({h['score']:.5f})" for h in result["recalled"]
        )
        log.append(f"""### Turn {i}

**Customer** · {message}

**Care** · {result["answer"]}

- Tools · {", ".join(actions(result)) or "none"}
- Buffer · {result["buffer_tokens"]} words · older turns dropped · {result["dropped"]}
- Recall · {hits or "none"}
""")
    checks = scenarios()
    report(
        DOCS / "agent_report.md",
        f"""# Care session replay

## Routing rules in priority order

| Condition | Action |
|---|---|
| Empty or malformed reference | Request a correction without using tools |
| Explicit IDs in any queue | Call get_order_details once per distinct ID and stop at the first unknown order. After validation, run check_delay_compensation then predict_refund_risk for each |
| Recall or fact request without an ID | Use the closest prior user turn or stored details as MEMORY |
| Delivery delay or compensation follow-up | Reuse the verified ID for the same three order checks. Late arrival includes missed ETAs and refunds requested because of a delay |
| Waiting for money, or an unresolved support case | Search policy without carrying over an unrelated order |
| Greeting without a policy topic | Use stored facts as MEMORY |
| Travel without food-order context | Refuse without using a remembered delivery |
| Other messages and policy questions about an order | Call search_policy. Order results take priority for delays. For other topics use the nearest section or refuse below the cutoff |

Classification never vetoes an order lookup. Every trace records the rule,
tool, arguments and observation. The score can prompt review but cannot change
the credit. Memory uses the current user message and recent complete messages
up to 150 words. Recall runs before insertion to prevent a self-match.
Rejected inputs remain in the transcript and vector history. They cannot
overwrite verified facts. After a multi-order lookup the last ID is remembered.

## Fresh sessions and validation

The last row adds the whitespace rejection. The unknown order returns
“Order not found” on the only lookup. Malformed IDs never reach that tool.

{table(checks)}

## One continuous conversation

{chr(10).join(log)}
Turn 3 uses the order ID in key facts to recheck P01. Turn 11 reads those
facts after the introduction has left the buffer. Turn 12 uses vector recall,
with both turn numbers and cosine scores shown above.

## Additional follow-ups

In a separate session the customer first says “{DIALOGUE[1]}”.
The delay comes from the verified record even if the customer estimates it differently.

{follow_up_replay()}

{policy_replay()}

## Why one agent?

1. One coordinator enforces validation before any order tool runs.
2. A single session owns the last order, reducing accidental cross-order replies.
3. Each rule is short enough to test against a boundary case.
4. Separate models already handle language and risk scoring.
5. Split the workflow if payments require separate privileges or independent queues.
6. A triage agent would hand a validated ID and category to a payments specialist.
7. That specialist would return a redacted status and policy ID to the care coordinator.
8. Human staff would retain authority over disputes and high-risk decisions.
""",
    )
    assert checks.match.all()


if __name__ == "__main__":
    main()
