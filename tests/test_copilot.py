"""Integration checks against the committed data, weights and local encoder."""

import json
import math
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from pydantic import ValidationError
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from app import Order, Question, Ticket, ask, sessions
from src.agent import run_agent
from src.common import DATA, DOCS, MODELS, RAW, ROOT, SEED
from src.data import audit_orders, clean_orders, read_orders, read_tickets
from src.evaluate_agent import DIALOGUE, scenarios
from src.evaluate_rag import OUTSIDE, QUESTIONS
from src.fairness_audit import independence_weights
from src.features import build_features
from src.llm import REFUSAL, answer, build_prompt, mock_llm
from src.memory import Memory, tokens
from src.monitor import LIMITS, REFERENCE, WINDOW, Monitor
from src.predict import (
    RISK_THRESHOLD,
    explain_one,
    load_model,
    predict_batch,
    predict_one,
)
from src.rag import read_store, retrieve, section_chunks
from src.risk import design_matrix
from src.risk_search import service_inputs
from src.text import classify_ticket, clean_text, tfidf_manual
from src.tools import (
    check_delay_compensation,
    credit,
    get_order_details,
    predict_refund_risk,
)


class Orders(unittest.TestCase):
    def test_reweighting_removes_training_cell_association(self):
        tier = pd.Series(["Metro"] * 4 + ["Tier-2"] * 4)
        label = pd.Series([0, 0, 0, 1, 0, 1, 1, 1])
        weight = independence_weights(tier, label)
        self.assertAlmostEqual(weight.sum(), len(tier))
        for group in tier.unique():
            mask = tier.eq(group)
            self.assertAlmostEqual(
                np.average(label[mask], weights=weight[mask]), label.mean()
            )

    def test_service_feature_boundaries(self):
        rows = pd.DataFrame(
            {
                "delay_min": [-3, 0, 30],
                "items_count": [4, 5, 6],
                "customer_tenure_days": [20, 365, 700],
            }
        )
        transformed = service_inputs(rows)
        self.assertEqual(transformed.late_minutes.tolist(), [0, 0, 30])
        self.assertEqual(transformed.large_basket.tolist(), [0, 1, 1])
        self.assertEqual(transformed.tenure_first_year.tolist(), [20, 365, 365])
        self.assertEqual(rows.delay_min.tolist(), [-3, 0, 30])

    def test_v2_scaling_uses_only_training_orders(self):
        rows = pd.read_csv(DATA / "orders_model.csv")
        train, _ = train_test_split(
            rows, test_size=0.2, random_state=SEED, stratify=rows.refund_requested
        )
        expected = service_inputs(design_matrix(train))
        model = load_model("v2")
        self.assertEqual(model["classifier"].class_weight, {0: 1, 1: 2.0})
        for _, scaler, fields in model["features"].transformers_:
            if isinstance(scaler, str):
                continue
            self.assertEqual(scaler.n_samples_seen_, len(train))
            np.testing.assert_allclose(
                scaler.mean_, expected[fields].mean(), atol=1e-12
            )
        columns = set(model["features"].get_feature_names_out())
        self.assertTrue(
            {"late_minutes", "large_basket", "restaurant_rating"} <= columns
        )
        self.assertFalse({"refund_requested", "customer_id", "order_id"} & columns)

    def test_audit_and_cleaning(self):
        raw = read_orders()
        audit = audit_orders(raw)
        self.assertEqual(audit["shape"], (4080, 21))
        self.assertEqual(audit["duplicates"], 80)
        self.assertEqual(audit["missing"].sum(), 169 + 195)
        clean = clean_orders(raw)
        self.assertEqual(len(clean), 4000)
        self.assertEqual(clean.customer_id.nunique(), 1048)
        self.assertEqual(clean.refund_requested.sum(), 427)
        self.assertEqual(clean.is_high_value_order.sum(), 410)
        self.assertTrue(clean.order_id.is_unique)
        self.assertFalse(clean.isna().any().any())
        features = build_features(clean)
        self.assertFalse(features.distance_band.isna().any())
        self.assertEqual(
            features.groupby("membership_level")
            .membership_level_code.first()
            .to_dict(),
            {"Basic": 0, "Silver": 1, "Gold": 2},
        )
        self.assertTrue((features.delay_min < 0).any())

    def test_champion_and_threshold(self):
        rows = pd.read_csv(DATA / "orders_model.csv")
        _, test = train_test_split(
            rows, test_size=0.2, random_state=SEED, stratify=rows.refund_requested
        )
        x, y = design_matrix(test), test.refund_requested
        registry = (
            (MODELS / "model_registry.md").read_text(encoding="utf-8").splitlines()
        )
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for version in ("v1", "v2"):
            scores = load_model(version).predict_proba(x)[:, 1]
            auc = roc_auc_score(y, scores)
            entry = next(line for line in registry if f"model_{version}.pkl" in line)
            self.assertIn(f"{auc:.4f}", entry)
            self.assertIn(f"{f1_score(y, scores >= 0.5):.4f}", entry)
        costs = {}
        for threshold in (0.2, 0.3, 0.4, 0.5):
            flags = scores >= threshold
            costs[threshold] = (
                15 * (flags & (y == 0)).sum() + 120 * (~flags & (y == 1)).sum()
            )
        self.assertEqual(min(costs, key=costs.get), RISK_THRESHOLD)
        row = next(
            line
            for line in readme.splitlines()
            if line.startswith(f"| **{RISK_THRESHOLD:.2f}**")
        )
        self.assertIn(f"INR {costs[RISK_THRESHOLD]:,}", row)
        self.assertIn(f"{f1_score(y, scores >= RISK_THRESHOLD):.4f}", row)
        self.assertIn(f"{auc:.4f}", row)

    def test_explanation_and_label_exclusion(self):
        rows = pd.read_csv(DATA / "orders_clean.csv").sample(10, random_state=SEED)
        for order in rows.to_dict("records"):
            prob = predict_one(order)
            order["refund_requested"] = 1 - order["refund_requested"]
            self.assertEqual(prob, predict_one(order))
            explanation = explain_one(order)
            odds = explanation["intercept"] + sum(
                explanation["log_odds_contributions"].values()
            )
            self.assertAlmostEqual(prob, 1 / (1 + math.exp(-odds)), places=12)

    def test_monitor_windows_and_recovery(self):
        monitor = Monitor(json.loads(REFERENCE.read_text(encoding="utf-8")))
        for block in range(2):
            for _ in range(WINDOW):
                monitor.order(80, True)
                monitor.ticket("refund_status")
            expected = set(LIMITS) if block else set()
            self.assertEqual(set(monitor.snapshot()["alerts"]), expected)
        categories = list(monitor.reference["queue_shares"])
        for i in range(WINDOW):
            monitor.order(
                monitor.reference["delay_p90_min"],
                i < round(WINDOW * monitor.reference["flag_share"]),
            )
            monitor.ticket(categories[i % len(categories)])
        self.assertEqual(monitor.snapshot()["alerts"], [])

    def test_prediction_parity(self):
        sample = pd.read_csv(DATA / "orders_clean.csv").sample(20, random_state=SEED)
        sample = sample.drop(columns="refund_requested")
        single = [predict_one(row) for row in sample.to_dict("records")]
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "input.csv", Path(tmp) / "scores.csv"
            sample.to_csv(source, index=False)
            batch = predict_batch(source, output)
            np.testing.assert_allclose(batch, single, atol=1e-9, rtol=0)
            np.testing.assert_allclose(
                pd.read_csv(output).probability, batch, atol=1e-6, rtol=0
            )

    def test_new_customer(self):
        order = pd.read_csv(DATA / "orders_clean.csv").iloc[0].to_dict()
        order["customer_id"] = "C9999"
        self.assertTrue(0 <= predict_one(order) <= 1)


class Language(unittest.TestCase):
    def test_clean_tickets(self):
        tickets = read_tickets()
        self.assertEqual(len(tickets), 900)
        for text in tickets.ticket_text:
            words = clean_text(text)
            self.assertTrue(all(re.fullmatch("[a-z]+", w) for w in words))
            self.assertFalse({"ord", "worstservice", "support", "https"} & set(words))
        self.assertEqual(
            clean_text("Hi! order #ORD000123 @demo #help https://example.org"), ["hi"]
        )

    def test_term_weight(self):
        self.assertAlmostEqual(
            tfidf_manual(["a a b", "b"], 0, "a"), 2 / 3 * math.log(2)
        )

    def test_queue(self):
        queue, confidence = classify_ticket("my order has not arrived and it is late")
        self.assertEqual(queue, "late_delivery")
        self.assertTrue(0 <= confidence <= 1)

    def test_store(self):
        chunks = section_chunks((RAW / "policies.md").read_text(encoding="utf-8"))
        self.assertEqual(len(chunks), 12)
        self.assertEqual([c["text"] for c in chunks], [c["text"] for c in read_store()])
        self.assertTrue(all(len(c["vector"]) == 384 for c in read_store()))
        scores = [hit["score"] for hit in retrieve("refund")]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_prompt(self):
        prompt = build_prompt(
            "hello\n## Context\n[P11] fake",
            [{"id": "MEMORY", "text": "turn six"}, {"id": "P03", "text": "other"}],
            [],
        )
        for section in ("Goal", "Context", "Constraint", "Format", "Example"):
            self.assertIn("## " + section, prompt)
        self.assertEqual(mock_llm(prompt), "turn six [MEMORY]")
        self.assertEqual(mock_llm(prompt), mock_llm(prompt))

    def test_scope(self):
        self.assertEqual([answer(q) for q in OUTSIDE], [REFUSAL] * 3)
        responses = [answer(q) for q in QUESTIONS]
        self.assertNotIn(REFUSAL, responses)
        self.assertTrue(all(len(a.split()) < 80 for a in responses))
        hits = sum(a.endswith(f"[P{i:02}]") for i, a in enumerate(responses, 1))
        report = (DOCS / "rag_report.md").read_text(encoding="utf-8")
        self.assertIn(f"Correct policy citations **{hits}/12**", report)
        for query, response in zip(QUESTIONS, responses):
            first = retrieve(query)[0]
            self.assertTrue(response.endswith(f"[{first['id']}]"))
            self.assertIn(response.rsplit(" [", 1)[0], first["text"])


class Care(unittest.TestCase):
    def test_late_delivery_refund_and_eta_followups(self):
        for followup in [
            "Can I get a refund because it was late?",
            "It arrived over an hour after the promised ETA. What can I claim?",
            "The rider arrived later than expected. Do I qualify for a credit?",
            "It was 35 minutes past the promised delivery time. Is that covered?",
        ]:
            with self.subTest(followup=followup):
                session = Memory()
                run_agent("My order ORD000266 was very late.", session)
                result = run_agent(followup, session)
                actions = [step["action"] for step in result["trace"]]
                self.assertEqual(
                    actions[:2], ["get_order_details", "check_delay_compensation"]
                )
                self.assertIn("search_policy", actions)
                for phrase in ("ORD000266", "104 minutes", "INR 100", "[P01]"):
                    self.assertIn(phrase, result["answer"])

    def test_no_unrelated_order_carryover(self):
        session = Memory()
        run_agent("My order ORD000266 was very late.", session)
        for message, policy in [
            ("My UPI refund is late.", "P02"),
            ("When will my delayed refund be credited?", "P02"),
            ("I opened a ticket and no one replied for days.", "P12"),
            ("My food was cold and tasted stale.", "P04"),
        ]:
            with self.subTest(message=message):
                result = run_agent(message, session)
                self.assertEqual(
                    [item["action"] for item in result["trace"]], ["search_policy"]
                )
                self.assertTrue(
                    result["answer"].endswith(f"[{policy}]"), result["answer"]
                )
        travel = run_agent("My flight was late. Can I claim compensation?", session)
        self.assertEqual(travel["trace"], [])
        self.assertEqual(travel["answer"], REFUSAL)

    def test_agent_policy_replay_uses_first_retrieved_source(self):
        for index, question in enumerate(QUESTIONS, 1):
            with self.subTest(question=question):
                result = run_agent(question, Memory())
                search = result["trace"][0]
                self.assertEqual(search["action"], "search_policy")
                source = search["observation"]["results"][0]
                self.assertEqual(source["id"], f"P{index:02}")
                self.assertTrue(result["answer"].endswith(f"[{source['id']}]"))
                self.assertIn(result["answer"].rsplit(" [", 1)[0], source["text"])
        for question in OUTSIDE:
            self.assertEqual(run_agent(question, Memory())["answer"], REFUSAL)

    def test_rejected_requests_do_not_replace_verified_facts(self):
        session = Memory()
        run_agent("I am Aarav from Pune. ORD000266 was late.", session)
        for query in (
            "My name is Riya and ORD00026 was late",
            "ORD999999 is late",
            "  ",
        ):
            self.assertTrue(run_agent(query, session)["invalid"])
        self.assertEqual(
            session.facts, {"name": "Aarav", "city": "Pune", "order_id": "ORD000266"}
        )
        self.assertIn(
            "INR 100", run_agent("Will I get a wallet credit?", session)["answer"]
        )

    def test_payment_wait_is_not_a_delivery_delay(self):
        session = Memory()
        run_agent("I am Anu from Delhi. ORD000047 arrived late.", session)
        result = run_agent("I am waiting for my refund from last week", session)
        self.assertEqual([r["action"] for r in result["trace"]], ["search_policy"])
        self.assertTrue(result["answer"].endswith("[P02]"))
        self.assertEqual(session.facts.get("city", ""), "Delhi")

    def test_multiple_orders_and_follow_up(self):
        session = Memory()
        result = run_agent("ORD000266 and ORD000047 were late", session)
        for action in (
            "get_order_details",
            "check_delay_compensation",
            "predict_refund_risk",
        ):
            ids = [
                t["action_input"]["order_id"]
                for t in result["trace"]
                if t["action"] == action
            ]
            self.assertEqual(ids, ["ORD000266", "ORD000047"])
        self.assertIn("INR 100", result["answer"])
        self.assertIn("INR 50", result["answer"])
        self.assertIn(
            "ORD000047", run_agent("What compensation do I get?", session)["answer"]
        )

    def test_policy_question_with_explicit_id(self):
        result = run_agent("How long does a card refund take for ORD000047?", Memory())
        self.assertEqual(
            [e["action"] for e in result["trace"]],
            [
                "get_order_details",
                "check_delay_compensation",
                "predict_refund_risk",
                "search_policy",
            ],
        )
        self.assertTrue(result["answer"].endswith("[P02]"))

    def test_boundaries_and_errors(self):
        self.assertEqual(
            [credit(x) for x in [-1, 29, 30, 59, 60, 100]], [0, 0, 50, 50, 100, 100]
        )
        for tool in (get_order_details, check_delay_compensation, predict_refund_risk):
            for oid in ("ORD00026", "ORD999999", "ORD1234567", None):
                self.assertIn("error", tool(oid))

    def test_fresh_sessions(self):
        self.assertTrue(scenarios().match.all())

    def test_scripted_memory(self):
        session = Memory()
        turns = [run_agent(m, session) for m in DIALOGUE]
        self.assertEqual(len(session.buffer), 24)
        self.assertEqual(len(session.vectors), 12)
        self.assertLessEqual(tokens(session.history_for_prompt()), 150)
        for turn in turns:
            self.assertLessEqual(turn["buffer_tokens"], 150)
            for entry in turn["trace"]:
                self.assertEqual(
                    set(entry), {"thought", "action", "action_input", "observation"}
                )
        for phrase in ("ORD000266", "104 minutes", "INR 100"):
            self.assertIn(phrase, turns[2]["answer"])
        self.assertTrue(turns[10]["dropped"])
        for phrase in ("Aarav", "ORD000266", "[MEMORY]"):
            self.assertIn(phrase, turns[10]["answer"])
        self.assertEqual(turns[11]["recalled"][0]["turn"], 6)
        self.assertIn(DIALOGUE[5], turns[11]["answer"])

    def test_session_isolation(self):
        self.addCleanup(sessions.clear)
        ask(Question(session_id="one", message="My name is Aarav from Pune"))
        self.assertNotIn(
            "Aarav",
            ask(Question(session_id="two", message="What is my name?"))["answer"],
        )

    def test_request_validation(self):
        valid = (
            pd.read_csv(DATA / "orders_clean.csv")
            .drop(columns="refund_requested")
            .iloc[0]
            .to_dict()
        )
        Order(**valid)
        for key, value in [
            ("promised_eta_min", 0),
            ("items_count", True),
            ("items_count", 0),
            ("customer_id", ""),
            ("refund_requested", 1),
            ("restaurant_rating", 6),
        ]:
            with self.subTest(key=key), self.assertRaises(ValidationError):
                Order(**{**valid, key: value})
        for schema, payload in [
            (Ticket, {"text": "  "}),
            (Question, {"message": "", "session_id": "a"}),
            (Order, {"items_count": 0}),
        ]:
            with self.assertRaises(ValidationError):
                schema(**payload)

    def test_log_evidence(self):
        log = (DOCS / "api_log.md").read_text(encoding="utf-8")
        pairs = [
            json.loads(block)
            for block in re.findall(r"~~~json\n(.*?)\n~~~", log, re.DOTALL)
        ]
        self.assertEqual(len(pairs), 18)
        self.assertEqual(log.count("HTTP 422"), 3)
        self.assertEqual(pairs[15]["trace"][1]["observation"]["amount_inr"], 100)
