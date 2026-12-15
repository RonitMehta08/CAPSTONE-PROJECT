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
from src.common import DATA, DOCS, RAW, SEED
from src.data import audit_orders, clean_orders, read_orders, read_tickets
from src.evaluate_agent import DIALOGUE, scenarios
from src.evaluate_rag import OUTSIDE, QUESTIONS
from src.features import build_features
from src.llm import REFUSAL, answer, build_prompt, mock_llm
from src.memory import Memory, tokens
from src.predict import RISK_THRESHOLD, load_model, predict_batch, predict_one
from src.rag import read_store, retrieve, section_chunks
from src.risk import design_matrix
from src.text import classify_ticket, clean_text, tfidf_manual
from src.tools import (
    check_delay_compensation,
    credit,
    get_order_details,
    predict_refund_risk,
)


class Orders(unittest.TestCase):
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
        for version, expected in [("v1", 0.7926), ("v2", 0.7974)]:
            scores = load_model(version).predict_proba(x)[:, 1]
            self.assertAlmostEqual(roc_auc_score(y, scores), expected, places=4)
        costs = {}
        for threshold in (0.2, 0.3, 0.4, 0.5):
            flags = scores >= threshold
            costs[threshold] = (
                15 * (flags & (y == 0)).sum() + 120 * (~flags & (y == 1)).sum()
            )
        self.assertEqual(min(costs, key=costs.get), RISK_THRESHOLD)
        self.assertEqual(costs[RISK_THRESHOLD], 6660)
        self.assertAlmostEqual(f1_score(y, scores >= RISK_THRESHOLD), 0.4066, places=4)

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
        self.assertEqual(
            sum(a.endswith(f"[P{i:02}]") for i, a in enumerate(responses, 1)), 10
        )


class Care(unittest.TestCase):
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
