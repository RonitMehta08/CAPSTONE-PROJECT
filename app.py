"""Local API for completed orders and synthetic support conversations."""

import json
from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from src.agent import run_agent
from src.embeddings import encoder
from src.memory import Memory
from src.monitor import REFERENCE, Monitor
from src.predict import RISK_THRESHOLD, VERSION, load_model, predict_one
from src.text import classify_ticket, router

sessions: dict[str, Memory] = {}
monitor = Monitor(json.loads(REFERENCE.read_text(encoding="utf-8")))
NonBlank = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]


@asynccontextmanager
async def lifespan(app):
    load_model()
    encoder()
    router()
    yield
    sessions.clear()


app = FastAPI(title="Swiggy Care Copilot", version="2.0", lifespan=lifespan)


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Order(Payload):
    order_id: str = Field(pattern=r"^ORD[0-9]{6}$")
    customer_id: str = Field(pattern=r"^C[0-9]{4}$")
    order_date: date = Field(ge=date(1900, 1, 1), le=date(2100, 12, 31))
    order_hour: int = Field(ge=0, le=23, strict=True)
    city: NonBlank
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal[
        "North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"
    ]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(gt=0, strict=True)
    order_value_inr: float = Field(gt=0, strict=True)
    delivery_distance_km: float = Field(ge=0, strict=True)
    promised_eta_min: int = Field(gt=0, strict=True)
    actual_delivery_min: int = Field(ge=0, strict=True)
    restaurant_rating: float = Field(ge=0, le=5, strict=True)
    customer_age: float = Field(gt=0, le=120, strict=True)
    customer_tenure_days: int = Field(ge=0, strict=True)
    orders_last_90d: int = Field(ge=0, strict=True)
    avg_order_value_inr: float = Field(gt=0, strict=True)
    is_high_value_order: bool = Field(strict=True)


class Ticket(Payload):
    text: NonBlank


class Question(Payload):
    session_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    message: NonBlank


@app.get("/health")
def health():
    return {"status": "ok", "model_version": VERSION, "monitor": monitor.snapshot()}


@app.post("/predict-risk")
def risk(order: Order):
    """Return v2's class-weighted probability for triage. It is uncalibrated."""
    score = predict_one(order.model_dump(mode="json"))
    monitor.order(
        order.actual_delivery_min - order.promised_eta_min, score >= RISK_THRESHOLD
    )
    return {
        "probability": score,
        "score_type": "class_weighted",
        "threshold": RISK_THRESHOLD,
        "flagged": score >= RISK_THRESHOLD,
    }


@app.post("/triage")
def triage(ticket: Ticket):
    category, confidence = classify_ticket(ticket.text)
    monitor.ticket(category)
    return {"category": category, "confidence": confidence}


@app.post("/ask")
def ask(question: Question):
    session = sessions.setdefault(question.session_id, Memory())
    with session.lock:
        result = run_agent(question.message, session)
    response = {"answer": result["answer"], "trace": result["trace"]}
    if result["invalid"]:
        raise HTTPException(status_code=422, detail=response)
    return response
