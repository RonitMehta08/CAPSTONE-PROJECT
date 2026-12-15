# Local API run

Started in the project environment with one worker.

~~~sh
python -m uvicorn app:app --host 127.0.0.1 --port 8765
~~~

GET /health returned HTTP 200 in 2055.642 ms with `{"status": "ok", "model_version": "v2", "monitor": {"window_size": 100, "completed": {"risk": 0, "triage": 0}, "latest": {}, "alerts": []}}`.
POST timings include a fresh loopback connection and JSON decoding.

## Batch versus real time

| mode                  |   orders |    total ms |   mean ms/order |
|-----------------------|----------|-------------|-----------------|
| 100 predict_one calls |      100 | 1398.885100 |       13.988851 |
| 1 predict_batch call  |     4000 |   45.918100 |        0.011480 |

One warm-up before timing. The single-call mean divides the total by 100.
Batch includes CSV input and output. The largest in-memory absolute difference
on the same first 100 orders was 1.11e-16. All written values agreed within 1e-6.

- Use one prediction for a live chat about a completed delivery.
- The order is available immediately and staff see the review flag alongside P01.
- Run a nightly batch to rank completed orders for proactive checks.
- One file pass spreads feature construction and model overhead over the queue.


## POST /predict-risk

### Call 1 · HTTP 200 · 81.793 ms

Request

~~~json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
~~~

Response

~~~json
{
  "probability": 0.38462058045551,
  "score_type": "class_weighted",
  "threshold": 0.2,
  "flagged": true
}
~~~

### Call 2 · HTTP 200 · 18.506 ms

Request

~~~json
{
  "order_id": "ORD001259",
  "customer_id": "C0788",
  "order_date": "2026-06-17",
  "order_hour": 14,
  "city": "Jaipur",
  "city_tier": "Tier-2",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 276,
  "delivery_distance_km": 6.5,
  "promised_eta_min": 44,
  "actual_delivery_min": 55,
  "restaurant_rating": 4.1,
  "customer_age": 21.0,
  "customer_tenure_days": 633,
  "orders_last_90d": 21,
  "avg_order_value_inr": 337,
  "is_high_value_order": false
}
~~~

Response

~~~json
{
  "probability": 0.09862004120922316,
  "score_type": "class_weighted",
  "threshold": 0.2,
  "flagged": false
}
~~~

### Call 3 · HTTP 422 · 18.409 ms

Request

~~~json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 0,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
~~~

Response

~~~json
{
  "detail": [
    {
      "type": "greater_than",
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Input should be greater than 0",
      "input": 0,
      "ctx": {
        "gt": 0
      }
    }
  ]
}
~~~

## POST /triage

### Call 1 · HTTP 200 · 18.757 ms

Request

~~~json
{
  "text": "My order has not arrived and it is late"
}
~~~

Response

~~~json
{
  "category": "late_delivery",
  "confidence": 0.9999755620956421
}
~~~

### Call 2 · HTTP 200 · 23.486 ms

Request

~~~json
{
  "text": "I found a hair in my rice"
}
~~~

Response

~~~json
{
  "category": "food_quality",
  "confidence": 0.9986901879310608
}
~~~

### Call 3 · HTTP 422 · 12.430 ms

Request

~~~json
{
  "text": "  "
}
~~~

Response

~~~json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "text"
      ],
      "msg": "String should have at least 1 character",
      "input": "  ",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
~~~

## POST /ask

### Call 1 · HTTP 200 · 58.891 ms

Request

~~~json
{
  "session_id": "demo",
  "message": "My order ORD000266 was very late."
}
~~~

Response

~~~json
{
  "answer": "ORD000266 shows a delay of 104 minutes. The wallet credit is INR 100. It is added automatically within 24 hours. [P01]",
  "trace": [
    {
      "thought": "Validate the order before further checks.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "order_value_inr": 406,
        "membership_level": "Gold",
        "delay_min": 104
      }
    },
    {
      "thought": "Apply the P01 delay bands.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "amount_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Flag possible human follow-up.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "probability": 0.9913891908439296,
        "score_type": "class_weighted",
        "threshold": 0.2,
        "flagged": true
      }
    }
  ]
}
~~~

### Call 2 · HTTP 200 · 56.315 ms

Request

~~~json
{
  "session_id": "demo",
  "message": "Will I get any compensation for it?"
}
~~~

Response

~~~json
{
  "answer": "ORD000266 shows a delay of 104 minutes. The wallet credit is INR 100. It is added automatically within 24 hours. [P01]",
  "trace": [
    {
      "thought": "Validate the order before further checks.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "order_value_inr": 406,
        "membership_level": "Gold",
        "delay_min": 104
      }
    },
    {
      "thought": "Apply the P01 delay bands.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "amount_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Flag possible human follow-up.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "probability": 0.9913891908439296,
        "score_type": "class_weighted",
        "threshold": 0.2,
        "flagged": true
      }
    },
    {
      "thought": "Search the handbook for this refund_status ticket.",
      "action": "search_policy",
      "action_input": {
        "query": "Late delivery compensation after the promised ETA. Will I get any compensation for it?"
      },
      "observation": {
        "results": [
          {
            "id": "P01",
            "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
            "score": 0.6236906865643665
          },
          {
            "id": "P03",
            "text": "## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers.",
            "score": 0.4232445051330989
          },
          {
            "id": "P05",
            "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
            "score": 0.33051955021598783
          }
        ]
      }
    }
  ]
}
~~~

### Call 3 · HTTP 422 · 40.436 ms

Request

~~~json
{
  "session_id": "demo",
  "message": "Where is ORD00026?"
}
~~~

Response

~~~json
{
  "detail": {
    "answer": "Please use ORD followed by exactly six digits.",
    "trace": []
  }
}
~~~
