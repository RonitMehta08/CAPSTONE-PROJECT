"""Run a real single-worker localhost server and record its HTTP responses."""

import json
import subprocess
import sys
import time
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.common import DATA, DOCS, ROOT, report, table
from src.predict import predict_batch, predict_one

COMMAND = "-m uvicorn app:app --host 127.0.0.1 --port 8765"
SOURCE = DATA / "orders_clean.csv"


def request(path, payload=None):
    conn = HTTPConnection("127.0.0.1", 8765, timeout=60)
    try:
        start = time.perf_counter()
        conn.request(
            "GET" if payload is None else "POST",
            path,
            json.dumps(payload) if payload else None,
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        body = json.loads(response.read())
        return response.status, body, 1000 * (time.perf_counter() - start)
    finally:
        conn.close()


def record(records):
    log = []
    for endpoint, examples in {
        "/predict-risk": [records[0], records[1], dict(records[0], items_count=0)],
        "/triage": [
            {"text": s}
            for s in [
                "My order has not arrived and it is late",
                "I found a hair in my rice",
                "  ",
            ]
        ],
        "/ask": [
            {"session_id": "demo", "message": m}
            for m in [
                "My order ORD000266 was very late.",
                "Will I get any compensation for it?",
                "Where is ORD00026?",
            ]
        ],
    }.items():
        log.append(f"## POST {endpoint}\n")
        for i, payload in enumerate(examples, 1):
            status, body, ms = request(endpoint, payload)
            assert status == (422 if i == 3 else 200), body
            log.append(f"""### Call {i} · HTTP {status} · {ms:.3f} ms

Request

~~~json
{json.dumps(payload, indent=2)}
~~~

Response

~~~json
{json.dumps(body, indent=2)}
~~~
""")
    return "\n".join(log)


def benchmark(records):
    predict_one(records[0])
    start = time.perf_counter()
    single = [predict_one(row) for row in records[:100]]
    elapsed = (time.perf_counter() - start) * 1000
    with TemporaryDirectory() as tmp:
        output = Path(tmp) / "scored.csv"
        start = time.perf_counter()
        batch = predict_batch(SOURCE, output)
        total = (time.perf_counter() - start) * 1000
        np.testing.assert_allclose(
            batch, pd.read_csv(output).probability, rtol=0, atol=1e-6
        )
    delta = np.abs(batch[:100] - single).max()
    assert delta <= 1e-9
    rows = [
        ["100 predict_one calls", 100, elapsed, elapsed / 100],
        ["1 predict_batch call", len(batch), total, total / len(batch)],
    ]
    return f"""## Batch versus real time

{table(pd.DataFrame(rows, columns=["mode", "orders", "total ms", "mean ms/order"]), 6)}

One warm-up before timing. The single-call mean divides the total by 100.
Batch includes CSV input and output. The largest in-memory absolute difference
on the same first 100 orders was {delta:.3g}. All written values agreed within 1e-6.

- Use one prediction for a live chat about a completed delivery.
- The order is available immediately and staff see the review flag alongside P01.
- Run a nightly batch to rank completed orders for proactive checks.
- One file pass spreads feature construction and model overhead over the queue.
"""


def main():
    records = pd.read_csv(SOURCE).drop(columns="refund_requested").to_dict("records")
    server = subprocess.Popen([sys.executable, *COMMAND.split()], cwd=ROOT)
    try:
        for _ in range(240):
            if server.poll() is not None:
                raise RuntimeError("Server exited before becoming ready")
            try:
                status, health, ms = request("/health")
                assert status == 200 and health["model_version"] == "v2"
                break
            except OSError:
                time.sleep(0.25)
        else:
            raise TimeoutError("Server startup timed out")
        log = record(records)
    finally:
        server.terminate()
        server.wait(timeout=30)
    report(
        DOCS / "api_log.md",
        f"""# Local API run

Started in the project environment with one worker.

~~~sh
python {COMMAND}
~~~

GET /health returned HTTP {status} in {ms:.3f} ms with `{json.dumps(health)}`.
POST timings include a fresh loopback connection and JSON decoding.

{benchmark(records)}

{log}
""",
    )


if __name__ == "__main__":
    main()
