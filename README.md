# Swiggy Care Copilot

**IIT Patna · AI & ML capstone**  /  Python 3.13  /  CPU  /  FastAPI  /  Synthetic data

> **Customer**  My order ORD000266 was very late.
>
> **Customer**  Will I get any compensation for it?
>
> **Care**  ORD000266 shows a delay of 104 minutes. The wallet credit is INR 100. It is added automatically within 24 hours. [P01]

## Overview

One order leads to three separate decisions. The ticket router assigns a queue. A risk model estimates whether the customer will request a refund. The handbook determines the credit.

For the conversation above, the agent remembers the order number, looks up a **30-minute promise** and a **134-minute delivery**, and applies P01. The model estimates **96.86%** refund risk and flags the order for review. Changing the score cannot change the INR 100 credit. The fitted model's calculation appears in `docs/monitoring.md`.

| Population | Task | Evidence |
|---|---|---|
| 4,000 delivered orders · 1,048 customers | Prioritise proactive care | `docs/modelling_report.md` |
| 900 tickets · 6 queues | Route incoming text | `docs/text_report.md` |
| 12 policy sections | Quote a source or decline | `docs/rag_report.md` |
| 12 conversation turns · 8 scenarios | Verify memory and tool use | `docs/agent_report.md` |

This is an AI-assisted reference implementation built with OpenAI Codex from the supplied project brief and unchanged data generator. All reported experiments ran locally. The orders, tickets and policies are fictional.

## Results summary

### Refund risk · 800 test orders

**Compact logistic regression** led six candidates on mean five-fold training ROC AUC, **0.7772 ± 0.0270**. It uses 11 inputs covering delay, restaurant rating, item count, tenure, payment and customer segment.

| Cutoff | Test ROC AUC | Precision | Recall | F1 | False alarms | Missed refunds | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.7930 | 0.9000 | 0.2118 | 0.3429 | 2 | 67 | INR 8,070 |
| **0.20** | **0.7930** | **0.3736** | **0.4000** | **0.3864** | **57** | **51** | **INR 6,975** |

Lowering the cutoff catches 16 additional requests and raises 55 additional false alarms. At INR 120 per miss and INR 15 per false alarm, estimated cost falls by **INR 1,095**. Real savings depend on whether outreach prevents a refund.

**How strong is the evidence?** The approximate 95% bootstrap interval for the selected model's test ROC AUC is 0.7421–0.8424. Tuned XGBoost scored 0.7739 in cross-validation and 0.7974 on the test set. The compact model led on three of five training folds and improved test average precision from 0.4750 to 0.4812. Its test recall at 0.20 fell from 43.53% to 40.00%. The small differences warrant another validation period. The training folds determined model selection.

### Ticket routing · 180 test tickets

| Classifier | Macro-F1 | Use |
|---|---:|---|
| TF-IDF + logistic regression | 0.9500 | Sparse baseline |
| **MiniLM + PyTorch MLP** | **0.9779** | Agent and `/triage` |

The training data contained the same cleaned wording as 105 of the 180 test tickets. All four neural errors occurred among the 39 tickets with a second complaint. A useful next evaluation would hold out entire complaint templates and score primary and secondary issues separately.

### Policy retrieval · 12 questions

| Method | Hit@1 | Hit@3 |
|---|---:|---:|
| **MiniLM · complete sections** | 10/12 (83.33%) | 11/12 (91.67%) |
| MiniLM · 200 characters | 10/12 (83.33%) | 11/12 (91.67%) |
| Keyword overlap | 5/12 (41.67%) | 8/12 (66.67%) |

Complete sections preserve the rule and its conditions together. A 0.20 cosine cutoff refused **3/3** unrelated questions and **0/12** in-scope questions. The wait-time and escalation questions still received the wrong policy. The first result matters because the deterministic responder quotes only that source.

## Setup

Use Python 3.13 from the repository root. Trained models and processed data are included. The first encoder load downloads a pinned public MiniLM snapshot. No account, paid API or GPU is required.

<details open>
<summary><strong>Windows PowerShell · tested environment</strong></summary>

~~~powershell
uv venv --python 3.13
uv pip install --torch-backend cpu -r requirements.txt
$env:Path = "$PWD\.venv\Scripts;$env:Path"
$env:PYTHONUTF8 = "1"
python -m src.embeddings
$env:HF_HUB_OFFLINE = "1"
python -m unittest discover -s tests -v
~~~

With standard Python, create the environment with `py -3.13 -m venv .venv`, put its Scripts directory first as above, then run `python -m pip install -r requirements.txt` in place of the two uv commands. Set offline mode only after the first successful download.

</details>

<details>
<summary><strong>Linux or Apple silicon · alternative setup</strong></summary>

~~~sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.embeddings
export HF_HUB_OFFLINE=1
python -m unittest discover -s tests -v
~~~

On macOS install `libomp` before XGBoost. The tested pins target a modern CPU environment. Intel Mac compatibility has not been verified.

</details>

### Try a session

~~~sh
python -m uvicorn app:app --host 127.0.0.1 --port 8765
~~~

Open the local `/docs` interface on port 8765. Use one worker so subsequent messages can find their session. The server stores conversations in memory until it stops.

| Method | Route | Input | Response |
|---|---|---|---|
| GET | `/health` | None | Status, risk version and traffic alerts |
| POST | `/predict-risk` | A cleaned order without the target | Probability, cutoff and review flag |
| POST | `/triage` | `{"text":"My order is late"}` | Queue and confidence |
| POST | `/ask` | `{"session_id":"demo","message":"ORD000266 was late"}` | Answer and tool trace |

Send `{"session_id":"demo","message":"Will I get any compensation for it?"}` next. For complete risk payloads and validation errors see `docs/api_log.md`. Stop the interactive server before regenerating that log.

## How to reproduce

Run these commands in order after setup. Each stage writes its own data, weights or report. The API logger starts and stops a fresh server on port 8765. Its measurements will vary by machine.

~~~sh
python src/generate_data.py
python -m src.data
python -m src.features
python -m src.segments
python -m src.train
python -m src.train_text
python -m src.evaluate_rag
python -m src.evaluate_agent
python -m src.monitor
python -m src.api_log
python -m src.verify
~~~

Generation uses seed 2604. Splits, model fitting and tuning use seed 42. The risk cutoff in `src/predict.py` records the cheapest tested point. Review it against the cost table after changing the data or model. The registry records the date of each training run.

## Repository layout

| Part | Main files | Written evidence |
|---|---|---|
| A · Data | `src/generate_data.py`, `data.py`, `features.py` | `docs/data_audit.md`, `docs/eda_findings.md` |
| B · Risk | `src/segments.py`, `risk.py`, `train.py`, `predict.py` | `docs/modelling_report.md`, `models/model_registry.md` |
| C · Language | `src/text.py`, `embeddings.py`, `train_text.py` | `docs/text_report.md` |
| D · Retrieval | `src/rag.py`, `llm.py`, `evaluate_rag.py`, `prompts/system_prompt.md` | `docs/rag_report.md` |
| E · Conversations | `src/tools.py`, `memory.py`, `agent.py`, `evaluate_agent.py` | `docs/agent_report.md` |
| F · Serving | `app.py`, `src/monitor.py`, `src/api_log.py`, `tests/test_copilot.py` | `docs/api_log.md`, `docs/monitoring.md`, `docs/test_run.md` |

`data/raw/` holds the three generator outputs. `data/processed/` contains derived tables and the vector store. `models/` holds fitted artefacts. `notebooks/` is optional and empty.

## Model card

**Intended use.** Assist a human care team after delivery and before a possible complaint. The target is a refund **request**. Actual delivery duration is needed, so the model cannot score an order at checkout or decide refund eligibility.

**Population.** The generator produces 4,080 rows with 80 exact duplicates. Among 4,000 distinct orders, 427 requested a refund (10.675%). Orders span January through June 2026. The ticket templates and handbook are synthetic. Ticket-to-order assignments are random, so the agent uses explicit customer references.

**Performance.** Version 2 achieved ROC AUC 0.7930 and F1 0.3864 at 0.20. Of 91 flagged test orders, 34 requested refunds. The remaining 51 requests were missed. The Brier score was 0.0731. Treat individual probabilities as estimates pending a separate calibration study.

**Fairness.** The test split contains 67 positive Metro cases and 18 positive Tier-2 cases. Absolute gaps were 3.89 percentage points for flagged share, 5.64 for recall, 5.47 for precision and 3.58 for false positive rate. Recall and precision exceed the proposed five-point review threshold. One additional Tier-2 hit alone moves recall by 5.56 points. Collect more outcomes before drawing conclusions.

**Limitations.** Imputation and clustering use the full population. Repeat customers can appear in both partitions. Test data informed the operating cutoff and routing choice. A future validation should separate time periods and check unseen customers. Policy search can confidently return the wrong section. The local demo has no authentication or durable session storage. Use fictional inputs only.

**Human oversight.** P12 requires a person to review high-risk orders before any rejection. The service provides recommendations and policy calculations only. It has no payment or rejection action. Escalate unclear citations and disputed credits to care staff.

## Monitoring and retraining

The local service checks complete windows of 100 successful calls per endpoint. Two consecutive breaches activate an alert in `/health`. The monitor resets on restart. Refund rates and tier recall require later labels and remain proposed offline checks.

| Signal | Trigger | Response |
|---|---|---|
| Refund rate | More than 2 percentage points from 10.6875% for two consecutive weeks | Check label delays, then retrain the risk model on mature orders |
| Delivery delay | 90th percentile shifts by over 10 minutes from 28 minutes for two windows | Audit ETA capture and refit risk features on the new period |
| Flag share | Absolute change above 8 points from 11.469% for two windows | Check the feature pipeline and retrain after confirming drift on mature outcomes |
| Ticket mix | Largest shift from training queue shares exceeds 8 percentage points for two windows | Label a fresh sample and retrain the router |
| Tier recall | Gap above 5 points with at least 100 positives per group | Test reweighting and compare group errors before release |
| Policy coverage | Any handbook edit or a new failure on the P01 and P02 checks | Rebuild the index and rerun the citation and refusal tests |

Promote a candidate only after a later hold-out confirms acceptable cost and group gaps. Retain the previous model and its matching feature schema for rollback.

## Versioning

This submission keeps source, prompts, tests, reports, small synthetic datasets, vectors and trained artefacts together on `main`. In a larger system Git would retain code, environment pins, evaluation reports, dataset manifests and model metadata. DVC would track immutable raw snapshots, derived tables, vectors and weights by content hash.

The same code run on changed orders can produce different medians, cluster assignments, folds and model parameters. Preserve the data revision, package versions, seeds, encoder revision and threshold with each model. Only load trusted joblib and PyTorch files.

## Responsible AI checklist

| Check | Status | Evidence or remaining gap |
|---|---|---|
| Data representativeness | Not met | Synthetic customers and templated English do not establish real-world coverage |
| Missing data and outliers handled | Met | `docs/data_audit.md` records the fills and 410 retained flags |
| Bias evaluated on all specified groups | Met | Both city tiers appear in `docs/modelling_report.md`. The gaps still need investigation |
| Stability under cross-validation | Met | Five-fold means, deviations and training gaps in `docs/modelling_report.md` |
| Explainability | Met | `docs/monitoring.md` reconstructs a score from model coefficients. `docs/modelling_report.md` compares forest importance measures |
| Privacy | Met | Synthetic records only, local inference and no customer data required |
| Human oversight for high-risk decisions | Met | Model card and P12 reserve rejection review for a person |
| Continuous monitoring | Met for local traffic | `docs/monitoring.md` shows the live checks and a replay. Outcome monitoring requires mature labels |

## Versions used

Windows · Python 3.13.5 · NumPy 2.5.5 · pandas 3.1.1 · scikit-learn 1.10.0 · XGBoost 3.4.1 · PyTorch 2.15.0+cpu · sentence-transformers 6.3.0 · FastAPI 0.168.1.

All imported third-party packages are pinned in `requirements.txt`. The encoder is `all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
