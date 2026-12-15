# Swiggy Care Copilot

**IIT Patna · AI & ML capstone**  /  Python 3.13  /  CPU  /  FastAPI  /  Synthetic data

> **Customer**  My order ORD000266 was very late.
>
> **Customer**  Will I get any compensation for it?
>
> **Care**  ORD000266 shows a delay of 104 minutes. The wallet credit is INR 100. It is added automatically within 24 hours. [P01]

## Overview

One order leads to three separate decisions. The ticket router assigns a queue. A risk model estimates whether the customer will request a refund. The handbook determines the credit.

For the conversation above, the agent remembers the order number, looks up a **30-minute promise** and a **134-minute delivery**, and applies P01. The weighted risk score of **0.991389** flags the order for review. Changing that score cannot change the INR 100 credit. The calculation appears in `docs/monitoring.md`.

| Population | Task | Evidence |
|---|---|---|
| 4,000 delivered orders · 1,048 customers | Prioritise proactive care | [Risk model](docs/modelling_report.md) |
| 900 tickets · 6 queues | Route incoming text | [Ticket classifiers](docs/text_report.md) |
| 12 policy sections | Quote a source or decline | [Policy retrieval](docs/rag_report.md) |
| 12 conversation turns · 8 scenarios | Verify memory and tool use | [Agent replay](docs/agent_report.md) |

This is an AI-assisted reference implementation built with OpenAI Codex from the supplied project brief and unchanged data generator. All reported experiments ran locally. The orders, tickets and policies are fictional.

## Results summary

### Refund risk · 800 test orders

**Class-weighted logistic regression** led seven candidates on mean five-fold training ROC AUC, **0.7807 ± 0.0255**. It uses minutes past the promised ETA, restaurant rating, a five-or-more-item indicator and three customer-segment indicators. Each refund request carries twice the training weight of a negative example.

| Cutoff | Test ROC AUC | Precision | Recall | F1 | False alarms | Missed refunds | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.8013 | 0.7222 | 0.3059 | 0.4298 | 10 | 59 | INR 7,230 |
| **0.20** | **0.8013** | **0.2489** | **0.6588** | **0.3613** | **169** | **29** | **INR 6,015** |

**What changed at 0.20?** The previous compact model scored 0.7930 ROC AUC and caught 34 of 85 requests. The new model catches **56 of 85**. That requires 225 checks instead of 91. Precision drops from 37.36% to 24.89%. At INR 120 per missed request and INR 15 per false alarm, 22 fewer misses and 112 more false alarms reduce estimated cost by **INR 960**. Actual savings depend on whether outreach prevents a refund.

**How strong is the evidence?** Training AUC was 0.7819, only 0.0012 above the cross-validation mean. Repeating the logistic search inside customer-disjoint folds gave a mean AUC of 0.7794 and pooled recall of 52.92%, up from 42.98% for the previous model. The test AUC has an approximate 95% bootstrap interval of 0.7514–0.8478. The point estimate clears 0.80 on this split. A new cohort is needed to establish whether it stays there. See `docs/risk_validation.md` for all 51 combinations and the separate validation results.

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

Complete sections keep each rule with its conditions. At a cosine cutoff of 0.20, the retriever refused **3/3** unrelated questions and **0/12** in-scope questions. It ranked the wrong section first for the wait-time and escalation questions. The responder quotes only the first source.

The agent adds handbook terms to queries about delivery delays and unresolved complaints. It cited the expected section for **12/12** questions and refused **3/3** unrelated questions. The two earlier failures informed those rules, so these results measure regression coverage on known questions. See [the agent replay](docs/agent_report.md) for the queries and follow-up checks.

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
| POST | `/predict-risk` | A cleaned order without the target | Class-weighted probability, score type, cutoff and review flag |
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
python -m src.fairness_audit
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
| A · Data | `src/generate_data.py`, `data.py`, `features.py` | [Data audit](docs/data_audit.md), [exploratory analysis](docs/eda_findings.md) |
| B · Risk | `src/segments.py`, `risk.py`, `risk_search.py`, `train.py`, `predict.py`, `fairness_audit.py` | [Modelling](docs/modelling_report.md), [validation](docs/risk_validation.md), [fairness audit](docs/fairness_audit.md), [registry](models/model_registry.md) |
| C · Language | `src/text.py`, `embeddings.py`, `train_text.py` | [Ticket classifiers](docs/text_report.md) |
| D · Retrieval | `src/rag.py`, `llm.py`, `evaluate_rag.py`, `prompts/system_prompt.md` | [Policy retrieval](docs/rag_report.md) |
| E · Conversations | `src/tools.py`, `memory.py`, `intents.py`, `agent.py`, `evaluate_agent.py` | [Agent replay](docs/agent_report.md) |
| F · Serving | `app.py`, `src/monitor.py`, `src/api_log.py`, `tests/test_copilot.py` | [API log](docs/api_log.md), [monitoring](docs/monitoring.md), [test run](docs/test_run.md) |

`data/raw/` holds the three generator outputs. `data/processed/` contains derived tables and the vector store. `models/` holds fitted artefacts. `notebooks/` is optional and empty.

## Model card

**Intended use.** Assist a human care team after delivery and before a possible complaint. The target is a refund **request**. Actual delivery duration is needed, so the model cannot score an order at checkout or decide refund eligibility.

**Population.** The generator produces 4,080 rows with 80 exact duplicates. Among 4,000 distinct orders, 427 requested a refund (10.675%). Orders span January through June 2026. The ticket templates and handbook are synthetic. Ticket-to-order assignments are random, so the agent uses explicit customer references.

**Performance.** Version 2 achieved ROC AUC 0.8013 and F1 0.3613 at 0.20. Average precision improved from 0.4812 to 0.4841. The Brier score worsened from 0.0731 to 0.0791. The API's `probability` is the positive-class probability under the training weights. Use it for triage only. It may overstate an individual order's chance of a refund.

**Fairness.** The test split contains 67 positive Metro cases and 18 positive Tier-2 cases. Absolute gaps were 13.92 percentage points for flagged share, 22.14 for recall, 2.55 for precision and 12.80 for false positive rate. Only precision falls within the proposed five-point tolerance. The recall gap widened from 5.64 points. One additional Tier-2 hit moves recall by 5.56 points. Investigate the difference on a larger sample before expanding outreach.

**Mitigation check.** In a separate five-fold check on training orders, each customer appeared in only one validation fold. Reweighting by city tier and outcome left the recall gap at 17.51 percentage points and raised estimated cost by INR 15. The saved model stayed unchanged. A separate check confirmed that all 3,200 training orders received the correct P01 credit calculation across both tiers. See the [fairness audit](docs/fairness_audit.md).

**Limitations.** Imputation and clustering use the full population. Repeat customers can appear in both partitions. Test data informed the operating cutoff and routing choice. A future validation should separate time periods and check unseen customers. Policy search can confidently return the wrong section. The local demo has no authentication or durable session storage. Use fictional inputs only.

**Human oversight.** P12 requires a person to review high-risk orders before any rejection. The service provides recommendations and policy calculations only. It has no payment or rejection action. Escalate unclear citations and disputed credits to care staff.

## Monitoring and retraining

The local service checks complete windows of 100 successful calls per endpoint. Two consecutive breaches activate an alert in `/health`. The monitor resets on restart. Refund rates and tier recall require later labels and remain proposed offline checks.

| Signal | Trigger | Response |
|---|---|---|
| Refund rate | More than 2 percentage points from 10.6875% for two consecutive weeks | Check label delays, then retrain the risk model on mature orders |
| Delivery delay | 90th percentile shifts by over 10 minutes from 28 minutes for two windows | Audit ETA capture and refit risk features on the new period |
| Flag share | Absolute change above 8 points from 27.500% for two windows | Check the feature pipeline and retrain after confirming drift on mature outcomes |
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
