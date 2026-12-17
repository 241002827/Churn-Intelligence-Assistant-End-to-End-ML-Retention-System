# Churn Intelligence Assistant

Predicts which telecom customers are about to leave, ranks them by how much money is at stake, and lets a non-technical manager interrogate those predictions in plain English.

---

## The business problem

A telecom company loses roughly a quarter of its customer base. Winning a new customer costs far more than keeping an existing one, so the retention team wants to intervene *before* someone leaves — but they have 7,043 customers and a handful of agents.

Two questions have to be answered, and they are different questions:

1. **Who is likely to leave?** A modelling problem.
2. **Who should we actually call on Monday morning?** A prioritisation problem.

A list of churn probabilities answers the first and not the second. This project answers both, then adds a third layer so the manager doesn't need an analyst to query it.

---

## How to run it

```bash
pip install -r requirements.txt

# Put the Kaggle IBM Telco file at data/telco_churn.csv, then:
python src/train_model.py       # trains, evaluates, saves models/churn_model.pkl + images/
python src/score_customers.py   # scores all 7,043 customers -> churn.db
streamlit run app.py            # dashboard on http://localhost:8501
```

Parts 1 and 2 need no API key. For the question box (part 3):

```bash
cp .env.example .env            # add your GEMINI_API_KEY
python tests/test_questions.py  # runs the 15-question evaluation set
```

A free key comes from [Google AI Studio](https://aistudio.google.com/apikey).

**On the free tier, the per-day cap binds before the per-minute one.** The
per-minute limit (~10–15 requests) is what the pacing is for: the suite makes
~27 calls and spaces them 6 seconds apart, so a full run takes about three
minutes. But the free tier also caps *daily* requests per model, and on
`gemini-3.5-flash` that cap is **20 per day** — fewer than one run of the suite,
at any pacing. The default is therefore `gemini-3.5-flash-lite`, which is
Flash-class, free-tier, and has room for a full run plus a session on the
dashboard.

Two other Gemini quirks worth knowing, because both fail confusingly:

- **`gemini-2.5-flash` and `gemini-2.5-flash-lite` are retired for new keys.**
  They still appear in `models.list()` but return 404 on an actual request, so
  "it's in the list" is not evidence a model name works.
- **The thinking knob is generation-specific.** Gemini 3 takes `thinking_level`;
  Gemini 2.x took `thinking_budget`. Sending the wrong one is a 400, not a
  warning — `_generate` tries the current spelling and falls back rather than
  letting a config mismatch look like an outage.

Every API call retries with exponential backoff, honouring the server's own
`retryDelay` when a 429 `RESOURCE_EXHAUSTED` carries one. Only 429s and 5xxs are
retried; a bad key or a wrong model name fails immediately with the fix named.

---

## The finding that shaped everything: accuracy is a trap here

**73.5% of customers did not churn.** So a "model" that is one line of code —

```python
def predict(customer): return "will not churn"
```

— scores **73.5% accuracy** and catches **zero** of the 1,869 customers who left.

That single number invalidates accuracy as a success metric before any modelling begins. It gets worse, and this is the part worth sitting with:

| | Accuracy | Churners caught |
|---|---|---|
| Predict "nobody churns" | **73.5%** | 0 of 374 |
| This model, at threshold 0.4 | **70.8%** | 328 of 374 |

**The shipped model is less accurate than doing nothing.** It is also the only one of the two that is worth deploying. Any metric that ranks the do-nothing baseline above a model that catches 88% of churners is measuring the wrong thing — which is why this project reports recall and ROC-AUC as headline numbers and treats accuracy as a diagnostic.

---

## Results

Test set: 1,409 held-out customers (374 churners), stratified split, `random_state=42`.

| Model | ROC-AUC | Precision | Recall | Accuracy |
|---|---|---|---|---|
| **Logistic regression @ 0.4** (shipped) | **0.844** | 0.473 | **0.877** | 0.708 |
| Logistic regression @ 0.5 | 0.844 | 0.506 | 0.802 | 0.740 |
| Random forest @ 0.5 | 0.842 | 0.554 | 0.727 | 0.772 |
| Predict "nobody churns" | 0.500 | — | 0.000 | 0.735 |

**The forest is more accurate and more precise. It still didn't ship.** The two models are separated by 0.002 ROC-AUC — statistically indistinguishable on 1,409 rows — so the tiebreaker was interpretability: a logistic regression's signed coefficients decompose into a per-customer explanation for free, which is what makes the `reason` column possible without adding a library. Recall at the operating threshold is also far higher (0.877 vs 0.727).

### Threshold trade-off

| Threshold | Flagged | Churners caught | Churners missed | Precision | Recall |
|---|---|---|---|---|---|
| 0.3 | 799 | 346 | 28 | 0.433 | 0.925 |
| **0.4** | **694** | **328** | **46** | **0.473** | **0.877** |
| 0.5 | 593 | 300 | 74 | 0.506 | 0.802 |
| 0.6 | 477 | 266 | 108 | 0.558 | 0.711 |

**0.4 was chosen** because the two errors have wildly different costs. A false positive is a retention call to someone who would have stayed — a few minutes of an agent's time. A false negative is a customer who walks out unnoticed, taking their remaining lifetime value with them and requiring a much more expensive acquisition to replace. When the costs are asymmetric the threshold should be too. Moving 0.5 → 0.4 catches **28 more churners** at the price of 73 more wasted calls; at any sane ratio of call-cost to customer-value, that trade is strongly positive.

0.3 was rejected as the point where precision drops below 0.44 — more than half the call list becomes noise, and a list agents stop trusting is a list they stop working.

---

## Why the decision layer exists

A probability is not a decision. `0.71` tells a manager nothing about what to do next.

Each customer therefore also gets:

| Column | What it adds |
|---|---|
| `risk_band` | Low / Medium / High — a bucket you can staff against |
| `annual_value` | `MonthlyCharges × 12` — what they're worth if they stay |
| `value_at_risk` | `annual_value × churn_probability` — expected rupees lost |
| `reason` | e.g. *"tenure under 6 months, fibre optic internet, month-to-month contract"* |

**`value_at_risk` is the column that changes behaviour.** Ranking by probability alone puts a 95%-likely customer paying ₹250/month above a 55%-likely customer paying ₹1,100/month — but the second is worth nearly three times more in expectation. Sorting by probability optimises for *being right*; sorting by value at risk optimises for *money saved*, and only the second is the manager's actual job.

The `reason` string turns "call this person" into "call this person and offer them an annual contract." It comes from decomposing the logistic regression's log-odds: each feature's contribution to *this* customer's score is one term of a sum, so the top positive terms are literally why the model scored them the way it did.

---

## The conversational layer

A manager types *"how many high risk customers are on month-to-month contracts?"*. An LLM converts it to SQL against a schema it is shown verbatim; **we** run the query; a second call turns the rows into two sentences.

Guardrails, all of them enforced on our side:

- **The connection is opened read-only** (`file:churn.db?mode=ro`). SQLite itself rejects any write, regardless of what the model produced.
- **The query must start with `SELECT`**, must reference `customer_risk`, must contain no statement separator, and is rejected if it contains `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `ATTACH`, `DETACH`, `CREATE`, `REPLACE`, `TRUNCATE`, `PRAGMA`, `VACUUM`, `REINDEX` or `GRANT`.
- **The model can refuse.** If the schema can't support the question it must return exactly `CANNOT_ANSWER`. Without that escape hatch its only remaining options are to guess a column or invent a number — and a fabricated figure delivered confidently to a manager is the worst thing this system could produce.
- **The generated SQL is always displayed above the answer.** This is the real guardrail. The keyword blocklist stops malice; showing the query is what catches the far more likely failure — a query that runs perfectly and answers a subtly different question than the one asked. A manager who can see `WHERE risk_band = 'High'` can tell you whether that's what they meant. Hidden, it's an oracle; visible, it's a tool.

---

## Limitations — read this before believing any number above

- **The probabilities are inflated and are not literal likelihoods.** `class_weight="balanced"` deliberately re-weights churners ~2.8× to stop the model collapsing to the majority class. That fixes the class-imbalance problem and breaks calibration as a side effect: the model predicts a 49.5% churn rate against a true 26.5%. **Rankings are trustworthy; the absolute rupee total (₹2.5M) is not.** Fixing this properly needs `CalibratedClassifierCV` or an isotonic layer, which is not built here.
- **No time-based split.** Train and test are a random split of one snapshot, so the model has been graded on customers from the same period it learned from. Real deployment needs training on months 1–18 and testing on 19–24; a random split systematically overstates how well a model will do on next quarter's customers.
- **A single point-in-time snapshot.** There is no `churn_date`, so "did our intervention work?" is unanswerable — which is exactly why one of the 15 evaluation questions tests that the system *refuses* to answer it.
- **No drift monitoring.** Nothing detects the input distribution shifting away from training data. If the company launches a new plan, the model degrades silently and no alarm fires.
- **A clean public dataset.** 7,043 rows, no nulls, no duplicates, one tidy row per customer. Real telco data arrives across several systems with conflicting IDs, partial records, and disputed definitions of what "churn" even means. The hard 80% of a real version of this project is absent here.
- **Correlation, not causation.** "Month-to-month contract" is the strongest churn correlate. It does not follow that moving someone onto an annual contract prevents them leaving — that claim needs an experiment, not a model.
- **`reason` explains the model, not the customer.** When the model is wrong about someone, the reason string is a fluent, confident explanation of a wrong answer.

---

## Project structure

```
churn-assistant/
├── data/telco_churn.csv        # IBM sample, 7043 x 21 (not committed)
├── notebooks/01_exploration.ipynb  # diagnosis only, fixes nothing — where the
│                                   # Simpson's-paradox finding on price came from
├── src/prepare_data.py         # cleaning + feature engineering (single source of truth)
├── src/train_model.py          # split, scale, 2 models, evaluate, plot, save
├── src/score_customers.py      # score everyone, build reasons, write SQLite
├── src/ask.py                  # question -> SQL -> answer, plus all guardrails
├── app.py                      # Streamlit dashboard + question box
├── tests/test_questions.py     # 15-question evaluation set
├── models/churn_model.pkl      # both models, scaler, feature names, threshold
├── images/                     # confusion matrix + coefficient plot
├── churn.db                    # SQLite, table `customer_risk`
├── DECISIONS.md                # what I chose, what I rejected, why
└── LEARN_THIS.md               # everything needed to defend this out loud
```

**Stack:** pandas, scikit-learn, SQLite, Streamlit, matplotlib, and the Gemini API (`google-genai`, free tier, `gemini-3.5-flash-lite`) for part 3. No XGBoost, no MLflow, no Docker, no vector database.
