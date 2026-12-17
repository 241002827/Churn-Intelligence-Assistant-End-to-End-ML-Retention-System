# DECISIONS.md

Every meaningful choice in this project, in the order it was made.

The point is not to record *what* the code does — the code says that. The point is to record **what was rejected and why**, because that is the question an interviewer actually asks. If an entry has no "Rejected" line, it wasn't a decision; it was the first thing that came to mind.

---

## Part 1 — data and model

### 1. Environment: the existing Anaconda base install

- **Chose:** Python 3.13 from Anaconda, which already had pandas 2.2.3, scikit-learn 1.6.1, matplotlib 3.10.0 and streamlit 1.45.1. Only `google-genai` and `python-dotenv` had to be installed.
- **Rejected:** A fresh virtualenv with everything pip-installed.
- **Why:** The declared stack was already satisfied, so a new environment added setup risk for zero capability. The honest cost: a shared base env is not reproducible on another machine, which is why `requirements.txt` pins exact versions.

### 2. `TotalCharges`: coerce to numeric, fill the 11 blanks with 0

- **Chose:** `pd.to_numeric(errors="coerce")` then `.fillna(0.0)`.
- **Rejected:** Median fill (1397.47), mean fill (2283.30), filling with `MonthlyCharges`, and dropping the 11 rows.
- **Why:** The column arrives as text because 11 values are blank strings — and those 11 rows are *exactly* the 11 customers with `tenure == 0`. They are brand-new sign-ups who have not been through a billing cycle. **0 is correct because nothing has been billed yet, not because 0 is a safe default.** Median fill would hand a zero-month customer ₹1,397 of spending history, producing an internally contradictory record that any model with a tenure feature will find confusing. Dropping the rows was defensible (0.16% of data, all non-churners) but was rejected for a production reason: **you cannot drop rows at scoring time.** New customers with `tenure = 0` will arrive forever, so the pipeline needs a rule that works at inference — and that rule is exactly `TotalCharges = tenure × MonthlyCharges = 0`.
- **Worth knowing:** `TotalCharges` correlates 0.9996 with `tenure × MonthlyCharges`, so it is ~99.96% reconstructable from two columns already present. It was kept anyway because `avg_monthly` and `charge_ratio` are derived from it.

### 3. `customerID`: dropped from the feature set, kept in the output

- **Chose:** Drop it in `build_feature_matrix()`, keep it on the scored table.
- **Rejected:** Label-encoding it; hashing it into buckets; keeping it "just in case".
- **Why:** Three separate reasons. (a) It is perfectly unique — 7,043 values across 7,043 rows — so it has no statistical relationship with anything and cannot generalise to a customer the model has never seen. (b) A deep tree would happily split on it to isolate individual training rows and reach perfect training accuracy: textbook overfitting. (c) These IDs start with four digits, so any careless numeric coercion turns them into a "number" a linear model will fit a coefficient to. **Identifiers are for joining, never for learning.** It stays in the output table because the retention team needs to know *who* to call.

### 4. Tenure buckets on business boundaries, not quantiles

- **Chose:** `0-6m, 6-12m, 1-2y, 2-4y, 4y+`.
- **Rejected:** Equal-frequency quantile bins; leaving tenure purely continuous.
- **Why:** "Survived onboarding" is a real retention concept and a quantile edge at, say, month 9 would cut straight through it. The measured churn rate falls monotonically across these buckets — 52.9% → 35.9% → 28.7% → 20.4% → 9.5% — so the boundaries track something real. Raw `tenure` is kept alongside the buckets: the buckets let a *linear* model express a curve it otherwise couldn't.

### 5. `avg_monthly` = TotalCharges / tenure

- **Business reason:** What this customer has actually paid per month across their whole life, as opposed to what they pay right now. It separates a long-term customer on a legacy cheap plan from a new customer on the same headline price.
- **Guard:** `tenure == 0` would divide by zero. Those customers fall back to `MonthlyCharges`, because with no history their current bill is the only estimate of a typical month available.

### 6. `charge_ratio` = MonthlyCharges / avg_monthly

- **Business reason:** **Is their bill going up?** A ratio above 1 means this month costs more than their historical norm — and a bill that just rose is the classic trigger for a customer to go price-shopping. This is the only feature in the set that captures *change over time* rather than a static snapshot; everything else describes the customer as they are today.
- **Guard:** `avg_monthly` of 0 falls back to a ratio of 1.0 (i.e. "no change").

### 7. `num_services` = count of the six add-on services

- **Business reason:** How embedded is this customer in the product? Each extra service is another thing to cancel, re-purchase and re-configure elsewhere. Switching cost is the most direct lever a telco has on churn, and a raw count measures it in one number.
- **Also:** exploration found the six service columns share an identical 1,526-row `"No internet service"` level — the same people, six times over. A count collapses that redundancy into one honest number instead of six collinear ones.

### 8. One-hot encoding with `drop_first=True`

- **Chose:** `pd.get_dummies(..., drop_first=True)`, and an explicit `feature_source` map from every dummy column back to its original column.
- **Rejected:** Keeping all k levels; ordinal/label encoding of categoricals.
- **Why:** With all k levels present, any one is a perfect linear combination of the others (the dummy-variable trap), which makes logistic-regression coefficients unstable and arbitrary. Label encoding was rejected because it invents an ordering — it would tell the model that `Two year > One year > Month-to-month` as *numbers*, which is meaningless. The `feature_source` map exists because step 10 has to report `Contract_Two year` to a manager as their actual contract, not as the name of a dummy variable.

### 9. Stratified train/test split

- **Chose:** `train_test_split(test_size=0.2, random_state=42, stratify=y)`.
- **Rejected:** An unstratified random split; a time-based split.
- **Why:** With 26.5% positives, an unstratified split can hand the test set a noticeably different churn rate purely by chance, and every metric measured on it would then be biased by that alone — you could not tell a model improvement from a lucky split. Stratify held both halves at exactly 26.5%. **A time-based split would have been better and is not possible here** — the dataset is a single snapshot with no date column. This is listed as a limitation in the README because a random split systematically overstates real-world performance.

### 10. `StandardScaler` fitted on training data only

- **Chose:** `fit_transform` on train, `transform` on test.
- **Rejected:** `fit_transform` on the full dataset before splitting (the common shortcut).
- **Why:** The scaler learns a mean and standard deviation. Fitting it on everything means those statistics are computed *including the test rows*, so information about data the model is about to be graded on leaks into the features it trains with. The test score then flatters the model and the gap only shows up in production. The rule generalises: **anything that learns a parameter from data — scalers, imputers, encoders, feature selectors — must be fitted inside the training fold only.**

### 11. `class_weight="balanced"` rather than SMOTE

- **Chose:** `class_weight="balanced"` on both models.
- **Rejected:** SMOTE / random oversampling; undersampling the majority; doing nothing.
- **Why:** Doing nothing means the optimiser minimises total error, which it can do by leaning toward the 73.5% majority — the accuracy trap expressed as a loss function. `class_weight="balanced"` fixes that by re-weighting the loss so each churner counts ~2.8× a stayer. SMOTE was rejected on three grounds: it needs an extra library (out of the declared stack), it synthesises customers who never existed by interpolating between real ones — which is dubious when most features are one-hot categoricals where a value of 0.4 is meaningless — and it must be applied inside the training fold only or it leaks. Class weighting achieves the same goal with one argument and no new failure modes.
- **Accepted cost:** it distorts the decision boundary toward the minority class, so predicted probabilities are inflated (see entry 14).

### 12. Logistic regression as the deliberate baseline

- **Chose:** Fit the linear model first, then the forest.
- **Rejected:** Starting with the forest because it's "better".
- **Why:** A baseline is a measuring stick, not a formality. Without one, a random forest scoring 0.84 AUC is an unanchored number — you cannot tell whether the problem is hard, whether the features are good, or whether the complexity bought anything. Here the baseline earned its keep spectacularly: it *matched* the forest, which is itself the finding. Logistic regression also trains in under a second, has no hyperparameters worth tuning, and its coefficients are directly readable — so if it had been catastrophically bad, that would have pointed at the data rather than the model.

### 13. Shipped the logistic regression despite the forest being more accurate

- **Chose:** Logistic regression (ROC-AUC 0.8444) over random forest (0.8422).
- **Rejected:** The forest, despite better accuracy (0.772 vs 0.708) and better precision (0.554 vs 0.473).
- **Why:** 0.002 AUC on 1,409 test rows is noise, not a difference — the models are statistically indistinguishable at ranking. Given a tie, the tiebreaker is what the model can do *besides* score: a logistic regression's signed coefficients decompose into a per-customer explanation for free, which is what makes the `reason` column possible without SHAP or LIME (both outside the declared stack). Recall at the operating threshold is also much higher (0.877 vs 0.727), which is the metric that matters here. **If the forest had won by 0.05 AUC this decision would have gone the other way** and the reasons would have come from global feature importances with all the caveats that implies.

### 14. Not claiming the probabilities are calibrated

- **Chose:** Treat the model output as a *ranking score*, and say so explicitly in the README, the dashboard, and the code comments.
- **Rejected:** An earlier draft that justified choosing logistic regression partly on "better calibrated probabilities".
- **Why:** That claim was wrong and the data proved it. `class_weight="balanced"` deliberately shifts the decision boundary toward the minority class, so the model predicts a **49.5%** churn rate against a true **26.5%**. The ordering of customers is trustworthy; the absolute numbers are not, which means `value_at_risk` overstates rupees in absolute terms while still ranking correctly. Fixing it properly needs `CalibratedClassifierCV`, which is in scikit-learn but was left out to keep the pipeline small — so it is documented as a limitation rather than hidden.

### 15. Operating threshold 0.4

- **Chose:** 0.4 — precision 0.473, recall 0.877.
- **Rejected:** 0.5 (the default), 0.3, 0.6.
- **Why:** The default 0.5 is not a neutral choice, it is an unexamined assumption that a false positive and a false negative cost the same. Here they do not, by orders of magnitude: a false positive is a retention call to someone who'd have stayed (minutes of an agent's time); a false negative is a customer lost silently, costing their remaining lifetime value plus the much larger cost of acquiring a replacement. When costs are asymmetric the threshold must be too. Moving 0.5 → 0.4 catches **28 more churners for 73 more wasted calls** — positive at any sane cost ratio. 0.3 was rejected because precision falls to 0.433: more than half the list becomes noise, and agents stop trusting a list that's mostly wrong. 0.6 was rejected as strictly worse than 0.5 for this use case — it trades 34 real churners for a precision gain of 0.05.

---

## Part 2 — decision layer

### 16. Risk bands at 0.3 / 0.6

- **Chose:** Low `< 0.3`, Medium `0.3–0.6`, High `> 0.6`.
- **Rejected:** Terciles (equal-sized bands); bands aligned to the 0.4 operating threshold.
- **Why:** Bands exist to be staffed against, so they should reflect intervention intensity, not equal group sizes — terciles would force exactly a third of the book into "High" regardless of actual risk. The bands are deliberately *not* the same as the 0.4 threshold: the threshold is the model's operating point for measuring recall, while the bands are a communication device for humans. Conflating them would mean re-drawing the whole dashboard every time the threshold is re-tuned.

### 17. `value_at_risk` = annual_value × churn_probability, as the sort key

- **Chose:** Rank the call list by expected rupees lost.
- **Rejected:** Ranking by `churn_probability`; ranking by `annual_value`.
- **Why:** Probability alone puts a 95%-likely customer paying ₹250/month above a 55%-likely customer paying ₹1,100/month — but the second is worth nearly three times more in expectation. Annual value alone ranks by size and ignores risk entirely, sending agents to call the biggest accounts whether or not they're going anywhere. The product is the expected-value calculation a finance director would do unprompted, and it is the only one of the three a manager can defend in a budget meeting. **Sorting by probability optimises for being right; sorting by value at risk optimises for money saved.**

### 18. Reasons from per-customer log-odds contributions

- **Chose:** `coefficient_j × scaled_value_j` per feature, summed per source column, top 3 positive drivers.
- **Rejected:** Global feature importances applied to every customer identically; SHAP; a hand-written rule list.
- **Why:** Global importances would give all 7,043 customers the *same* explanation, which is not an explanation. SHAP is the right tool and is out of the declared stack. A hand-written rule list ("if month-to-month AND tenure<6 then...") would be honest but would explain *my rules*, not the model's behaviour — and could silently diverge from what the model actually does. For a linear model the log-odds is literally a sum, so each feature's contribution to *this* customer's score is exactly one term of it. That is not an approximation; it's arithmetic.
- **Limitations, stated up front:** it's association not causation; collinear features share credit unpredictably (which of the six overlapping service columns surfaces is partly arbitrary); and it explains the model, not the customer — when the model is wrong, the reason is a confident explanation of a wrong answer.

### 19. A 15% relative floor on reason drivers

- **Chose:** Drop any driver contributing less than 15% of that customer's strongest driver, even if it leaves fewer than three reasons.
- **Rejected:** Always showing exactly three drivers.
- **Why:** Found by auditing the output, not by reasoning ahead of time. Padding to three regardless of signal surfaced `gender` as a "reason" for 128 customers — and exploration had already established that gender separates churners by 0.7 percentage points, i.e. not at all. It was acting as a negative control and it fired. **Putting noise in front of a manager is worse than admitting there is no dominant driver**, because it teaches them the reasons are decorative.

### 20. SQLite over a CSV or a real database

- **Chose:** A single-file SQLite database, table `customer_risk`.
- **Rejected:** Writing a CSV; standing up Postgres.
- **Why:** Part 3 needs to run *generated* SQL, which requires a real SQL engine — that rules out CSV immediately. Postgres would mean a server, credentials, and a Docker dependency for a 7,043-row table. SQLite is in the Python standard library, is a single portable file, and — critically — supports the `file:...?mode=ro` URI that makes the read-only guardrail enforceable by the engine rather than by my code.

---

## Part 3 — conversational layer

### 21. Read-only database connection

- **Chose:** `sqlite3.connect("file:churn.db?mode=ro", uri=True)`.
- **Rejected:** A normal connection plus keyword validation alone.
- **Why:** Validation is code I wrote, so it can have bugs; `mode=ro` is enforced by SQLite itself and cannot be talked around by any string the model produces. Both are implemented, deliberately: **defence in depth means a bug in one layer is not an incident.** Verified by attempting a `CREATE TABLE` through the read-only handle and confirming SQLite rejects it with `attempt to write a readonly database`.

### 22. The `CANNOT_ANSWER` escape hatch

- **Chose:** Instruct the model to return exactly `CANNOT_ANSWER` when the schema can't support a question, and handle that as a first-class outcome.
- **Rejected:** Letting the model do its best; catching bad queries only when they error.
- **Why:** Without an explicit way to refuse, a model asked "what's the average age of our high-risk customers?" has only two options left: guess a column (`tenure` looks age-shaped) or fabricate a number. **Both produce a confident, plausible, wrong figure — the single worst output this system could generate**, because a manager has no way to detect it and will act on it. Relying on query errors doesn't help either: `SELECT AVG(tenure) ... ` runs perfectly and returns a number that is simply not the answer. Making refusal an explicit token turns "I don't know" into a testable outcome, which is why 3 of the 15 evaluation questions test exactly that.

### 23. Always displaying the generated SQL, above the answer

- **Chose:** SQL first, then the raw result table, then the prose answer.
- **Rejected:** Hiding the SQL behind a "show details" toggle; showing it below the answer.
- **Why:** **Showing the query is the guardrail, not decoration.** The keyword blocklist defends against a destructive query, which is the rare failure. The common failure is a query that runs flawlessly and answers a subtly different question — `>=` where the manager meant `>`, `risk_band='High'` where they meant "above the threshold", a missing filter. No validator can catch that, because the SQL is *valid*; only the person who asked knows what they meant. Putting it above the answer makes reading it the default rather than an extra click, and it changes the tool's epistemic status: hidden, it's an oracle you must trust; visible, it's a tool you can check.

### 24. Grading the evaluation set on query results, not on wording

- **Chose:** Compare the result of the generated query against the result of a hand-written reference query.
- **Rejected:** String-matching the English answer; having an LLM grade the answer.
- **Why:** Two correct answers can be worded completely differently, so string matching would flag correct answers as failures and be useless as a signal. LLM-as-judge introduces a second model whose errors are correlated with the first one's. The generated *query* is the artefact that can be silently and consequentially wrong, so that is what gets graded — with a numeric tolerance so float formatting doesn't cause spurious failures, and allowing extra context columns so returning `customerID` alongside a figure isn't penalised.

### 25. Thinking turned down, `temperature=0`, on the API calls

- **Chose:** `thinking_config=ThinkingConfig(thinking_level="low")`, `temperature=0.0`, `max_output_tokens=1024`, with a fallback chain to `thinking_budget=0` and then to no thinking config at all.
- **Rejected:** Default thinking; a non-zero temperature; passing one thinking parameter and assuming it works.
- **Why:** Translating one sentence into one `SELECT` does not benefit from deep reasoning, and thinking is on by default. It is also not free in the way it looks: thinking tokens are drawn from `max_output_tokens`, so a long think can consume the entire allowance and return **empty text** — a failure that surfaces as "the model returned an empty query" and sends you debugging the prompt instead of the config.
- **The fallback chain is not defensive padding.** The parameter is generation-specific: Gemini 3 takes `thinking_level`, Gemini 2.x took `thinking_budget`, and sending the wrong one returns `400 INVALID_ARGUMENT` with the message "Request contains an invalid argument" — which names neither the parameter nor the model. Since `CHURN_ASSISTANT_MODEL` lets you swap models, a hard-coded knob would mean a model swap fails with an error that reads like an outage. Trying the current spelling first and degrading turns a config mismatch into one wasted call instead of a dead end.

### 26. Gemini free tier: Flash-Lite, because the daily cap binds before the per-minute one

- **Chose:** `google-genai` against `gemini-3.5-flash-lite`, with exponential backoff on every call and a 6-second pacing gate in the evaluation suite.
- **Rejected:** The deprecated `google-generativeai` package; `gemini-2.5-flash`; `gemini-3.5-flash`; a Pro model; the `gemini-flash-latest` alias; retrying every error.
- **Why:** The obvious reading of "free tier" is the per-minute limit, and that is the one the 6-second gate addresses — the suite fires ~27 calls and would otherwise trip it within seconds. **But the binding constraint turned out to be the daily cap.** `gemini-3.5-flash` allows **20 requests per day** on a free key; the evaluation suite needs ~27, so it cannot complete on that model at any pacing, on any day. Flash-Lite is the same class, same free tier, and has headroom for a full run plus a working session on the dashboard. This is the kind of limit you only find by hitting it: `models.list()` shows the model, a single call succeeds, and the failure appears 20 calls later as a 429 that looks like a rate limit rather than a wall.
- **Two failure modes worth naming**, both of which cost real debugging time here:
  - **Retired models still list.** `gemini-2.5-flash` and `gemini-2.5-flash-lite` appear in `models.list()` but return 404 on `generate_content` with "no longer available to new users". Presence in the model list is not evidence a name is usable.
  - **`gemini-2.0-flash` reports a free-tier limit of literally 0** — available to the API, unusable without billing.
- **Pinned, not `gemini-flash-latest`:** for the same reason `requirements.txt` pins versions. The evaluation set's pass rate is only a claim about this project if the model behind it cannot change under you between runs.
- **Only 429 and 5xx are retried.** A 401 (bad key) or 404 (wrong model) is permanent, and retrying it five times with backoff spends a minute of the user's life arriving at the same error — so those raise immediately with the actual fix named. When a 429 carries `RetryInfo.retryDelay`, that is honoured over our own guess: the server is the only party that knows when the window resets.

### 26. Gemini free tier, and treating 429 as routine rather than exceptional

- **Chose:** The `google-genai` SDK against `gemini-2.5-flash`, with exponential backoff on every call and a 6-second pacing gate in the evaluation suite.
- **Rejected:** The deprecated `google-generativeai` package; a Pro model; retrying every error; letting the SDK's own retries handle it.
- **Why:** Three things follow from the free tier's ~10–15 requests per minute. First, **Flash, not Pro** — Pro is not on the free tier at all, so choosing it makes the project un-runnable for anyone cloning it without a billing account. Second, **a 429 means "wait", not "broken"** — the evaluation suite fires ~27 calls and would otherwise trip the limit within seconds, so backoff is not defensive polish here, it is the difference between the suite running and not. When a 429 carries a `RetryInfo.retryDelay`, that is honoured over our own guess: the server is the only party that knows when the window resets. Third, **pacing and backoff solve different halves** — backoff cleans up after a rate limit, the 6-second gate avoids provoking one, and the gate is per *API call* rather than per question because a question fires two calls back to back and that burst is exactly what trips the limit.
- **The distinction that matters:** only 429 and 5xx are retried. A 401 (bad key) or 404 (wrong model name) is permanent, and retrying it five times with backoff just spends a minute of the user's life arriving at the same error — so those raise immediately, with a message naming the actual fix.
