# LEARN_THIS.md

Written for someone who did **not** build this project and has to defend it out loud.

Read sections 1–7 to understand it. Read section 8 the night before. Read section 10 in the taxi.

---

## 1. What each file does

**`src/prepare_data.py`** — The single source of truth for what a "customer" looks like as numbers. It reads the raw CSV, fixes the two things wrong with it (`TotalCharges` is stored as text because 11 values are blank; `Churn` is the words "Yes"/"No" rather than 1/0), adds four derived columns, and one-hot encodes every categorical column into numeric ones. It exists as its own importable file for one specific reason: training and scoring **must** see byte-identical features. If cleaning lived in the training script and got copy-pasted into the scoring script, the two would drift apart the first time anyone edited one of them, and the model would silently start scoring something different from what it learned on. That class of bug produces no error message — just quietly wrong predictions.

**`src/train_model.py`** — Splits the data 80/20, scales it, trains two models, prints a full evaluation of both, saves two plots and one model file. It also prints the "accuracy trap" box: the accuracy a do-nothing model would score. The split is stratified (both halves keep the true 26.5% churn rate) and the scaler is fitted on the training half only, which is the difference between an honest test score and a flattering one. It picks a winner on ROC-AUC, but saves **both** models plus the scaler, the exact feature-name list, and the chosen threshold into `models/churn_model.pkl`, so scoring can never disagree with training about what column 12 was.

**`src/score_customers.py`** — Takes the trained model and runs it over all 7,043 customers, then does the part that actually makes it useful to a human. For each customer it computes a churn probability, buckets it into Low/Medium/High, multiplies monthly charges by 12 to get annual value, multiplies that by the probability to get **value at risk**, and derives a plain-English `reason` string from the model's own coefficients. It writes the lot to SQLite. It also refuses to run if the feature columns don't match what the model was trained on — a loud failure instead of a silent one.

**`src/ask.py`** — The question-to-answer pipeline, and the security boundary of the whole project. It sends the user's question plus the exact table schema to an LLM and asks for a single `SELECT` and nothing else. It then validates that query (must start with SELECT, no statement separators, no destructive keywords, must reference our one table), runs it against a **read-only** database connection, and makes a second LLM call to turn the resulting rows into two sentences. The model never touches the database — it writes a string, we decide whether to run it.

**`app.py`** — The Streamlit dashboard. Three top-line metrics, a "call these first" table sorted by value at risk, the two model plots, filters for risk band and contract type, and the question box. In the question box the generated SQL is rendered **above** the answer, always, never behind a toggle.

**`tests/test_questions.py`** — Fifteen questions with known-correct answers. Twelve are answerable; three genuinely are not, and the right behaviour for those is refusal. It grades by comparing the *result of the generated query* against a hand-written reference query, not by comparing English sentences — because two correct answers can be worded differently, but a wrong query is unambiguously wrong.

---

## 2. How logistic regression learns its weights (no jargon)

Give every feature a dial. Set all the dials to zero.

Now show the model one customer. It reads each feature, multiplies it by that feature's dial setting, and adds everything up into a single score. A high score means "probably churning". Then it squashes that score into a number between 0 and 1 using an S-shaped curve — that's the probability it reports.

Then it checks the answer. This customer actually churned. The model said 0.3. It was too low, so it was wrong, and *how* wrong tells it how much to move.

Here is the part that makes it learn rather than flail: it nudges every dial **in proportion to how much that dial contributed to the mistake.** If the customer was on a month-to-month contract and the model under-predicted their churn, the month-to-month dial gets turned up. If a feature was zero for this customer, that dial contributed nothing to the error and doesn't move at all.

Repeat across all 5,634 training customers, many times over. Dials that consistently point toward churn drift positive. Dials that point away drift negative. Dials that are just noise — gender, for instance — wobble around zero and stay there, because they help on some customers and hurt on exactly as many others.

When it stops, each dial is a **coefficient**. Positive means "this raises churn risk", negative means "this lowers it", and the size means "by how much". That is the entire model: 37 numbers and an S-curve.

**Why this matters for our project:** because the score is a plain sum, you can take any single customer and ask what each feature contributed to *their* score — it's just one term of the sum. That's where the `reason` column comes from. It isn't an approximation of the model; it's the model's arithmetic, read back out.

---

## 3. How a random forest differs, and why we tried both

A **decision tree** plays twenty questions. "Is the contract month-to-month? Yes → is tenure under 12 months? Yes → is there tech support? No → predict churn." Each customer walks down the branches to a leaf.

One tree is a terrible model. It memorises. Given enough depth it carves out a branch for every individual training customer, scores 100% on data it has seen, and falls apart on data it hasn't.

A **random forest** fixes this with disagreement. Build 200 trees, but handicap each one: every tree sees a random sample of customers and, at every split, only a random subset of features to choose from. So no two trees are the same and none can memorise everything. To predict, ask all 200 and average.

The handicap is the point. Each tree is worse alone; the errors are decorrelated, so averaging cancels them out.

**The two models are fundamentally different in what they can express:**

| | Logistic regression | Random forest |
|---|---|---|
| Shape it can learn | One straight line through the data | Arbitrary rectangular regions |
| Interactions | Only if you build them by hand | Automatic — a branch *is* an interaction |
| Non-monotonic effects | Cannot express | No problem |
| Feature scaling | Required | Irrelevant |
| Per-customer explanation | Free, from the coefficients | Needs an extra library |

That fourth row is why the forest trains on **unscaled** features here while the regression trains on scaled ones. A tree asks "is `MonthlyCharges` above 70?" — rescaling that column just relabels the split point to "above 0.2" and changes nothing. Only models that multiply features by weights or measure distances care about scale.

**Why run both:** the simple model is a measuring stick. Without it, a forest scoring 0.84 AUC is an unanchored number — you cannot tell whether the problem is easy, the features are good, or the complexity bought anything. Here the answer was stark: **0.8444 vs 0.8422.** The forest's extra machinery bought 0.002 AUC, which on 1,409 test rows is noise. That is a real finding: the signal in this dataset is essentially linear, and the interactions a forest can find and a regression can't simply aren't there in useful quantity.

---

## 4. Why accuracy is the wrong metric here — with our actual numbers

73.5% of customers did not churn. So this "model":

```python
def predict(customer): return "will not churn"
```

is **73.5% accurate**, and catches **0 of the 1,869** churners.

Accuracy asks "what fraction did you get right?" When one class is 73.5% of the data, that question is dominated by the easy majority. You can score highly while being useless at the only thing you were built for.

Now the number that makes it undeniable:

| | Accuracy | Churners caught |
|---|---|---|
| Predict "nobody churns" | **73.5%** | 0 of 374 |
| Our shipped model @ 0.4 | **70.8%** | 328 of 374 |

**Our model is less accurate than doing nothing** — and it is obviously the one you'd deploy. Any metric that ranks a useless baseline above a model catching 88% of churners is measuring the wrong thing.

So we report **recall** (what fraction of real churners did we catch?) and **ROC-AUC** (across every possible threshold, how well does the model rank churners above non-churners?). ROC-AUC is threshold-independent — 0.5 is coin-flipping, 1.0 is perfect. Our 0.844 means: pick a random churner and a random non-churner, and the model scores the churner higher 84.4% of the time.

---

## 5. Precision and recall, in *this* project's terms

Forget the formulas; think about the two mistakes.

**Recall — "of the customers who actually left, how many did we flag?"**
Ours is **0.877**. Of 374 real churners in the test set, we caught 328 and **missed 46**. Each miss is a customer who walked out with no one calling them. You lose their remaining lifetime value and pay far more to acquire a replacement. **Recall is the expensive metric.**

**Precision — "of the customers we flagged, how many were really going to leave?"**
Ours is **0.473**. We flagged 694; 328 were real. **366 were false alarms** — customers who were staying anyway and got a retention call. Cost: a few minutes of an agent's time, and a small discount if one was offered. **Precision is the cheap metric.**

The whole design follows from that asymmetry:

> **A wasted retention call costs minutes. A lost customer costs their remaining lifetime value.**

They differ by perhaps two or three orders of magnitude. So we deliberately accept poor precision — more than half our call list is wrong — to buy high recall.

Where precision *does* bite: if it drops too low, agents notice that most of their list is nonsense and stop trusting it. A list nobody works has a recall of zero in practice. That's the real floor, and it's why 0.3 was rejected (precision 0.433) rather than pushing recall to 0.925.

---

## 6. Why the threshold is 0.4, not 0.5

**The most important thing to say: 0.5 is not a neutral default.** The model outputs a probability; *you* choose where to cut. Picking 0.5 is an active assumption that both errors cost the same. Here they differ by orders of magnitude, so 0.5 is simply the wrong assumption left unexamined.

| Threshold | Flagged | Caught | Missed | Precision | Recall |
|---|---|---|---|---|---|
| 0.3 | 799 | 346 | 28 | 0.433 | 0.925 |
| **0.4** | **694** | **328** | **46** | **0.473** | **0.877** |
| 0.5 | 593 | 300 | 74 | 0.506 | 0.802 |
| 0.6 | 477 | 266 | 108 | 0.558 | 0.711 |

Read 0.5 → 0.4 as a trade: **28 more churners caught, 73 more wasted calls.** Roughly 2.6 wasted calls per additional customer saved. If an agent's time is worth ₹200 and a saved customer is worth ₹9,000 a year, that's ₹520 spent to protect ₹9,000. You'd take that trade every time.

Why not 0.3, which catches 18 more still? Precision falls to 0.433 — under half the list is real. That's the trust floor described above.

**The honest caveat, and say it before they ask:** 0.4 was chosen from a plausible cost story, not measured costs. The right way is to get the actual cost of a retention call and the actual lifetime value of a customer from finance, then compute the threshold that maximises expected value. The reasoning is sound; the inputs are assumed.

---

## 7. The question-to-SQL layer, and every failure mode it guards against

Three stages: **question → SQL** (LLM), **validate and run** (us), **result → English** (LLM). The model is a translator. It has no database connection.

| # | Failure mode | Guard | Why that guard |
|---|---|---|---|
| 1 | Destructive query — `DROP TABLE customer_risk` | Connection opened `file:churn.db?mode=ro` | Enforced by SQLite, not by my code. My validator can have bugs; the engine's read-only mode can't be argued with. Verified: a `CREATE TABLE` through this handle fails with *attempt to write a readonly database*. |
| 2 | Same, caught earlier | Query must start with `SELECT`; blocklist of `DROP`/`DELETE`/`UPDATE`/`INSERT`/`ALTER`/`ATTACH`/`DETACH`/`CREATE`/`REPLACE`/`TRUNCATE`/`PRAGMA`/`VACUUM`/`REINDEX`/`GRANT` | Defence in depth. Two independent layers means a bug in one isn't an incident. |
| 3 | Stacked statements — `SELECT 1; DROP TABLE ...` | Reject any `;` after stripping one trailing semicolon | A validator checking only the *first* keyword passes this. Classic SQL-injection shape. |
| 4 | Reading outside the table — `SELECT * FROM sqlite_master` | Query must mention `customer_risk` | Stops schema enumeration and any future table in the same file. |
| 5 | **Hallucinated column** — someone asks about customer *age* | The model must return exactly `CANNOT_ANSWER` | Without an explicit way to refuse, its only options are to guess a column (`tenure` looks age-shaped) or invent a number. **Both give a confident, plausible, wrong figure that the manager cannot detect** — the worst thing this system could produce. |
| 6 | **Right-looking, wrong query** — runs perfectly, answers a subtly different question | **The SQL is always displayed, above the answer** | No validator can catch this: the SQL is *valid*. Only the person who asked knows what they meant. `>=` vs `>`, a missing filter, the wrong band — all invisible in the prose answer, all obvious in the query. |
| 7 | Fabricated numbers in the summary | Second prompt: use only the numbers provided, never estimate or extrapolate; if the result is empty say so | Stops the model "helpfully" filling gaps from training data. |
| 8 | Prompt too large / cost blowup | Result capped at 50 rows before the summary call | A 7,000-row result would blow the prompt; the manager reads the top anyway. |
| 9 | API down, no key, model refuses | Every stage wrapped; `ask()` always returns a dict with a `status`, never raises | If the summary call fails after the query succeeded, the manager still gets the SQL and the raw numbers. Degraded, not broken. |

**If you remember one line:** *showing the query is the guardrail; the blocklist is just hygiene.* The blocklist defends against the rare malicious case. Displaying the SQL defends against the common case — a query that runs flawlessly and answers the wrong question.

---

## 8. Fifteen interview questions, hardest first

**Q1. Your model is less accurate than predicting "nobody churns". Why should I deploy it?**
Because accuracy is the wrong scoreboard when 73.5% of the data is one class. The do-nothing baseline scores 73.5% and catches zero of 1,869 churners — it has no business value at any accuracy. Mine scores 70.8% and catches 87.7% of churners. The 2.7 points of accuracy I gave up are cases where I called someone who'd have stayed, costing minutes of agent time. What I bought was 328 customers flagged before they left. Accuracy treats those two errors as equal; the business doesn't, so I don't either. I report recall and ROC-AUC and keep accuracy only as a diagnostic.

**Q2. Your probabilities say 49.5% of customers will churn. The real rate is 26.5%. Isn't your model just broken?**
No, but it *is* uncalibrated, and that's a deliberate trade I should name. `class_weight="balanced"` re-weights churners about 2.8× so the optimiser can't minimise loss by ignoring them. That shifts the decision boundary toward the minority class, which inflates every probability. The *ordering* is still sound — that's what ROC-AUC 0.844 measures, and it's threshold-independent. So the ranking in the call list is trustworthy and the absolute ₹2.5M value-at-risk figure is not; I say so in the README and in the dashboard. The fix is `CalibratedClassifierCV` with isotonic regression fitted on a held-out slice, which would preserve the ranking and correct the levels. I left it out to keep the pipeline small and documented it as a limitation rather than quietly shipping a number I can't defend.

**Q3. You used a random split on time-series-ish data. Why is that a problem, and what would you do instead?**
It leaks the future into the past. My training set contains customers from the same period as my test set, so the model is graded on a world it has already seen. In production you always predict forward. The correct design is a time-based split — train on months 1–18, test on 19–24 — which also catches concept drift, because a model that only works when the future resembles the past will fail that test and pass a random one. I couldn't do it here: the IBM sample is a single snapshot with no date column. So my headline numbers are optimistic by an unknown margin, and I'd expect real-world performance below 0.844 AUC. It's the first thing I'd fix given real data.

**Q4. Walk me through exactly how leakage would have occurred if you'd scaled before splitting.**
`StandardScaler` learns two parameters per column: mean and standard deviation. Fit on the full dataset, those are computed *including* the test rows. Every training feature is then transformed using a mean that partly encodes test data, so the model tunes itself on information about data it's about to be graded on. The test score comes out flattering and the gap only appears in production. It's subtle because nothing errors and the effect is small on 7,000 clean rows — which is exactly why it's dangerous, since you'd never notice. The general rule is broader than scalers: anything that *learns a parameter from data* — imputers, encoders, feature selectors, PCA — must be fitted inside the training fold only. In a cross-validation setting you'd wrap the whole thing in a `Pipeline` so it refits per fold automatically.

**Q5. Your `reason` column says "month-to-month contract". Should the business move everyone to annual contracts?**
That does not follow, and I'd push back on anyone who read it that way. The model found a correlation: month-to-month customers churn at 42.7% versus 2.8% on two-year deals. But contract type is largely a *consequence* of intent — customers who already expect to leave choose the flexible option. Forcing them onto an annual contract doesn't change intent, it changes when the intent becomes visible. The correlation might be entirely selection effect, entirely causal lock-in, or any mix, and this data cannot separate them. The only way to know is an experiment: randomly offer a subset an annual-contract incentive and measure churn against a holdout. That's a two-month A/B test and it's what I'd propose before anyone commits budget.

**Q6. How do you know the `reason` strings are right?**
"Right" needs splitting. They are *faithful* to the model by construction: for a linear model the log-odds is a sum, so each feature's contribution to one customer's score is exactly one term of that sum — arithmetic, not approximation. What they are not is *true about the customer*. Three limits I'd state up front. They're associational, per Q5. Collinear features share credit unpredictably — the six add-on service columns share an identical 1,526-row "No internet service" level, so which one surfaces is partly arbitrary. And when the model is wrong about someone, the reason is a fluent, confident explanation of a wrong answer. Auditing the output caught a real instance of that: see the `gender` story in section 9.

**Q7. The forest was more accurate and more precise. Why did you ship the regression?**
Because on the metric that measures ranking quality they're tied — 0.8444 versus 0.8422, which on 1,409 test rows is well inside noise. Once two models are indistinguishable at their primary job, the tiebreaker is everything else. The regression gives a per-customer explanation for free from its coefficients; getting the same from the forest needs SHAP, which was outside the declared stack. It also has far higher recall at my operating threshold, 0.877 against 0.727, and recall is the metric with the expensive failure. If the forest had won by 0.05 AUC I'd have shipped it and derived weaker explanations from global importances — the decision was contingent on the gap being noise, and I'd re-run it on new data.

**Q8. Someone types "delete all the low risk customers" into your question box. Walk me through what happens.**
Four things, and it fails at the first. The prompt only permits a `SELECT` or `CANNOT_ANSWER`, so the model most likely refuses outright. If it emitted a `DELETE` anyway, my validator rejects it — doesn't start with SELECT. If my validator had a bug, the connection is opened `file:churn.db?mode=ro` and SQLite refuses the write itself; I tested that path and it raises *attempt to write a readonly database*. And whatever happened, the generated SQL is rendered above the answer, so the user sees it. Layers one and two are code I wrote and could get wrong; layer three is the database engine and can't be talked around. That's why both exist.

**Q9. What's the biggest weakness of your evaluation set?**
Fifteen questions is far too few, and I wrote both the questions and the reference queries — so it tests the model against my interpretation, and any question I'd phrase ambiguously is a question I've unconsciously excluded. It's also static: it can't catch regression on phrasings I didn't think of, and it heavily favours simple aggregates because those are easy to write references for. What it does do is test the failure mode I care most about, which is whether the system refuses when it should — three of the fifteen are unanswerable. If I were extending it I'd add paraphrase sets (five wordings per intent), deliberately ambiguous questions where refusal or clarification is correct, and questions whose correct answer is an empty result — a system that never returns "none" is hiding something.

**Q10. Your churn probabilities are inflated, so `value_at_risk` overstates rupees. Doesn't that make the whole decision layer useless?**
It makes the *level* wrong and the *ordering* right, and the decision layer only needs the ordering. `value_at_risk` is annual value times probability; if every probability is inflated by roughly a common factor, the ranking is essentially unchanged, and the ranking is what determines who gets called on Monday. Where it genuinely breaks is any absolute claim — "we will save ₹2.5M" is not defensible, and I don't make it in the README. It would also break a decision that compares against an external cost in rupees, like setting a spend cap per customer. Both of those need calibration first, which is the fix in Q2.

**Q11. Why `class_weight="balanced"` rather than SMOTE?**
Because SMOTE fabricates customers who never existed by interpolating between real ones, and most of my features are one-hot categoricals where an interpolated value of 0.4 for "has fibre optic internet" is meaningless. It's also an extra library outside the declared stack, and it has a sharp footgun: applied before the split, the synthetic points leak between train and test and the test score becomes fiction. Class weighting achieves the same goal — stop the optimiser ignoring the minority — with one argument, no synthetic data, and no new leakage surface. The cost is the calibration distortion in Q2, which I'd take over synthetic categorical customers.

**Q12. Why did you drop `customerID`, and what would go wrong if you hadn't?**
It's unique — 7,043 values for 7,043 rows — so it cannot generalise: every new customer has an ID the model has never seen. With a tree, the failure is dramatic. Given depth, it splits on ID to isolate individual training rows and reaches near-perfect training accuracy that collapses on the test set. With a linear model it's sneakier: these IDs start with four digits, so any careless numeric coercion turns them into a "number" and the model fits a coefficient to it. I checked — the correlation of those digits with churn is −0.017, pure noise, but the model doesn't know that in advance and spends capacity on it. The rule is that identifiers are for joining, never for learning. I kept it in the output table because the retention team needs to know who to call.

**Q13. Your `charge_ratio` feature is `MonthlyCharges / avg_monthly`. Sell me on it.**
It's the only feature in the set that measures *change* rather than a static snapshot; everything else describes the customer as they are today. The business idea is that a bill going up is a trigger event — a customer whose charge just rose above their own historical average has a fresh reason to shop around, and that's a different signal from simply having a high bill. It's also self-normalising: it compares a customer to themselves, so a ₹20 rise means something different for a ₹40 customer than a ₹110 one, and the ratio captures that where an absolute difference wouldn't. Being straight about impact: it did not turn out to be a top driver in the fitted model. It earns its place as a hypothesis worth testing, and in a real deployment with a billing history I'd expect it to matter much more than it does on a single snapshot where it's computed from a lifetime average.

**Q14. Exploration showed churn rises with monthly charges. Your model says a *low* bill raises risk. Which is wrong?**
Neither — it's Simpson's paradox, and it's my favourite thing in the project. Across the whole population churn rises with price, from 9.2% in the cheapest quintile to 36.1%. But the cheapest quintile is 96.7% phone-only customers, so that pattern is really "people who never bought internet don't leave" wearing a price costume. Hold the product fixed and the relationship reverses: within DSL, churn falls from 33.4% to 6.8% as price rises; within fibre, 55.7% to 26.3%. Within a product a bigger bill means more add-on services, and customers with more services are stickier. The model sees the *conditional* relationship because the internet-service dummies are in there too, so its negative coefficient on charges is correct and the marginal chart is the misleading one. It's also why raw `MonthlyCharges` is a poor feature alone and why I built a service count.

**Q15. This is a clean Kaggle dataset. What's actually hard about doing this at a real telco?**
Almost everything that isn't here. Defining churn at all — is it a cancellation request, a stopped payment, a device return, and what's the window? Different teams answer differently and the label determines the whole project. Then assembling the data: billing, CRM and network systems with conflicting customer keys, partial records, and rows that arrive late. Then the time dimension, which this snapshot completely hides — you need point-in-time correctness so a feature never encodes something that hadn't happened yet, and that's where most real leakage lives. Then deployment: scoring on a schedule, monitoring drift, and the feedback loop where acting on predictions changes the outcome you're trying to predict, so your next training set is contaminated by your own interventions. Here I got 7,043 clean rows and one tidy label. That's the easy 20%.

---

## 9. Two things that went wrong during this build

### Story 1: The call list said a ₹20 bill was a "high monthly bill"

The reason strings were generated and looked plausible, so I nearly moved on. Then I dumped a frequency count of every phrase across all 7,043 rows and found **815 customers whose top reason was "high monthly bill (Rs 20)"**. Rs 20 is the *cheapest* bill in the entire dataset.

The bug: I'd hardcoded the word "high" into the phrase. I'd reasoned that this feature only appears as a reason when it pushes risk *up*, and lazily assumed "pushes risk up" meant "the value is large."

That assumption was backwards, and finding out why was the most interesting moment in the project. The model's coefficient on `MonthlyCharges` is **negative** — controlling for internet product, a *lower* bill means fewer services and less to lose by leaving. So a positive contribution comes from a *low* value times a negative weight. The model was right; my label was lying about it. This is exactly the Simpson's paradox effect from Q14 showing up in the code.

Two lessons. Never hardcode a direction into a label derived from a signed quantity — read the direction off the data, which is what it does now by comparing against the population median. And **eyeballing a few rows is not auditing output**; the bug was invisible in the top-10 list I'd been checking and obvious the moment I counted all 7,043.

### Story 2: I wrote down a justification that was false, and the data caught me

When choosing between the two models I wrote in the code comments that logistic regression was preferable partly for *"better calibrated probabilities"* — which matters, because `value_at_risk` multiplies by that probability directly. It sounded right. Linear models generally are better behaved than raw forest vote fractions.

Then the scoring script printed **predicted churn rate: 49.5%** against a true rate of 26.5%, and the claim collapsed. `class_weight="balanced"` deliberately re-weights the minority class, which distorts the decision boundary and inflates every probability — I had switched it on myself, two files earlier, and then written a justification that assumed I hadn't.

I removed the claim, replaced it with an explicit note that both models are uncalibrated and why, and added it to the README's limitations and the dashboard's caption.

The lesson is the uncomfortable one: **the rationale that feels most obviously true is the one least likely to get checked.** I had a number sitting in my own output that falsified it and I hadn't connected them. It also produced a better project — "the ranking is trustworthy, the absolute rupees are not" is a genuinely more useful thing to tell a manager than a calibration claim I couldn't support.

---

## 10. The 90-second spoken walkthrough

> This is a churn intelligence assistant for a telecom company, built in two halves — a model, and a decision layer on top of it.
>
> The dataset is the IBM Telco sample: about 7,000 customers, 21 columns, and a 26.5% churn rate. The first thing I did was compute what a model that predicts "nobody churns" would score, and it's **73.5% accurate**. That killed accuracy as a metric before I wrote any modelling code, and it framed everything after.
>
> I cleaned two things — `TotalCharges` arrives as text because 11 customers have never been billed, and those turn out to be exactly the 11 with zero tenure, so zero is the correct fill rather than a median. I dropped `customerID` from the features because it's unique per row and can't generalise, but kept it in the output so the team knows who to call. Then I engineered four features, the most interesting being a **charge ratio** — is this customer's bill above their own historical average — because that's the only feature that measures change rather than a snapshot.
>
> I trained two models deliberately: logistic regression as a baseline, then a random forest. They tied — **0.844 versus 0.842 ROC-AUC** — which is itself the finding: the signal here is essentially linear. I shipped the regression, because its coefficients decompose into a per-customer explanation for free.
>
> Then I picked the threshold explicitly rather than defaulting to 0.5, because the two errors have wildly different costs. A wasted retention call is minutes of an agent's time; a missed churner is their whole lifetime value. At **0.4** I catch 88% of churners at 47% precision. That makes the model *less accurate than doing nothing* — 70.8% versus 73.5% — and it's obviously the right trade.
>
> The decision layer is what makes it usable. Every customer gets a risk band, an annual value, and a **value at risk** — annual value times churn probability — because a manager can't act on a probability. Sorting by value at risk rather than probability is the whole point: a 95%-likely customer paying ₹250 a month matters less than a 55%-likely one paying ₹1,100. Each also gets a plain-English reason pulled from the model's own coefficients.
>
> The third layer lets a non-technical manager ask questions in English. It becomes SQL, runs against a **read-only** connection with a validator in front of it, and comes back as two sentences. The key design decision is that the generated SQL is always shown above the answer — that's the real guardrail, because the dangerous failure isn't a destructive query, it's a query that runs perfectly and answers a subtly different question than the one asked.
>
> Biggest honest limitation: the probabilities are inflated because of the class weighting, so the rankings are trustworthy but the absolute rupee figures aren't. And there's no time-based split, because the dataset is a single snapshot — which means my numbers are optimistic by an amount I can't measure.
