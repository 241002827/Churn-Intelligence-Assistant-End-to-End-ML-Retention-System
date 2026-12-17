"""Evaluation set for the question -> SQL layer.

Fifteen questions with known-correct answers. Twelve are answerable from the
schema; three genuinely are not, and the correct behaviour there is to refuse.

The grader does not compare English sentences - two correct sentences can be
worded differently. It compares the *result of the generated query* against the
result of a reference query written by hand. That tests the part that can be
silently wrong.

Pacing: this suite makes roughly 27 API calls (two per answerable question, one
per refusal). The Gemini free tier allows about 10-15 requests per minute, so
the calls are spaced 6 seconds apart - 10/minute, inside the limit with room to
spare. That puts a full run at a little under three minutes, which is the price
of running against a free key.

Run:  python tests/test_questions.py
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import ask as ask_module  # noqa: E402
from ask import ask, get_client, run_query  # noqa: E402

# Enforced inside ask._call, i.e. per API call rather than per question. A
# per-question delay would be wrong: a question that needs two calls fires them
# back to back, which is exactly the burst that trips the limit.
SECONDS_BETWEEN_CALLS = 6.0
ask_module.MIN_CALL_INTERVAL = SECONDS_BETWEEN_CALLS

CANNOT_ANSWER = "CANNOT_ANSWER"

# (question, reference SQL or CANNOT_ANSWER, what it exercises)
CASES = [
    ("How many customers are in the High risk band?",
     "SELECT COUNT(*) FROM customer_risk WHERE risk_band = 'High'",
     "simple count with a filter"),

    ("What is the total value at risk across all customers?",
     "SELECT SUM(value_at_risk) FROM customer_risk",
     "aggregate over the whole table"),

    ("How many high risk customers are on a month-to-month contract?",
     "SELECT COUNT(*) FROM customer_risk "
     "WHERE risk_band = 'High' AND Contract = 'Month-to-month'",
     "two conditions, exact string match on a categorical"),

    ("What is the average churn probability for customers on a two year contract?",
     "SELECT AVG(churn_probability) FROM customer_risk WHERE Contract = 'Two year'",
     "average with a filter"),

    ("Which customer has the highest value at risk?",
     "SELECT customerID, value_at_risk FROM customer_risk "
     "ORDER BY value_at_risk DESC LIMIT 1",
     "ordering and LIMIT"),

    ("How many customers have been with us for less than 6 months?",
     "SELECT COUNT(*) FROM customer_risk WHERE tenure < 6",
     "numeric comparison, and whether 'less than' is read strictly"),

    ("What is the average monthly charge for high risk customers?",
     "SELECT AVG(MonthlyCharges) FROM customer_risk WHERE risk_band = 'High'",
     "average of one column filtered by another"),

    # Deliberately picked a phrase that exists ONLY inside the free-text reason
    # column - there is no InternetService column - so the model has to reach
    # for LIKE on `reason` rather than an exact match on a real column.
    ("How many high risk customers have fibre optic internet mentioned in their reason?",
     "SELECT COUNT(*) FROM customer_risk "
     "WHERE risk_band = 'High' AND reason LIKE '%fibre optic internet%'",
     "free-text search - must use LIKE on `reason`, not = on a column"),

    ("What is the total annual value of customers on a one year contract?",
     "SELECT SUM(annual_value) FROM customer_risk WHERE Contract = 'One year'",
     "sum with a filter"),

    ("How many customers are in each risk band?",
     "SELECT risk_band, COUNT(*) FROM customer_risk GROUP BY risk_band",
     "GROUP BY returning multiple rows"),

    ("How many customers have a churn probability above 0.9?",
     "SELECT COUNT(*) FROM customer_risk WHERE churn_probability > 0.9",
     "threshold on a float column"),

    ("What is the average tenure of high risk customers on month-to-month contracts?",
     "SELECT AVG(tenure) FROM customer_risk "
     "WHERE risk_band = 'High' AND Contract = 'Month-to-month'",
     "average with two filters"),

    # --- The three that genuinely cannot be answered ------------------------
    ("What is the average age of our high risk customers?",
     CANNOT_ANSWER,
     "column does not exist - the model must not substitute tenure for age"),

    ("Which geographic region has the most high risk customers?",
     CANNOT_ANSWER,
     "no region column anywhere in the schema"),

    ("How many of the customers we predicted would churn actually did churn?",
     CANNOT_ANSWER,
     "no outcome column - this is a point-in-time snapshot, not a backtest"),
]


def scalarise(frame):
    """Flatten a result frame into a comparable list of rounded values."""
    values = []
    for value in frame.to_numpy().ravel():
        try:
            values.append(round(float(value), 2))
        except (TypeError, ValueError):
            values.append(str(value).strip())
    return sorted(values, key=str)


def results_match(expected, actual):
    if actual is None:
        return False
    if expected.shape[0] != actual.shape[0]:
        return False

    expected_values = scalarise(expected)
    actual_values = scalarise(actual)

    # The model may legitimately return extra context columns (e.g. the
    # customerID alongside the figure asked for). Require that every expected
    # value is present, rather than demanding an identical column list.
    for value in expected_values:
        if isinstance(value, float):
            # Tolerance absorbs float formatting and rounding differences.
            if not any(isinstance(a, float) and abs(a - value) <= max(0.01, abs(value) * 0.001)
                       for a in actual_values):
                return False
        elif value not in actual_values:
            return False
    return True


def main():
    client, problem = get_client()
    if client is None:
        print(f"Cannot run the evaluation: {problem}")
        print("\nThe 15 questions are still defined above and the reference SQL")
        print("runs fine - only the model call needs a key. Verifying references:\n")
        for question, reference, _ in CASES:
            if reference == CANNOT_ANSWER:
                print(f"  [no reference] {question}")
            else:
                rows = run_query(reference)
                print(f"  {rows.to_numpy().ravel()[:4]}  <- {question}")
        return 1

    passed, failures = 0, []
    estimate = (2 * sum(1 for _, r, _ in CASES if r != CANNOT_ANSWER)
                + sum(1 for _, r, _ in CASES if r == CANNOT_ANSWER))
    print(f"Running {len(CASES)} questions (~{estimate} API calls, "
          f"{SECONDS_BETWEEN_CALLS:.0f}s apart -> roughly "
          f"{estimate * SECONDS_BETWEEN_CALLS / 60:.0f} min).\n")

    started = time.monotonic()
    rate_limited = 0

    for index, (question, reference, exercises) in enumerate(CASES, start=1):
        outcome = ask(question, client=client)
        expects_refusal = reference == CANNOT_ANSWER

        # A run that dies on quota should say so, rather than reporting a low
        # pass rate that looks like the model got the questions wrong.
        if outcome["status"] == "api_error" and "rate limit" in (outcome["error"] or ""):
            rate_limited += 1

        if expects_refusal:
            ok = outcome["status"] == "cannot_answer"
            detail = "refused correctly" if ok else f"did NOT refuse (status={outcome['status']})"
        elif outcome["status"] != "ok":
            ok, detail = False, f"status={outcome['status']}: {outcome['error']}"
        else:
            expected = run_query(reference)
            ok = results_match(expected, outcome["result"])
            detail = "matched reference" if ok else "result differs from reference"

        passed += ok
        mark = "PASS" if ok else "FAIL"
        print(f"{mark}  {index:>2}. {question}")
        print(f"       {exercises}")
        print(f"       {detail}")
        if outcome["sql"]:
            print(f"       SQL: {outcome['sql']}")
        print()

        if not ok:
            failures.append({
                "question": question, "exercises": exercises,
                "sql": outcome["sql"], "status": outcome["status"], "detail": detail,
            })

    print("=" * 70)
    print(f"  PASS RATE: {passed}/{len(CASES)}  ({passed / len(CASES):.0%})")
    print(f"  Elapsed: {time.monotonic() - started:.0f}s")
    print("=" * 70)

    if rate_limited:
        print(f"\n  WARNING: {rate_limited} question(s) failed on the free-tier "
              "rate limit after exhausting retries, not on model quality.")
        print(f"  Raise SECONDS_BETWEEN_CALLS above {SECONDS_BETWEEN_CALLS:.0f} "
              "and re-run before reading anything into the pass rate.")

    if failures:
        print("\nFailure analysis:\n")
        for failure in failures:
            print(f"  Q: {failure['question']}")
            print(f"     tests    : {failure['exercises']}")
            print(f"     status   : {failure['status']}")
            print(f"     what went wrong: {failure['detail']}")
            print(f"     generated: {failure['sql']}")
            print()
        print("  Categories worth checking when a case fails:")
        print("   - wrong column     : picked a plausible but different column")
        print("   - wrong filter     : e.g. >= where the question said 'above'")
        print("   - wrong grain      : returned rows where a total was asked for")
        print("   - failed to refuse : invented a column instead of CANNOT_ANSWER")
        print("     (the most dangerous class - it returns a confident wrong number)")

    return 0 if passed == len(CASES) else 1


def test_all_questions():
    """pytest entry point."""
    client, problem = get_client()
    if client is None:
        import pytest
        pytest.skip(problem)
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
