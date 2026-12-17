"""Score every customer, attach a plain-English reason, write to SQLite.

This is the layer that turns a model output into something a retention manager
can act on. A probability of 0.71 tells them nothing about what to do; a name,
a rupee figure, and three reasons tells them who to call and what to say.

Run:  python src/score_customers.py
"""

import sqlite3

import joblib
import numpy as np
import pandas as pd

from prepare_data import ROOT, prepare

MODEL_PATH = ROOT / "models" / "churn_model.pkl"
DB_PATH = ROOT / "churn.db"
TABLE_NAME = "customer_risk"

# Two engineered columns restate something an existing column already says.
# Merging them stops a reason reading "short tenure, tenure under 6 months".
REASON_MERGE = {
    "tenure_bucket": "tenure",
    "avg_monthly": "MonthlyCharges",
}

# Levels that carry no information of their own - "No internet service" in the
# add-on columns is just InternetService == "No" restated six times, which is
# exactly the collinearity the exploration notebook uncovered.
REDUNDANT_LEVELS = {"No internet service", "No phone service"}


def risk_band(probability):
    """Three buckets a manager can staff against."""
    if probability > 0.6:
        return "High"
    if probability >= 0.3:
        return "Medium"
    return "Low"


def describe(source_column, row, medians):
    """Turn one raw column value into a phrase a manager would recognise.

    `medians` holds population medians so numeric phrases can say which side of
    typical the customer sits on. Getting this wrong is easy and embarrassing:
    a customer paying Rs 20/month is the cheapest in the book, and calling that
    a "high monthly bill" would put an obvious falsehood in front of a manager.

    Returns None when the value isn't worth saying out loud.
    """
    value = row.get(source_column)

    if source_column == "Contract":
        return f"{str(value).lower()} contract"

    if source_column == "InternetService":
        return {"Fiber optic": "fibre optic internet",
                "DSL": "DSL internet",
                "No": "no internet service"}.get(value)

    if source_column == "PaymentMethod":
        return {"Electronic check": "pays by electronic check",
                "Mailed check": "pays by mailed check",
                "Bank transfer (automatic)": "pays by automatic bank transfer",
                "Credit card (automatic)": "pays by automatic credit card"}.get(value)

    if source_column in {"OnlineSecurity", "OnlineBackup", "DeviceProtection",
                         "TechSupport", "StreamingTV", "StreamingMovies"}:
        if value in REDUNDANT_LEVELS:
            return None
        label = {"OnlineSecurity": "online security",
                 "OnlineBackup": "online backup",
                 "DeviceProtection": "device protection",
                 "TechSupport": "tech support",
                 "StreamingTV": "streaming TV",
                 "StreamingMovies": "streaming movies"}[source_column]
        return f"no {label}" if value == "No" else f"has {label}"

    if source_column == "PaperlessBilling":
        return "paperless billing" if value == "Yes" else "paper billing"

    if source_column == "SeniorCitizen":
        return "senior citizen" if value == 1 else None

    if source_column == "Partner":
        return "no partner" if value == "No" else "has a partner"

    if source_column == "Dependents":
        return "no dependents" if value == "No" else "has dependents"

    if source_column == "PhoneService":
        return "no phone service" if value == "No" else None

    if source_column == "MultipleLines":
        if value in REDUNDANT_LEVELS:
            return None
        return "multiple phone lines" if value == "Yes" else "single phone line"

    if source_column == "gender":
        # Exploration showed gender separates churners by 0.7 points, i.e. not
        # at all. If it ever surfaces as a top driver, the pipeline is broken -
        # so it is left visible rather than suppressed.
        return f"gender {value}"

    if source_column == "tenure":
        months = int(row["tenure"])
        if months < 6:
            return "tenure under 6 months"
        if months < 12:
            return "tenure under a year"
        return f"tenure {months} months"

    if source_column == "MonthlyCharges":
        # Direction matters. Once internet product is held constant the model
        # learns that a LOWER bill raises churn risk - fewer services means
        # less to lose by leaving. That is the Simpson's-paradox effect the
        # exploration notebook found, so both directions are legitimate here.
        charge = row["MonthlyCharges"]
        side = "high" if charge >= medians["MonthlyCharges"] else "low"
        return f"{side} monthly bill (Rs {charge:.0f})"

    if source_column == "TotalCharges":
        total = row["TotalCharges"]
        side = "high" if total >= medians["TotalCharges"] else "low"
        return f"{side} lifetime spend (Rs {total:,.0f})"

    if source_column == "charge_ratio":
        ratio = row["charge_ratio"]
        if ratio > 1.02:
            return "bill has risen above their usual average"
        if ratio < 0.98:
            return "bill has fallen below their usual average"
        return None

    if source_column == "num_services":
        count = int(row["num_services"])
        if count == 0:
            return "no add-on services"
        return f"only {count} add-on service{'s' if count != 1 else ''}"

    return None


def build_reasons(df, contributions, feature_source, medians, top_n=3,
                  relative_floor=0.15):
    """Per-customer top drivers, derived from the logistic regression.

    How it works: for a linear model the log-odds is a plain sum,
        log-odds = intercept + sum_j (coefficient_j * scaled_value_j)
    so each feature's contribution to *this* customer's score is exactly one
    term of that sum. Positive terms pushed them toward churn. We total the
    terms belonging to each original column, rank them, and describe the top
    three using the customer's real values.

    Limitations, stated plainly because an interviewer will ask:
      - This is association, not causation. "Month-to-month contract" is the
        strongest correlate of churn; switching someone to an annual contract
        does not causally stop them leaving.
      - Correlated features share credit unpredictably. The six add-on service
        columns overlap heavily, so which one surfaces is partly arbitrary.
      - It explains the model, not the customer. If the model is wrong about
        someone, the reason is a confident explanation of a wrong answer.

    `relative_floor` drops any driver contributing less than 15% of the
    customer's strongest driver. Without it the list is padded to three
    entries no matter what, and for customers with no real signal that meant
    surfacing `gender` - which exploration showed separates churners by 0.7
    percentage points, i.e. not at all. Padding a call list with noise is worse
    than admitting there is no dominant driver.
    """
    reasons = []
    for position in range(len(df)):
        row = df.iloc[position]
        per_column = {}
        for feature_index, feature_name in enumerate(contributions.columns):
            source = feature_source.get(feature_name, feature_name)
            source = REASON_MERGE.get(source, source)
            per_column[source] = per_column.get(source, 0.0) + contributions.iat[position, feature_index]

        # Only drivers that pushed this customer's score UP are reasons to call.
        pushed_up = sorted(
            (c for c in per_column.items() if c[1] > 0),
            key=lambda item: item[1],
            reverse=True,
        )

        phrases = []
        if pushed_up:
            strongest = pushed_up[0][1]
            for source, score in pushed_up:
                if score < relative_floor * strongest:
                    break  # everything after this is noise, not a driver
                phrase = describe(source, row, medians)
                if phrase and phrase not in phrases:
                    phrases.append(phrase)
                if len(phrases) == top_n:
                    break

        reasons.append(", ".join(phrases) if phrases else "no single dominant driver")
    return reasons


def main():
    bundle = joblib.load(MODEL_PATH)
    data = prepare()
    df, X = data["df"], data["X"]

    # Guard against a silent train/score mismatch: if prepare_data.py changed
    # since training, the columns won't line up and every score would be wrong.
    if list(X.columns) != bundle["feature_names"]:
        raise ValueError(
            "Feature mismatch between the saved model and prepare_data.py. "
            "Re-run: python src/train_model.py"
        )

    X_scaled = bundle["scaler"].transform(X)

    # Score with whichever model won on ROC-AUC.
    model = bundle["model"]
    if bundle["chosen_name"] == "Logistic Regression":
        probabilities = model.predict_proba(X_scaled)[:, 1]
    else:
        probabilities = model.predict_proba(X)[:, 1]

    # Always explain with the logistic regression - only a linear model
    # decomposes into clean per-customer contributions without an extra library.
    logreg = bundle["logreg"]
    contributions = pd.DataFrame(X_scaled * logreg.coef_[0], columns=X.columns)

    scored = pd.DataFrame({
        "customerID": df["customerID"],
        "tenure": df["tenure"].astype(int),
        "Contract": df["Contract"],
        "MonthlyCharges": df["MonthlyCharges"].round(2),
        "churn_probability": probabilities.round(4),
    })
    scored["risk_band"] = [risk_band(p) for p in probabilities]

    # annual_value: what this customer is worth over the next year if they stay.
    scored["annual_value"] = (df["MonthlyCharges"] * 12).round(2)

    # value_at_risk: annual value weighted by how likely we are to lose it.
    # This is the column that makes the table sortable in a way a manager can
    # defend to a finance director - a 95%-likely customer worth Rs 3,000/yr is
    # a smaller problem than a 55%-likely customer worth Rs 14,000/yr, and a raw
    # probability ranking gets that backwards.
    scored["value_at_risk"] = (scored["annual_value"] * probabilities).round(2)

    print("Deriving plain-English reasons...")
    medians = {
        "MonthlyCharges": float(df["MonthlyCharges"].median()),
        "TotalCharges": float(df["TotalCharges"].median()),
    }
    scored["reason"] = build_reasons(df, contributions, bundle["feature_source"], medians)

    # --- write to SQLite ---
    with sqlite3.connect(DB_PATH) as conn:
        scored.to_sql(TABLE_NAME, conn, if_exists="replace", index=False)
        # An index on the column the dashboard sorts by every single load.
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_value_at_risk "
            f"ON {TABLE_NAME}(value_at_risk DESC)"
        )

    high = scored[scored["risk_band"] == "High"]
    print(f"\nWrote {len(scored):,} rows to {DB_PATH} (table '{TABLE_NAME}')")
    print(f"  scoring model : {bundle['chosen_name']}")
    print(f"  threshold     : {bundle['threshold']}")
    print()
    print(scored["risk_band"].value_counts().reindex(["High", "Medium", "Low"]).to_string())
    print()
    print(f"  High-risk customers      : {len(high):,}")
    print(f"  Total annual value at risk: Rs {scored['value_at_risk'].sum():,.0f}")
    print(f"  Predicted churn rate      : {(probabilities >= bundle['threshold']).mean():.1%}")
    print()
    print("Top 10 to call first:")
    top = scored.nlargest(10, "value_at_risk")
    for _, row in top.iterrows():
        print(f"  {row['customerID']}  p={row['churn_probability']:.2f}  "
              f"Rs {row['value_at_risk']:>8,.0f}  {row['reason']}")


if __name__ == "__main__":
    main()
