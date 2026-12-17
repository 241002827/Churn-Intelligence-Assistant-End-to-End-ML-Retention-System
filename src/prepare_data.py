"""Clean the raw Telco file and turn it into a model-ready feature matrix.

Every other module in this project gets its data through `prepare()`. Keeping
cleaning in one importable place is the point: `train_model.py` and
`score_customers.py` must see byte-identical features, or the model is scoring
something different from what it was trained on.
"""

from pathlib import Path

import pandas as pd

# Repo root, resolved from this file so the scripts work from any cwd.
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "telco_churn.csv"

# The six add-on services. Exploration confirmed these share one identical
# 1,526-row "No internet service" level, so they are far less independent than
# they look - see DECISIONS.md entry 7.
SERVICE_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# Columns that are neither features nor the target.
ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"


def load_raw(path=DATA_PATH):
    """Read the CSV exactly as it sits on disk - no cleaning here."""
    df = pd.read_csv(path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"{path} has no '{TARGET_COLUMN}' column - wrong file?")
    return df


def clean(df):
    """Fix the two things wrong with the raw file. Returns a new frame."""
    df = df.copy()

    # --- TotalCharges: stored as text because 11 values are blank strings ---
    # `errors="coerce"` turns the blanks into NaN so we can see them. Those 11
    # rows are exactly the 11 customers with tenure == 0: brand-new sign-ups who
    # have not been through a billing cycle. 0 is correct because nothing has
    # been billed yet, NOT because 0 is a safe default - the median would give a
    # zero-month customer a spend history and make the record self-contradictory.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    never_billed = df["TotalCharges"].isna()
    df.loc[never_billed, "TotalCharges"] = 0.0

    # --- Churn: 'Yes'/'No' -> 1/0 ---
    # 1 must mean "the event we care about" so that precision and recall in the
    # classification report refer to churners, not stayers.
    df[TARGET_COLUMN] = (df[TARGET_COLUMN] == "Yes").astype(int)

    return df


def engineer_features(df):
    """Add the four derived features. Business rationale for each is in DECISIONS.md."""
    df = df.copy()

    # 1. tenure_bucket - churn risk is not linear in tenure; it collapses after
    #    the first year. Buckets let a linear model express that shape.
    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6m", "6-12m", "1-2y", "2-4y", "4y+"],
    ).astype(str)

    # 2. avg_monthly - what this customer has actually paid per month on average.
    #    Guard against divide-by-zero: a tenure-0 customer has no history, so
    #    their best available estimate of a typical month is their current bill.
    df["avg_monthly"] = df["TotalCharges"] / df["tenure"].where(df["tenure"] > 0)
    df["avg_monthly"] = df["avg_monthly"].fillna(df["MonthlyCharges"])

    # 3. charge_ratio - is their bill above or below their own historical norm?
    #    >1 means their bill has gone up. A bill that just rose is a classic
    #    trigger for a customer to go shopping. Second guard: avg_monthly can be
    #    0.0 if a customer somehow has zero total spend.
    df["charge_ratio"] = df["MonthlyCharges"] / df["avg_monthly"].replace(0, pd.NA)
    df["charge_ratio"] = df["charge_ratio"].fillna(1.0).astype(float)

    # 4. num_services - how embedded is this customer in the product?
    #    Each extra service is another thing to cancel and re-set-up elsewhere.
    df["num_services"] = sum((df[col] == "Yes").astype(int) for col in SERVICE_COLUMNS)

    return df


def build_feature_matrix(df):
    """One-hot encode categoricals and return (X, y, feature_source).

    `feature_source` maps every final column back to the raw column it came
    from. Step 10's plain-English reasons need that mapping: a dummy column
    named `Contract_Two year` has to be reported to a manager as the customer's
    actual contract, not as the name of a dummy variable.
    """
    y = df[TARGET_COLUMN]

    # customerID is dropped here, and only here. It is a perfectly unique key
    # (7043 values for 7043 rows), so it cannot generalise to a new customer -
    # and a deep tree would happily memorise it. Identifiers are for joining,
    # never for learning. It survives in `df` so we can label predictions later.
    features = df.drop(columns=[ID_COLUMN, TARGET_COLUMN])

    categorical = [c for c in features.columns if features[c].dtype == object]
    numeric = [c for c in features.columns if c not in categorical]

    feature_source = {col: col for col in numeric}
    parts = [features[numeric]]

    for col in categorical:
        # drop_first avoids the dummy-variable trap: with all k levels present,
        # any one is a perfect linear combination of the others, which makes
        # logistic-regression coefficients unstable and arbitrary.
        dummies = pd.get_dummies(features[col], prefix=col, drop_first=True).astype(int)
        for dummy_col in dummies.columns:
            feature_source[dummy_col] = col
        parts.append(dummies)

    X = pd.concat(parts, axis=1)
    return X, y, feature_source


def prepare(path=DATA_PATH):
    """Full pipeline. Returns everything downstream modules need."""
    raw = load_raw(path)
    df = engineer_features(clean(raw))
    X, y, feature_source = build_feature_matrix(df)
    return {
        "df": df,                       # cleaned + engineered, still has customerID
        "X": X,                         # model-ready features
        "y": y,                         # 1 = churned
        "feature_source": feature_source,
    }


if __name__ == "__main__":
    data = prepare()
    X, y, df = data["X"], data["y"], data["df"]

    print(f"rows: {len(X):,}   features: {X.shape[1]}")
    print(f"churn rate: {y.mean():.1%}   ({y.sum():,} churners)")
    print(f"nulls anywhere in X: {int(X.isna().sum().sum())}")
    print()
    print("Engineered features:")
    print(df[["tenure", "MonthlyCharges", "TotalCharges",
              "avg_monthly", "charge_ratio", "num_services"]].describe().round(2).to_string())
    print()
    print("Customers who were never billed (tenure 0):")
    print(df.loc[df["tenure"] == 0,
                 ["customerID", "tenure", "MonthlyCharges", "TotalCharges",
                  "avg_monthly", "charge_ratio"]].to_string(index=False))
