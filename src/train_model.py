"""Train, evaluate, and save the churn model.

Two models, deliberately. Logistic regression is the baseline - if the complex
model can't beat a linear one you have learned something important, and if it
can you now know what the gain actually bought you.

Run:  python src/train_model.py
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # write PNGs without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from prepare_data import ROOT, prepare

MODEL_PATH = ROOT / "models" / "churn_model.pkl"
IMAGES_DIR = ROOT / "images"

# Chosen after reading the precision/recall table below. See DECISIONS.md #11.
OPERATING_THRESHOLD = 0.4

RULE = "=" * 74


def split_and_scale(X, y):
    """80/20 stratified split, with the scaler fitted on training data only."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        # stratify keeps the 26.5% churn rate identical in both halves. Without
        # it, random chance could hand the test set a noticeably different churn
        # rate, and every metric measured on it would be biased by that alone.
        stratify=y,
    )

    scaler = StandardScaler()
    # fit_transform on train, transform on test. Fitting on the full dataset
    # would let the test set's mean and standard deviation leak into the
    # training features - the model would be tuned using summary statistics of
    # data it is about to be graded on, and the test score would flatter it.
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler


def evaluate(name, y_true, probabilities, threshold=0.5):
    """Print the full report for one model and return its headline numbers."""
    predictions = (probabilities >= threshold).astype(int)
    auc = roc_auc_score(y_true, probabilities)

    print(f"\n{RULE}\n  {name}  (threshold {threshold})\n{RULE}")

    cm = confusion_matrix(y_true, predictions)
    tn, fp, fn, tp = cm.ravel()
    print("Confusion matrix:")
    print(f"                     predicted stay   predicted churn")
    print(f"  actually stayed       {tn:6,}            {fp:6,}   <- false alarms")
    print(f"  actually churned      {fn:6,}            {tp:6,}   <- caught")
    print(f"                     ^ missed churners")
    print()
    print(classification_report(y_true, predictions,
                               target_names=["stayed", "churned"], digits=3))
    print(f"ROC-AUC: {auc:.4f}")

    return {
        "name": name,
        "auc": auc,
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "confusion_matrix": cm,
    }


def print_accuracy_trap(y_test):
    """The single most important number in this script."""
    majority_accuracy = (y_test == 0).mean()
    churners = int(y_test.sum())

    print(f"\n{RULE}")
    print("  THE ACCURACY TRAP")
    print(RULE)
    print(f"  A model that predicts 'nobody churns' - one line of code, no")
    print(f"  learning at all - scores {majority_accuracy:.1%} accuracy on this test set.")
    print()
    print(f"  It would also miss all {churners:,} customers who actually left,")
    print(f"  which is the entire reason the business commissioned this model.")
    print()
    print(f"  Accuracy rewards getting the 73.5% majority right. Our job is the")
    print(f"  26.5% minority. That is why every model below is judged on recall")
    print(f"  and ROC-AUC, and why accuracy is reported but never optimised for.")
    print(RULE)
    return majority_accuracy


def threshold_table(y_true, probabilities, thresholds=(0.3, 0.4, 0.5, 0.6)):
    """Precision and recall at each candidate cutoff, with the business framing."""
    rows = []
    for t in thresholds:
        predictions = (probabilities >= t).astype(int)
        flagged = int(predictions.sum())
        caught = int(((predictions == 1) & (y_true == 1)).sum())
        rows.append({
            "threshold": t,
            "customers_flagged": flagged,
            "churners_caught": caught,
            "churners_missed": int(y_true.sum()) - caught,
            "precision": round(precision_score(y_true, predictions, zero_division=0), 3),
            "recall": round(recall_score(y_true, predictions, zero_division=0), 3),
        })
    table = pd.DataFrame(rows)

    print(f"\n{RULE}\n  THRESHOLD TRADE-OFF (chosen model, test set)\n{RULE}")
    print(table.to_string(index=False))
    print()
    print("  Reading this as a business decision, not a maths one:")
    print("   - Low precision costs a retention call to someone who would have")
    print("     stayed anyway. Cheap: a few minutes of an agent's time.")
    print("   - Low recall costs a customer who walks out the door unnoticed.")
    print("     Expensive: their whole remaining lifetime value, plus the cost")
    print("     of acquiring a replacement.")
    print()
    print("  The costs are asymmetric, so the threshold should be too. Moving")
    print(f"  from 0.5 to {OPERATING_THRESHOLD} buys recall with precision - we deliberately")
    print("  accept more wasted calls to miss fewer real churners.")
    print(RULE)
    return table


def plot_confusion_matrix(cm, model_name, threshold, path):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(cm, cmap="Blues")

    labels = ["stayed", "churned"]
    ax.set_xticks([0, 1], labels=[f"predicted\n{s}" for s in labels])
    ax.set_yticks([0, 1], labels=[f"actually\n{s}" for s in labels])

    # Annotate each cell with the count and what it means operationally.
    meanings = [["correct", "wasted call"], ["MISSED CHURNER", "caught"]]
    for i in range(2):
        for j in range(2):
            colour = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{cm[i, j]:,}\n{meanings[i][j]}",
                    ha="center", va="center", color=colour, fontsize=11)

    ax.set_title(f"{model_name}  -  threshold {threshold}")
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved {path}")


def plot_feature_importance(names, values, title, path, top_n=15):
    order = np.argsort(np.abs(values))[-top_n:]
    fig, ax = plt.subplots(figsize=(8, 6))
    colours = ["#C44E52" if values[i] > 0 else "#4C72B0" for i in order]
    ax.barh([names[i] for i in order], [values[i] for i in order], color=colours)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved {path}")


def main():
    IMAGES_DIR.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)

    data = prepare()
    X, y = data["X"], data["y"]
    print(f"Loaded {len(X):,} customers, {X.shape[1]} features, "
          f"{y.mean():.1%} churn rate.")

    (X_train, X_test, y_train, y_test,
     X_train_scaled, X_test_scaled, scaler) = split_and_scale(X, y)
    print(f"Train: {len(X_train):,} ({y_train.mean():.1%} churn)   "
          f"Test: {len(X_test):,} ({y_test.mean():.1%} churn)   <- stratify held the rate")

    majority_accuracy = print_accuracy_trap(y_test)

    # --- Model A: logistic regression (the deliberate baseline) --------------
    # class_weight="balanced" re-weights the loss so each churner counts ~2.8x a
    # stayer. Without it the model minimises total error by leaning toward the
    # majority class, which is exactly the accuracy trap in optimiser form.
    logreg = LogisticRegression(max_iter=1000, class_weight="balanced")
    logreg.fit(X_train_scaled, y_train)
    logreg_probs = logreg.predict_proba(X_test_scaled)[:, 1]
    logreg_metrics = evaluate("Model A - Logistic Regression", y_test, logreg_probs)

    # --- Model B: random forest ---------------------------------------------
    # Trained on UNSCALED features on purpose: a tree splits on thresholds
    # within a single feature, so rescaling that feature just relabels the
    # split point and changes nothing. Only distance- and coefficient-based
    # models care about scale.
    forest = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,          # capped so it can't memorise individual customers
        class_weight="balanced",
        random_state=42,
    )
    forest.fit(X_train, y_train)
    forest_probs = forest.predict_proba(X_test)[:, 1]
    forest_metrics = evaluate("Model B - Random Forest", y_test, forest_probs)

    # --- Pick one -----------------------------------------------------------
    print(f"\n{RULE}\n  MODEL SELECTION\n{RULE}")
    print(f"  Logistic regression ROC-AUC: {logreg_metrics['auc']:.4f}")
    print(f"  Random forest       ROC-AUC: {forest_metrics['auc']:.4f}")

    gap = logreg_metrics["auc"] - forest_metrics["auc"]
    if gap >= -0.01:
        # Within a point of AUC we take the interpretable model: its signed
        # coefficients decompose into a per-customer reason string for free
        # (see score_customers.py), which the forest cannot do without adding
        # a library we deliberately excluded.
        #
        # NOT a reason: "better calibrated probabilities". class_weight
        # ="balanced" deliberately distorts the decision boundary toward the
        # minority class, so BOTH models output inflated probabilities - this
        # one predicts ~49% churn against a true 26.5%. The scores rank
        # customers correctly but must not be read as literal likelihoods.
        # See README "Limitations".
        chosen_name, chosen, chosen_probs = "Logistic Regression", logreg, logreg_probs
        print(f"  -> Logistic regression wins or ties (gap {gap:+.4f}). Chosen for")
        print(f"     interpretability: its coefficients yield per-customer reasons.")
    else:
        chosen_name, chosen, chosen_probs = "Random Forest", forest, forest_probs
        print(f"  -> Random forest is meaningfully better (gap {gap:+.4f}). Chosen.")
    print(RULE)

    threshold_table(y_test, chosen_probs)
    final = evaluate(f"CHOSEN: {chosen_name}", y_test, chosen_probs, OPERATING_THRESHOLD)

    print(f"\nWriting plots to {IMAGES_DIR}")
    plot_confusion_matrix(final["confusion_matrix"], chosen_name,
                          OPERATING_THRESHOLD, IMAGES_DIR / "confusion_matrix.png")

    feature_names = list(X.columns)
    if chosen_name == "Logistic Regression":
        plot_feature_importance(
            feature_names, logreg.coef_[0],
            "Logistic regression coefficients (red = raises churn risk)",
            IMAGES_DIR / "feature_importance.png")
    else:
        plot_feature_importance(
            feature_names, forest.feature_importances_,
            "Random forest feature importance",
            IMAGES_DIR / "feature_importance.png")

    # Save both models. score_customers.py scores with the chosen one but always
    # explains with the logistic regression, whose signed coefficients decompose
    # cleanly into per-customer contributions.
    joblib.dump({
        "chosen_name": chosen_name,
        "model": chosen,
        "logreg": logreg,
        "forest": forest,
        "scaler": scaler,
        "feature_names": feature_names,
        "feature_source": data["feature_source"],
        "threshold": OPERATING_THRESHOLD,
        "metrics": {
            "logreg": {k: v for k, v in logreg_metrics.items() if k != "confusion_matrix"},
            "forest": {k: v for k, v in forest_metrics.items() if k != "confusion_matrix"},
            "chosen_at_threshold": {k: v for k, v in final.items() if k != "confusion_matrix"},
            "majority_baseline_accuracy": float(majority_accuracy),
        },
    }, MODEL_PATH)
    print(f"\nSaved model bundle -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
