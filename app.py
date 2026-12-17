"""Churn Intelligence Assistant - Streamlit dashboard.

Run:  streamlit run app.py
"""

import sqlite3
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

DB_PATH = ROOT / "churn.db"
IMAGES_DIR = ROOT / "images"
TABLE_NAME = "customer_risk"

st.set_page_config(page_title="Churn Intelligence Assistant",
                   page_icon="churn", layout="wide")


def rupees(amount):
    return f"₹{amount:,.0f}"


@st.cache_data
def load_customers():
    """Read the scored table. Read-only, same as the question-answering path."""
    uri = f"file:{DB_PATH.as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        return pd.read_sql_query(f"SELECT * FROM {TABLE_NAME}", conn)


# --- Startup check ---------------------------------------------------------
if not DB_PATH.exists():
    st.error(
        "`churn.db` not found. Build it first:\n\n"
        "```\npython src/train_model.py\npython src/score_customers.py\n```"
    )
    st.stop()

customers = load_customers()

st.title("Churn Intelligence Assistant")
st.caption(
    "Which telecom customers are about to leave, what they are worth, and why - "
    "plus a plain-English question box over the same numbers."
)

# --- Sidebar filters -------------------------------------------------------
st.sidebar.header("Filters")

bands = st.sidebar.multiselect(
    "Risk band",
    options=["High", "Medium", "Low"],
    default=["High"],
    help="High = churn probability above 0.6, Medium = 0.3 to 0.6, Low = below 0.3",
)
contracts = st.sidebar.multiselect(
    "Contract type",
    options=sorted(customers["Contract"].unique()),
    default=sorted(customers["Contract"].unique()),
)

filtered = customers[
    customers["risk_band"].isin(bands) & customers["Contract"].isin(contracts)
]

st.sidebar.markdown("---")
st.sidebar.caption(
    f"Showing **{len(filtered):,}** of {len(customers):,} customers. "
    "Filters apply to the metrics and table below, not to the question box."
)

# --- Top-line metrics ------------------------------------------------------
high_risk = customers[customers["risk_band"] == "High"]
predicted_churn_rate = (customers["churn_probability"] >= 0.4).mean()

left, middle, right = st.columns(3)
left.metric("Customers at high risk", f"{len(high_risk):,}",
            help="Churn probability above 0.6, across the whole book.")
middle.metric("Total annual value at risk", rupees(customers["value_at_risk"].sum()),
              help="Sum of (annual value x churn probability) for every customer.")
right.metric("Predicted churn rate", f"{predicted_churn_rate:.1%}",
             help="Share of customers scoring at or above the 0.4 operating threshold.")

st.caption(
    ":warning: The model is trained with `class_weight=\"balanced\"`, which "
    "deliberately pushes probabilities toward the minority class. The true churn "
    "rate in the data is **26.5%**, so treat the figures above as a *ranking* of "
    "who to call first, not as literal likelihoods or a literal rupee forecast."
)

tab_calls, tab_model, tab_ask = st.tabs(
    ["Who to call first", "How the model performs", "Ask a question"]
)

# --- Tab 1: the call list --------------------------------------------------
with tab_calls:
    st.subheader("Call these first")
    st.write(
        "Sorted by **value at risk**, not by probability. A customer who is 95% "
        "likely to leave but pays ₹250 a month is a smaller problem than one "
        "who is 55% likely and pays ₹1,100."
    )

    if filtered.empty:
        st.info("No customers match the current filters.")
    else:
        top_50 = filtered.nlargest(50, "value_at_risk")
        st.dataframe(
            top_50[["customerID", "tenure", "Contract", "churn_probability",
                    "value_at_risk", "reason"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "customerID": st.column_config.TextColumn("Customer"),
                "tenure": st.column_config.NumberColumn("Tenure (mo)", width="small"),
                "Contract": st.column_config.TextColumn("Contract"),
                "churn_probability": st.column_config.ProgressColumn(
                    "Churn probability", min_value=0.0, max_value=1.0, format="%.2f"),
                "value_at_risk": st.column_config.NumberColumn(
                    "Value at risk", format="₹%.0f"),
                "reason": st.column_config.TextColumn("Why", width="large"),
            },
        )
        st.caption(
            f"Top 50 of {len(filtered):,} matching customers - "
            f"{rupees(top_50['value_at_risk'].sum())} of value in this list alone."
        )

        st.download_button(
            "Download this list as CSV",
            top_50.to_csv(index=False).encode("utf-8"),
            file_name="call_list.csv",
            mime="text/csv",
        )

# --- Tab 2: model performance ---------------------------------------------
with tab_model:
    st.subheader("How the model performs")

    st.markdown(
        """
**A model that predicted "nobody churns" would be 73.5% accurate** on this data,
and would catch none of the 1,869 customers who actually left. At our operating
threshold of 0.4 this model is only **70.8%** accurate - *less* accurate than
doing nothing - while catching **87.7%** of real churners. That trade is the
entire point, and it is why accuracy is not the headline metric here.
        """
    )

    metric_left, metric_right = st.columns(2)
    with metric_left:
        confusion = IMAGES_DIR / "confusion_matrix.png"
        if confusion.exists():
            st.image(str(confusion), caption="Test-set confusion matrix at threshold 0.4")
        else:
            st.info("Run `python src/train_model.py` to generate the plots.")
    with metric_right:
        importance = IMAGES_DIR / "feature_importance.png"
        if importance.exists():
            st.image(str(importance),
                     caption="Model coefficients - red raises churn risk, blue lowers it")

    st.markdown("**Test-set scores** (1,409 held-out customers)")
    st.table(pd.DataFrame({
        "Model": ["Logistic regression", "Random forest", "Predict 'nobody churns'"],
        "ROC-AUC": ["0.844", "0.842", "0.500"],
        "Recall (churners caught)": ["0.877", "0.727", "0.000"],
        "Precision": ["0.473", "0.554", "n/a"],
        "Accuracy": ["0.708", "0.772", "0.735"],
    }))
    st.caption(
        "Logistic regression at threshold 0.4; random forest at 0.5. The forest is "
        "more accurate and more precise; the logistic regression catches far more "
        "churners and can explain itself per customer, which is why it ships."
    )

# --- Tab 3: the question box ----------------------------------------------
with tab_ask:
    st.subheader("Ask a question in plain English")
    st.write(
        "Your question is turned into a SQL query, which is run against a "
        "**read-only** copy of the table. The generated SQL is always shown "
        "below - if it does not match what you asked, do not trust the answer."
    )

    with st.expander("What the assistant can see"):
        st.code(
            "customer_risk(customerID, tenure, Contract, MonthlyCharges,\n"
            "              churn_probability, risk_band, annual_value,\n"
            "              value_at_risk, reason)",
            language="text",
        )
        st.caption(
            "That is the whole schema. Questions needing anything else - age, "
            "region, internet type, what actually happened next - will be "
            "refused rather than guessed at."
        )

    st.markdown(
        "Try: *How many high risk customers are on a month-to-month contract?* &nbsp;|&nbsp; "
        "*What is the total value at risk for high risk customers?* &nbsp;|&nbsp; "
        "*Which 5 customers have the highest value at risk?*"
    )

    if "chat" not in st.session_state:
        st.session_state.chat = []

    for entry in st.session_state.chat:
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            if entry["status"] == "api_error":
                # Nothing reached the database, so there is no SQL and no result
                # to show - only an explanation and what to do about it.
                st.error(entry["error"])
                if "rate limit" in (entry["error"] or "").lower():
                    st.info(
                        "The Gemini free tier allows roughly 10-15 requests per "
                        "minute, and each question costs two. Wait about a minute, "
                        "then ask again - your question is still in the box above."
                    )
                continue

            # Order matters: the query comes first. Showing it after the answer
            # would make it a footnote; showing it first makes it a check.
            st.caption("Generated SQL")
            st.code(entry["sql"] or "-", language="sql")
            if entry["result"] is not None:
                st.dataframe(entry["result"], use_container_width=True, hide_index=True)
            if entry["answer"]:
                st.markdown(entry["answer"])
            if entry["error"]:
                st.warning(entry["error"])

    question = st.chat_input("e.g. how many high risk customers are on month-to-month?")
    if question:
        # `ask` returns an error dict rather than raising, but the import itself
        # can fail (missing SDK) and a bug in the pipeline should not take the
        # whole dashboard down with a traceback. Parts 1 and 2 stay usable.
        try:
            from ask import ask as ask_question  # lazy: needs an API key

            with st.spinner("Writing SQL, running it, and reading the result..."):
                outcome = ask_question(question)
        except ImportError as exc:
            outcome = {
                "question": question, "sql": None, "result": None, "answer": None,
                "status": "api_error",
                "error": (f"The question box needs the Gemini SDK, which is not "
                          f"installed ({exc}). Run: pip install google-genai"),
            }
        except Exception as exc:
            outcome = {
                "question": question, "sql": None, "result": None, "answer": None,
                "status": "api_error",
                "error": f"The question box failed unexpectedly: {exc}",
            }

        st.session_state.chat.append(outcome)
        st.rerun()
