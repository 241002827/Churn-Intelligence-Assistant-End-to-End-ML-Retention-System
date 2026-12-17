"""Plain-English question -> SQL -> plain-English answer.

Three stages, and the middle one is the important one:

  1. An LLM writes a SELECT query against a schema we hand it verbatim.
  2. WE validate and run that query. The model never touches the database.
  3. A second LLM call turns the result rows into two sentences.

The model is a translator between English and SQL, nothing more. It has no
database connection, no write path, and no ability to see data it did not ask
for through a query we approved.

Backed by the Gemini API (free tier, Flash-class model) via the official
`google-genai` SDK. The free tier's ~10-15 requests/minute makes a 429 a
routine outcome rather than an exceptional one, so every call goes through
`_call`, which backs off exponentially and honours the server's own retry
delay when it sends one.

Run standalone:  python src/ask.py "how many high risk customers are there?"
"""

import os
import random
import re
import sqlite3
import sys
import time

import pandas as pd

from prepare_data import ROOT

DB_PATH = ROOT / "churn.db"
TABLE_NAME = "customer_risk"

# Flash-class on purpose. The Gemini free tier covers Flash models only - Pro
# is paid - and translating one sentence into one SELECT does not need Pro.
#
# Lite specifically, and the reason is the *daily* cap rather than the per-minute
# one. On a free key gemini-3.5-flash allows 20 requests per DAY; the evaluation
# suite needs ~27, so it cannot finish on that model at any pacing. Flash-Lite
# has enough headroom to run the suite and still use the dashboard afterwards.
#
# Pinned to a specific version rather than the `gemini-flash-latest` alias, for
# the same reason requirements.txt pins versions: the evaluation set's pass rate
# is only a claim about this project if the model behind it cannot change under
# you between runs. Note that gemini-2.5-flash and gemini-2.5-flash-lite are
# retired for new keys - they still appear in models.list() but 404 on an
# actual request - and gemini-2.0-flash reports a free-tier limit of 0.
DEFAULT_MODEL = "gemini-3.5-flash-lite"

# Free tier allows roughly 10-15 requests per minute. Anything that makes
# repeated calls (the evaluation suite) must pace itself; see MIN_CALL_INTERVAL
# in tests/test_questions.py.
MAX_ATTEMPTS = 5           # 1 initial call + 4 retries
BASE_DELAY = 2.0           # seconds; doubles each attempt
MAX_DELAY = 64.0           # ceiling on any single sleep
RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# Minimum seconds between two API calls. 0 = no pacing, which is right for the
# dashboard: a manager typing one question at a time will never approach the
# quota, and an artificial delay there is just a slower answer. Batch callers
# set this - see tests/test_questions.py, which runs ~27 calls back to back and
# would otherwise 429 within seconds. Backoff cleans up after a rate limit;
# pacing avoids provoking one.
MIN_CALL_INTERVAL = float(os.environ.get("CHURN_MIN_CALL_INTERVAL", "0"))
_last_call_at = 0.0

# Load .env if python-dotenv is available; not fatal if it isn't.
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass


# The exact schema, written out by hand. The model cannot guess columns it has
# not been shown, so this string is the boundary of what is answerable.
SCHEMA = f"""
TABLE {TABLE_NAME} (
    customerID        TEXT     -- unique customer identifier, e.g. '7590-VHVEG'
    tenure            INTEGER  -- months the customer has been with the company (0-72)
    Contract          TEXT     -- exactly one of: 'Month-to-month', 'One year', 'Two year'
    MonthlyCharges    REAL     -- current monthly bill in rupees
    churn_probability REAL     -- model's predicted probability of churn, 0.0 to 1.0
    risk_band         TEXT     -- exactly one of: 'Low', 'Medium', 'High'
                               --   Low = probability < 0.3
                               --   Medium = 0.3 to 0.6
                               --   High = above 0.6
    annual_value      REAL     -- MonthlyCharges * 12, in rupees
    value_at_risk     REAL     -- annual_value * churn_probability, in rupees
    reason            TEXT     -- free-text drivers, e.g. 'month-to-month contract,
                               --   no tech support, tenure under 6 months'
)

There is exactly ONE table. There are no other tables and no other columns.
Every row is one customer. There are 7043 rows.
""".strip()


SQL_SYSTEM_PROMPT = f"""You translate a business question into a single SQLite SELECT query.

The only data available is this table:

{SCHEMA}

Rules:
- Reply with the SQL query and NOTHING else. No explanation, no commentary,
  no markdown code fences, no trailing semicolon.
- The query must be a single SELECT statement.
- If the schema above cannot answer the question, reply with exactly:
  CANNOT_ANSWER
  and nothing else.

Use CANNOT_ANSWER whenever the question needs a column that does not exist
(for example: age, gender, region, internet type, tech support, payment method,
signup date, or anything about what actually happened after the prediction).
Do NOT invent a column. Do NOT substitute a different column that seems close.
Do NOT answer from your own knowledge. A wrong query that runs is far worse
than an honest refusal, because a manager will believe the number it returns.

The `reason` column is free text. Match it with LIKE '%...%', never with =.
"""


ANSWER_SYSTEM_PROMPT = """You are briefing a busy retention manager who does not read SQL.

You will be given their question, the query that was run, and its result.

Write exactly two sentences that answer the question and say what to do about it.

Absolute rules:
- Use ONLY the numbers in the result provided. Every figure you state must
  appear in that result.
- Never estimate, extrapolate, round beyond what is given, project a trend, or
  add context from your own knowledge.
- If the result is empty, say so plainly. Do not speculate about why.
- Money is in rupees; write it as Rs 1,234.
- No preamble, no bullet points, no markdown. Two sentences of plain prose.
"""


# ---------------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------------

# Anything that could change data or reach outside this one table.
FORBIDDEN_KEYWORDS = [
    "DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "ATTACH", "DETACH",
    "CREATE", "REPLACE", "TRUNCATE", "PRAGMA", "VACUUM", "REINDEX", "GRANT",
]


def validate_sql(sql):
    """Return (is_valid, error_message). Runs BEFORE the query touches SQLite.

    This is defence in depth, not the only defence - the connection is opened
    read-only as well. Either one alone would stop a destructive query; both
    together mean a bug in one does not become an incident.
    """
    if not sql or not sql.strip():
        return False, "The model returned an empty query."

    cleaned = sql.strip().rstrip(";").strip()

    if not cleaned.upper().startswith("SELECT"):
        return False, f"Query must start with SELECT, got: {cleaned[:40]!r}"

    # A remaining semicolon means a second statement was smuggled in after the
    # SELECT, e.g. "SELECT 1; DROP TABLE customer_risk".
    if ";" in cleaned:
        return False, "Query contains a statement separator (;) - only one statement is allowed."

    # Word boundaries so a column legitimately named e.g. 'created_at' is fine.
    for keyword in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{keyword}\b", cleaned, flags=re.IGNORECASE):
            return False, f"Query contains the forbidden keyword {keyword}."

    if TABLE_NAME not in cleaned:
        return False, f"Query does not reference the {TABLE_NAME} table."

    return True, None


def run_query(sql):
    """Execute a validated SELECT against a READ-ONLY connection."""
    # mode=ro is enforced by SQLite itself. Even a query that slipped past
    # validate_sql cannot write, because the file is not open for writing.
    uri = f"file:{DB_PATH.as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        return pd.read_sql_query(sql, conn)


# ---------------------------------------------------------------------------
# LLM calls
# ---------------------------------------------------------------------------

class LLMUnavailable(RuntimeError):
    """The model could not be reached, or gave up after exhausting retries.

    Raised instead of letting a raw SDK exception escape, so every caller -
    the CLI, the test suite, the Streamlit app - has one thing to catch and a
    message already written for a human to read.
    """


def get_client():
    """Build a Gemini client, or return (None, message) if unavailable."""
    try:
        from google import genai
    except ImportError:
        return None, ("The `google-genai` package is not installed. "
                      "Run: pip install google-genai\n"
                      "(Note: the old `google-generativeai` package is deprecated "
                      "and is NOT what this project uses.)")

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None, ("GEMINI_API_KEY is not set. Copy .env.example to .env and "
                      "add your key, or export the variable. A free key comes "
                      "from https://aistudio.google.com/apikey")

    try:
        return genai.Client(api_key=api_key), None
    except Exception as exc:
        return None, f"Could not create the Gemini client: {exc}"


def _strip_fences(text):
    """Belt and braces: remove markdown fences even though we asked for none."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:sql)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _status_code(exc):
    """HTTP status from a google-genai APIError, or None if it isn't one."""
    return getattr(exc, "code", None)


def _server_requested_delay(exc):
    """Seconds the API asked us to wait, if it said so.

    A 429 RESOURCE_EXHAUSTED from Gemini carries a google.rpc.RetryInfo detail
    with a `retryDelay` like "27s". Honouring it beats our own guess - it is
    the only source that knows when the per-minute window actually resets.
    """
    details = getattr(exc, "details", None)
    entries = []
    if isinstance(details, dict):
        entries = details.get("error", {}).get("details", []) or details.get("details", [])
    elif isinstance(details, list):
        entries = details

    for entry in entries:
        if isinstance(entry, dict) and "retryDelay" in entry:
            match = re.match(r"([\d.]+)s?", str(entry["retryDelay"]))
            if match:
                return float(match.group(1))

    # Fall back to scraping the string form - the structured shape has moved
    # between SDK versions and a missed delay costs us a wasted retry.
    match = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?([\d.]+)s", str(exc))
    return float(match.group(1)) if match else None


def _backoff_seconds(attempt, exc):
    """Exponential backoff with jitter, unless the server named a delay."""
    requested = _server_requested_delay(exc)
    if requested is not None:
        return min(requested + 1.0, MAX_DELAY)
    # Jitter stops the evaluation suite's retries from re-colliding in lockstep.
    return min(BASE_DELAY * (2 ** attempt), MAX_DELAY) + random.uniform(0, 1)


def _throttle():
    """Block until MIN_CALL_INTERVAL has passed since the previous call."""
    global _last_call_at
    if MIN_CALL_INTERVAL <= 0:
        return
    waiting = MIN_CALL_INTERVAL - (time.monotonic() - _last_call_at)
    if waiting > 0:
        time.sleep(waiting)
    _last_call_at = time.monotonic()


def _generate(client, system, user, max_tokens):
    """One generate_content call. Raises LLMUnavailable on anything unusable."""
    from google.genai import errors, types

    model = os.environ.get("CHURN_ASSISTANT_MODEL", DEFAULT_MODEL)

    def build_config(thinking):
        return types.GenerateContentConfig(
            system_instruction=system,
            # Deterministic: the same question should produce the same SQL, and
            # a creative rephrasing of a WHERE clause is never an improvement.
            temperature=0.0,
            max_output_tokens=max_tokens,
            thinking_config=thinking,
        )

    # Gemini models think by default, and thinking tokens are drawn from
    # max_output_tokens - left unchecked, a long think can eat the whole budget
    # and return empty text. Turning it down is a correctness measure, not just
    # a speed one. The knob is generation-specific: Gemini 3 takes
    # `thinking_level`, Gemini 2.x took `thinking_budget`, and passing the wrong
    # one is a 400, not a warning. Since the model is overridable via
    # CHURN_ASSISTANT_MODEL, try the current spelling and degrade rather than
    # let a config mismatch look like an outage.
    attempts = [
        types.ThinkingConfig(thinking_level="low"),
        types.ThinkingConfig(thinking_budget=0),
        None,
    ]

    _throttle()
    last_invalid = None
    for thinking in attempts:
        try:
            response = client.models.generate_content(
                model=model, contents=user, config=build_config(thinking)
            )
            break
        except errors.APIError as exc:
            # A rejected API key is also a 400, and cycling configs cannot fix
            # it - only the genuine "invalid argument" case is worth retrying.
            if (_status_code(exc) == 400 and thinking is not None
                    and "api key" not in str(getattr(exc, "message", "")).lower()):
                last_invalid = exc      # wrong knob for this model - try the next
                continue
            raise                       # handled by the retry loop in _call
        except Exception as exc:        # transport-level failure, no status code
            raise LLMUnavailable(f"Request to Gemini failed: {exc}") from exc
    else:
        raise LLMUnavailable(
            f"Gemini rejected every request configuration for {model!r}: "
            f"{getattr(last_invalid, 'message', last_invalid)}"
        )

    text = response.text
    if not text or not text.strip():
        # Empty text means blocked, or stopped before producing anything.
        # Surfacing the reason beats returning "" and failing validation later
        # with a message that points at the wrong stage.
        reason = None
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            reason = getattr(candidates[0], "finish_reason", None)
        feedback = getattr(response, "prompt_feedback", None)
        blocked = getattr(feedback, "block_reason", None) if feedback else None
        raise LLMUnavailable(
            "Gemini returned no text "
            f"(finish_reason={reason}, block_reason={blocked})."
        )
    return text


def _call(client, system, user, max_tokens=2048):
    """A generate_content call with exponential backoff on 429s and 5xxs.

    Free-tier quota is ~10-15 requests/minute, so a 429 is an expected,
    routine outcome here rather than an exceptional one - it usually means
    "wait", not "this is broken". The exception is the free tier's *daily*
    cap, which also surfaces as a 429 but which no amount of waiting inside
    one run will clear; the message raised on exhaustion passes the API's own
    quota text through so the two can be told apart.

    4xx errors other than 429 (a bad key, a model name that does not exist)
    are permanent and are raised immediately: retrying them just burns quota
    to arrive at the same failure.
    """
    from google.genai import errors

    last_error = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            return _generate(client, system, user, max_tokens)
        except errors.APIError as exc:
            status = _status_code(exc)
            last_error = exc

            if status not in RETRYABLE_STATUS:
                raise LLMUnavailable(_permanent_message(status, exc)) from exc

            if attempt == MAX_ATTEMPTS - 1:
                break

            delay = _backoff_seconds(attempt, exc)
            label = "rate limit (429 RESOURCE_EXHAUSTED)" if status == 429 \
                else f"server error ({status})"
            print(f"  [{label}] retrying in {delay:.1f}s "
                  f"(attempt {attempt + 1}/{MAX_ATTEMPTS})", file=sys.stderr)
            time.sleep(delay)

    if _status_code(last_error) == 429:
        # The API's own text names which quota was hit, and that distinction is
        # the whole difference between "wait a minute" and "come back tomorrow".
        # Waiting cannot fix a daily cap, so do not tell the user it will.
        detail = str(getattr(last_error, "message", "")).strip()
        raise LLMUnavailable(
            f"Gemini free-tier quota exhausted after {MAX_ATTEMPTS} attempts.\n"
            f"{detail}\n"
            "If that names a per-minute limit, wait a minute and retry. If it "
            "names a per-day limit, the key is done until the quota resets - "
            "switch CHURN_ASSISTANT_MODEL to another Flash-class model or use a "
            "different key."
        ) from last_error
    raise LLMUnavailable(
        f"Gemini was unreachable after {MAX_ATTEMPTS} attempts: {last_error}"
    ) from last_error


def _permanent_message(status, exc):
    """A message worth showing a human, for errors retrying cannot fix."""
    if status in (401, 403):
        return ("Gemini rejected the API key (HTTP {}). Check GEMINI_API_KEY in "
                "your .env - keys are issued at https://aistudio.google.com/apikey"
                .format(status))
    if status == 404:
        model = os.environ.get("CHURN_ASSISTANT_MODEL", DEFAULT_MODEL)
        # Retired models are the likely cause and the confusing one: they still
        # appear in models.list(), so "it's in the list" is not evidence the
        # name is usable. Pass the API's own wording through - it distinguishes
        # "no longer available" from "never existed".
        return (f"Gemini would not serve the model {model!r}: "
                f"{getattr(exc, 'message', exc)}\n"
                f"Set CHURN_ASSISTANT_MODEL in .env to a current Flash-class "
                f"model (the default is {DEFAULT_MODEL}).")
    return f"Gemini returned an error (HTTP {status}): {getattr(exc, 'message', exc)}"


def generate_sql(question, client):
    return _strip_fences(_call(client, SQL_SYSTEM_PROMPT, question, max_tokens=1024))


def summarise(question, sql, result, client):
    # Cap the rows we send back. A 7,000-row result would blow up the prompt
    # and the manager only ever reads the top of it anyway.
    preview = result.head(50)
    truncated = "" if len(result) <= 50 else f"\n(showing first 50 of {len(result)} rows)"

    user = (
        f"Question: {question}\n\n"
        f"Query that was run:\n{sql}\n\n"
        f"Result ({len(result)} row(s)):\n{preview.to_string(index=False)}{truncated}"
    )
    return _call(client, ANSWER_SYSTEM_PROMPT, user, max_tokens=1024).strip()


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def ask(question, client=None):
    """Full pipeline. Always returns a dict - never raises at the caller.

    Keys: question, sql, result (DataFrame or None), answer, error, status
    status is one of: ok | cannot_answer | blocked | sql_error | api_error
    """
    blank = {"question": question, "sql": None, "result": None,
             "answer": None, "error": None, "status": "ok"}

    if client is None:
        client, problem = get_client()
        if client is None:
            return {**blank, "status": "api_error", "error": problem}

    # --- Stage 1: question -> SQL ---
    try:
        sql = generate_sql(question, client)
    except LLMUnavailable as exc:
        # Already phrased for a human by _call; passing it through unchanged
        # keeps the rate-limit advice intact by the time it reaches the UI.
        return {**blank, "status": "api_error", "error": str(exc)}
    except Exception as exc:
        return {**blank, "status": "api_error",
                "error": f"Could not reach the language model: {exc}"}

    # --- The escape hatch ---
    # Without this the model's only options are to guess a column or hallucinate
    # a number, and a fabricated figure delivered confidently to a manager is
    # the single worst thing this system could produce. An explicit refusal
    # token turns "I don't know" into a first-class, testable outcome.
    if sql.strip().upper().startswith("CANNOT_ANSWER"):
        return {**blank, "status": "cannot_answer", "sql": "CANNOT_ANSWER",
                "answer": ("That question can't be answered from the data in this "
                           "table. The scored customer table holds tenure, contract, "
                           "monthly charges, churn probability, risk band, annual "
                           "value, value at risk and a reason string - nothing else.")}

    # --- Stage 2: guardrails ---
    is_valid, problem = validate_sql(sql)
    if not is_valid:
        return {**blank, "status": "blocked", "sql": sql,
                "error": f"Query blocked by validation: {problem}"}

    try:
        result = run_query(sql)
    except Exception as exc:
        return {**blank, "status": "sql_error", "sql": sql,
                "error": f"The query failed to run: {exc}"}

    # --- Stage 3: result -> English ---
    try:
        answer = summarise(question, sql, result, client)
    except Exception as exc:
        # Degrade gracefully: the manager still gets the SQL and the numbers.
        # A rate limit on the second call should not throw away a query that
        # already ran successfully.
        return {**blank, "status": "ok", "sql": sql, "result": result,
                "answer": None,
                "error": f"Query ran, but the summary call failed: {exc}"}

    return {**blank, "sql": sql, "result": result, "answer": answer}


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "How many customers are in the High risk band?"
    outcome = ask(question)

    print(f"\nQ: {outcome['question']}")
    print(f"\nSQL ({outcome['status']}):\n  {outcome['sql']}")
    if outcome["result"] is not None:
        print(f"\nResult:\n{outcome['result'].head(20).to_string(index=False)}")
    if outcome["answer"]:
        print(f"\nAnswer:\n  {outcome['answer']}")
    if outcome["error"]:
        print(f"\nError:\n  {outcome['error']}")
