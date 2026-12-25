"""Execute SQL queries and score predictions with execution accuracy."""

import sqlite3
import time
from collections import Counter
from itertools import product
from pathlib import Path


def execute_query(db_path: str, query: str, timeout: float = 5) -> tuple:
    """Run a read-only query. Returns ("ok", rows), ("error", message) or ("timeout", None)."""
    deadline = time.monotonic() + timeout
    conn = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode(errors="ignore")

    def authorizer(action, arg1, arg2, db_name, source):
        allowed = [sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE]
        return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY

    conn.set_authorizer(authorizer)
    conn.set_progress_handler(lambda: time.monotonic() > deadline, 10000)

    try:
        cursor = conn.execute(query)

        # empty and comment-only statements run without error but give no result set
        if cursor.description is None:
            return "error", "Query returned no result set"

        return "ok", cursor.fetchall()
    except Exception as e:
        if time.monotonic() > deadline:
            return "timeout", None
        return "error", str(e)
    finally:
        conn.close()


def compare_results(reference: list, prediction: list, order_matters: bool = False) -> bool:
    """Check if two execution results are equivalent (duplicates, row order and column order)."""
    # Adapted from result_eq in the Spider test-suite evaluation:
    # https://github.com/taoyds/test-suite-sql-eval/blob/master/exec_eval.py
    # It is a simplified version and not an exact reimplementation.

    # most results are identical, no need to look for a column permutation
    if order_matters and reference == prediction:
        return True
    if not order_matters and Counter(reference) == Counter(prediction):
        return True

    if len(reference) == 0 and len(prediction) == 0:
        return True
    if len(reference) != len(prediction):
        return False
    num_cols = len(reference[0])
    if len(prediction[0]) != num_cols:
        return False

    def column(rows, i):
        return Counter(row[i] for row in rows)

    # for each reference column, the prediction columns with the same values
    candidates = [[j for j in range(num_cols) if column(prediction, j) == column(reference, i)]
                  for i in range(num_cols)]

    for perm in product(*candidates):
        if len(set(perm)) < num_cols:
            continue
        permuted = [tuple(row[j] for j in perm) for row in prediction]
        if order_matters:
            if reference == permuted:
                return True
        elif Counter(reference) == Counter(permuted):
            return True
    return False


def evaluate_prediction(db_path: str, reference_sql: str, predicted_sql: str,
                        prediction_db_path: str | None = None) -> dict:
    """Score a prediction: 1 if it returns the reference result, 0 otherwise, None if the reference fails."""
    ref_status, reference = execute_query(db_path, reference_sql)
    if ref_status != "ok":
        return {"score": None, "status": "reference_" + ref_status}

    pred_status, prediction = execute_query(prediction_db_path or db_path, predicted_sql)
    if pred_status != "ok":
        return {"score": 0, "status": pred_status}

    order_matters = "order by" in reference_sql.lower()
    if compare_results(reference, prediction, order_matters):
        return {"score": 1, "status": "correct"}
    return {"score": 0, "status": "wrong_result"}


def make_renamed_db(db_path: str, mapping: dict, new_path: str) -> None:
    """Copy a database and rename its tables ({new name: original name}). The original is not modified."""
    quote = lambda name: '"' + name.replace('"', '""') + '"'

    source = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    renamed = sqlite3.connect(new_path)
    try:
        source.backup(renamed)

        # two steps, so a new name can't collide with an existing table
        for i, table in enumerate(mapping.values()):
            renamed.execute(f"ALTER TABLE {quote(table)} RENAME TO {quote(f'tmp_rename_{i}')}")
        for i, new_name in enumerate(mapping):
            renamed.execute(f"ALTER TABLE {quote(f'tmp_rename_{i}')} RENAME TO {quote(new_name)}")
        renamed.commit()
    finally:
        source.close()
        renamed.close()
