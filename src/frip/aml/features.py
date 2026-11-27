"""IBM AMLSim adapter and unsupervised transaction scoring."""

import numpy as np
import pandas as pd

from frip.aml.network import NUMERIC as NUMERIC, transaction_features
from frip.common.data import DataError, binary, chronological_folds, number, require_columns
from frip.common.modeling import AnomalyScorer

NAME = "aml"
LABEL = "is_sar"
REQUIRED = ("time", "sender", "receiver", "amount")
CATEGORICAL = ("transaction_type",)
METRIC = "average_precision"
LIMITATION = (
    "AMLSim labels are synthetic SAR indicators. Models fit unlabeled feature vectors. "
    "Graph state covers only provided history and earlier timestamps in the batch. "
    "Alerts are investigation leads. Amounts are interpreted in one consistent currency."
)
ALIASES = {
    "time": ("time", "step", "timestamp", "tran_timestamp", "transaction_date", "tx_date", "date", "end"),
    "sender": ("sender", "orig_acct", "account_from", "nameorig", "originator_id", "sender_id", "account_id"),
    "receiver": ("receiver", "bene_acct", "account_to", "namedest", "beneficiary_id", "receiver_id", "counter_party_account_num"),
    "amount": ("amount", "base_amt", "transaction_amount", "tx_amount", "txn_amount_orig"),
    "transaction_type": ("transaction_type", "tx_type", "type", "txn_source_type_code"),
    "is_sar": ("is_sar", "issar", "is_laundering", "isfraud"),
    "transaction_id": ("transaction_id", "tx_id", "tran_id", "txn_id"),
}


def normalize(frame):
    lookup = {str(column).strip().lower(): column for column in frame.columns}
    if len(lookup) != len(frame.columns):
        raise DataError("AML has duplicate column names after normalization.")
    chosen = {
        canonical: next((lookup[alias] for alias in aliases if alias in lookup), None)
        for canonical, aliases in ALIASES.items()
    }
    result = pd.DataFrame({key: frame[column] for key, column in chosen.items() if column is not None})
    require_columns(result, REQUIRED)
    time = pd.to_numeric(result["time"], errors="coerce")
    if time.notna().all():
        result["time"] = number(result["time"], required=True, nonnegative=True)
    elif time.notna().any():
        raise DataError("AML time cannot mix simulation steps and dates.")
    else:
        parsed = pd.to_datetime(result["time"], format="ISO8601", errors="coerce", utc=True)
        if parsed.isna().any():
            raise DataError("AML time must be a nonnegative step or ISO date/time.")
        result["time"] = parsed
    for column in ("sender", "receiver"):
        result[column] = result[column].astype("string").str.strip()
        if result[column].isna().any() or result[column].eq("").any():
            raise DataError(f"AML {column} must be nonempty.")
    result["amount"] = number(result["amount"], required=True, nonnegative=True)
    return result


def characteristics(transactions):
    graph = transaction_features(transactions.reset_index(drop=True))
    if "transaction_type" in transactions:
        types = transactions["transaction_type"].astype("string").astype(object)
        graph["transaction_type"] = types.where(types.notna(), np.nan).to_numpy()
    else:
        graph["transaction_type"] = np.nan
    return graph


def features(frame, history=None):
    transactions = normalize(frame)
    if history is None:
        return characteristics(transactions)
    past = normalize(history)
    if pd.api.types.is_datetime64_any_dtype(past["time"]) != pd.api.types.is_datetime64_any_dtype(transactions["time"]):
        raise DataError("AML history and scoring data must use the same time format.")
    if past["time"].max() >= transactions["time"].min():
        raise DataError("AML history must end before the scoring batch starts.")
    combined = pd.concat([past, transactions], ignore_index=True)
    return characteristics(combined).iloc[len(past):].reset_index(drop=True)


def labels(frame):
    transactions = normalize(frame)
    if "transaction_id" in transactions and (
        transactions["transaction_id"].isna().any() or transactions["transaction_id"].duplicated().any()
    ):
        raise DataError("AML transaction IDs must be unique and nonempty when supplied.")
    return binary(transactions[LABEL]) if LABEL in transactions else None


def split(frame, y, seed):
    return chronological_folds(normalize(frame)["time"])


def candidates(y, seed, fast):
    return {kind: AnomalyScorer(kind, seed, fast) for kind in ("isolation_forest", "cluster_distance")}


def output(frame, scores, _):
    transactions = normalize(frame)
    result = transactions[[key for key in (*REQUIRED, "transaction_id") if key in transactions]].copy()
    result["risk_score"] = scores
    return result
