"""Point-in-time application features and expected-loss calculations."""

import pandas as pd
from sklearn.model_selection import train_test_split

from frip.common.data import DataError, binary, number, require_columns
from frip.common.modeling import classifiers

NAME = "credit"
LABEL = "TARGET"
REQUIRED = ("AMT_CREDIT", "AMT_INCOME_TOTAL")
AMOUNTS = (*REQUIRED, "AMT_ANNUITY", "AMT_GOODS_PRICE")
OPTIONAL_NUMERIC = (
    "CNT_CHILDREN", "CNT_FAM_MEMBERS", "DAYS_BIRTH", "DAYS_EMPLOYED", "EXT_SOURCE_1",
    "EXT_SOURCE_2", "EXT_SOURCE_3", "REGION_RATING_CLIENT",
)
NUMERIC = (*AMOUNTS, *OPTIONAL_NUMERIC, "credit_to_income", "annuity_to_income", "credit_to_goods")
CATEGORICAL = (
    "NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
    "NAME_HOUSING_TYPE", "NAME_FAMILY_STATUS", "OCCUPATION_TYPE",
)
METRIC = "brier_score"
LIMITATION = (
    "Home Credit TARGET is the source's serious-payment-difficulty indicator. "
    "Application dates are unavailable and this holdout is stratified by label. "
    "LGD is an input or assumption. Application credit amount is an EAD proxy. "
    "Identifiers and CODE_GENDER are excluded. Age and other application features may need fairness review."
)


def features(frame, history=None):
    if history is not None:
        raise DataError("Only AML uses transaction history.")
    require_columns(frame, REQUIRED)
    values = pd.DataFrame(index=frame.index)
    for column in (*AMOUNTS, *OPTIONAL_NUMERIC):
        values[column] = (
            number(frame[column], nonnegative=column in AMOUNTS)
            if column in frame else float("nan")
        )
    values["DAYS_EMPLOYED"] = values["DAYS_EMPLOYED"].mask(values["DAYS_EMPLOYED"] == 365243)
    income = values["AMT_INCOME_TOTAL"].where(values["AMT_INCOME_TOTAL"] > 0)
    goods = values["AMT_GOODS_PRICE"].where(values["AMT_GOODS_PRICE"] > 0)
    values["credit_to_income"] = (values["AMT_CREDIT"] / income).replace(float("inf"), float("nan"))
    values["annuity_to_income"] = (values["AMT_ANNUITY"] / income).replace(float("inf"), float("nan"))
    values["credit_to_goods"] = (values["AMT_CREDIT"] / goods).replace(float("inf"), float("nan"))
    for column in CATEGORICAL:
        raw = frame[column] if column in frame else pd.Series(index=frame.index, dtype=object)
        values[column] = raw.astype("string").astype(object).where(raw.notna(), float("nan"))
    return values


def labels(frame):
    require_columns(frame, (LABEL,))
    if "SK_ID_CURR" in frame and (
        frame["SK_ID_CURR"].isna().any() or frame["SK_ID_CURR"].duplicated().any()
    ):
        raise DataError("Training requires one row per SK_ID_CURR.")
    return binary(frame[LABEL])


def split(frame, y, seed):
    try:
        remaining, test = train_test_split(frame.index.to_numpy(), test_size=0.20, random_state=seed, stratify=y)
        remaining, validation = train_test_split(
            remaining, test_size=0.25, random_state=seed, stratify=y.iloc[remaining],
        )
        train, calibration = train_test_split(
            remaining, test_size=1 / 6, random_state=seed, stratify=y.iloc[remaining],
        )
    except ValueError as error:
        raise DataError(f"Credit needs enough examples of both classes for four stratified folds: {error}") from error
    return {"train": train, "calibration": calibration, "validation": validation, "test": test}


def candidates(y, seed, fast):
    return classifiers(y, seed, weighted=False, fast=fast)


def loss_inputs(frame, assumed_lgd):
    lgd = number(frame["LGD"], nonnegative=True) if "LGD" in frame else pd.Series(float("nan"), index=frame.index)
    if lgd.gt(1).any():
        raise DataError("LGD must be between 0 and 1.")
    ead = number(frame["EAD"], nonnegative=True) if "EAD" in frame else pd.Series(float("nan"), index=frame.index)
    return pd.DataFrame({
        "lgd": lgd.fillna(assumed_lgd),
        "lgd_source": lgd.notna().map({True: "provided", False: "portfolio_assumption"}),
        "ead": ead.fillna(number(frame["AMT_CREDIT"], nonnegative=True)),
        "ead_source": ead.notna().map({True: "provided", False: "application_credit_amount"}),
    })


def output(frame, scores, assumed_lgd):
    result = loss_inputs(frame, assumed_lgd)
    if "SK_ID_CURR" in frame:
        result["application_id"] = frame["SK_ID_CURR"]
    result["pd"] = scores
    result["expected_loss"] = result["pd"] * result["lgd"] * result["ead"]
    return result
