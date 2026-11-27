"""Regression tests for leakage, financial calculations, and service integration."""

import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from frip.aml.features import features as aml_features
from frip.aml.features import normalize
from frip.api import create_app
from frip.common.data import DataError, chronological_folds, read_source
from frip.common.evaluation import threshold_for
from frip.common.registry import Registry
from frip.demo import SOURCE, demo_frames
from frip.platform import TrainingOptions, explain, monitor, predict, train


@pytest.fixture(scope="module")
def datasets():
    return demo_frames()


@pytest.fixture(scope="module")
def trained(tmp_path_factory, datasets):
    registry = Registry(tmp_path_factory.mktemp("frip-models"))
    for domain, data in datasets.items():
        train(domain, data, registry, TrainingOptions(source=SOURCE, fast=True))
    return registry


def test_chronological_split_does_not_divide_equal_timestamps():
    time = pd.Series(np.repeat(np.arange(10), 3)).sample(frac=1, random_state=42).reset_index(drop=True)
    folds = chronological_folds(time)
    assert time.iloc[folds["train"]].max() < time.iloc[folds["validation"]].min()
    assert time.iloc[folds["validation"]].max() < time.iloc[folds["test"]].min()
    assert sum(map(len, folds.values())) == len(time)


def test_aml_uses_strictly_prior_network_and_matches_history_replay():
    rows = pd.DataFrame({
        "time": [1, 2, 3, 3, 4],
        "sender": ["B", "C", "A", "A", "A"],
        "receiver": ["C", "A", "B", "B", "B"],
        "amount": [10, 10, 10, 10, 10],
    })
    combined = aml_features(rows)
    assert combined["two_hop_return_paths"].tolist() == [0, 0, 1, 1, 1]
    assert combined["prior_pair_count"].tolist() == [0, 0, 0, 0, 2]
    pd.testing.assert_frame_equal(
        combined.iloc[2:].reset_index(drop=True), aml_features(rows.iloc[2:], rows.iloc[:2])
    )
    with pytest.raises(DataError, match="must end before"):
        aml_features(rows.iloc[3:], rows.iloc[:3])


def test_ibm_1k_aliases_support_iso_timestamp_and_omit_alert_id():
    frame = pd.DataFrame([{
        "tran_id": "a", "orig_acct": "001", "bene_acct": "002", "base_amt": 260,
        "tx_type": "TRANSFER", "tran_timestamp": "2017-01-01", "is_sar": "true", "alert_id": "seen",
    }])
    normalized = normalize(frame)
    assert normalized.loc[0, "sender"] == "001"
    assert normalized.loc[0, "time"].isoformat().startswith("2017-01-01")
    assert "alert_id" not in normalized


def test_fraud_threshold_minimizes_validation_cost_with_ties():
    labels = [1, 0, 1, 0]
    scores = np.array([0.8, 0.8, 0.7, 0.2])
    threshold = threshold_for(labels, scores, alert_fraction=0.02, costs={"false_positive": 5, "false_negative": 100})
    assert threshold == 0.7
    assert (scores >= threshold).tolist() == [True, True, True, False]


def test_credit_expected_loss_and_registry(trained, datasets):
    report, preview, card = trained.bundle("credit")
    assert set(report["fold_sizes"]) == {"train", "calibration", "validation", "test"}
    assert len(report["validation"]) == 3 and len(preview) == 200
    assert report["version"] in card
    frame = datasets["credit"].head(2).assign(LGD=[0.2, np.nan], EAD=[250.0, np.nan])
    output = predict(trained.load("credit"), frame)
    assert output["pd"].between(0, 1).all()
    assert output["lgd"].tolist() == [0.2, 0.45]
    assert output["ead"].tolist() == [250, frame.iloc[1]["AMT_CREDIT"]]
    assert np.allclose(output["expected_loss"], output["pd"] * output["lgd"] * output["ead"])


def test_unlabelled_aml_still_trains_and_reports(tmp_path, datasets):
    report = train("aml", datasets["aml"].drop(columns="is_sar"), Registry(tmp_path), TrainingOptions(source=SOURCE, fast=True))
    assert report["selection_metric"] == "isolation_forest_default"
    assert report["threshold_objective"] == "validation_score_quantile"
    assert "roc_auc" not in report["test"]


def test_model_api_and_shap(trained, datasets):
    client = TestClient(create_app(trained))
    assert client.get("/health").json()["models"] == {"credit": True, "fraud": True, "aml": True}
    assert client.get("/v1/fraud/report").status_code == 200
    payload = {"records": [{"AMT_CREDIT": 40000, "AMT_INCOME_TOTAL": 50000}]}
    response = client.post("/v1/credit/score", json=payload)
    assert response.status_code == 200
    score = response.json()["results"][0]["pd"]
    response = client.post("/v1/credit/explain", json=payload)
    assert response.status_code == 200
    row = response.json()["explanations"][0]
    assert math.isclose(row["score"], score, abs_tol=1e-9)
    assert math.isclose(row["score"], row["base_value"] + sum(row["contributions"].values()), abs_tol=1e-9)
    assert client.post("/v1/fraud/score", json=payload).status_code == 422
    drift = client.post("/v1/credit/monitor", json=payload).json()
    assert drift["scoring"]["rows"] == 1 and drift["drift"]
    assert len(explain(trained.load("fraud"), datasets["fraud"].head(1))) == 1


def test_drift_detects_shift(trained, datasets):
    artifact = trained.load("credit")
    shifted = datasets["credit"].assign(AMT_INCOME_TOTAL=9e12)
    result = monitor(artifact, shifted)
    entries = {item["feature"]: item for item in result["drift"]}
    assert entries["AMT_INCOME_TOTAL"]["review"]


def test_sql_ingestion_via_sqlalchemy(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'risk.sqlite').as_posix()}"
    engine = create_engine(url)
    expected = pd.DataFrame({"AMT_CREDIT": [200.0], "AMT_INCOME_TOTAL": [500.0]})
    expected.to_sql("applications", engine, index=False)
    engine.dispose()
    monkeypatch.setenv("FRIP_DATABASE_URL", url)
    pd.testing.assert_frame_equal(expected, read_source("", "applications"))
