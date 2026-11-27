"""Deterministic invented records for local exercises."""

from pathlib import Path

import numpy as np
import pandas as pd

from frip.common.registry import Registry
from frip.platform import TrainingOptions, train

SOURCE = "FRIP synthetic demo (invented data, seed 42)"


def demo_frames():
    rng = np.random.default_rng(42)
    count = 2500
    income = rng.lognormal(11.5, 0.6, count)
    loan = income * rng.lognormal(1.0, 0.8, count)
    external = rng.beta(5, 3, count)
    logits = -2.1 + 0.40 * np.log1p(loan / income) - 2.5 * external
    credit = pd.DataFrame({
        "SK_ID_CURR": np.arange(100000, 100000 + count),
        "AMT_CREDIT": loan,
        "AMT_INCOME_TOTAL": income,
        "AMT_ANNUITY": loan / rng.integers(8, 36, count),
        "AMT_GOODS_PRICE": loan * rng.uniform(0.8, 1.1, count),
        "EXT_SOURCE_2": np.where(rng.random(count) < 0.05, np.nan, external),
        "DAYS_EMPLOYED": -rng.integers(10, 8000, count),
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], count, p=[0.88, 0.12]),
        "NAME_INCOME_TYPE": rng.choice(["Working", "Pensioner", "Commercial associate"], count),
        "TARGET": rng.binomial(1, 1 / (1 + np.exp(-logits))),
    })

    count = 3500
    fraud_label = rng.binomial(1, 0.022, count)
    pca = rng.normal(size=(count, 28))
    pca[:, 1] += 2.3 * fraud_label
    pca[:, 9] -= 1.6 * fraud_label
    fraud = pd.DataFrame(pca, columns=[f"V{i}" for i in range(1, 29)])
    fraud.insert(0, "Time", np.arange(count) // 3)
    fraud["Amount"] = rng.lognormal(3.1 + 0.8 * fraud_label, 1.0, count)
    fraud["Class"] = fraud_label

    transactions = []
    for step in range(600):
        for _ in range(5):
            sender, receiver = rng.choice(100, 2, replace=False)
            transactions.append((step, f"A{sender:03d}", f"A{receiver:03d}", rng.lognormal(4, 0.9), "TRANSFER", 0))
        if step % 18 == 0:
            a, b, c = rng.choice(100, 3, replace=False)
            amount = rng.uniform(2000, 7000)
            transactions.extend([
                (step, f"A{a:03d}", f"A{b:03d}", amount, "TRANSFER", 1),
                (step + 1, f"A{b:03d}", f"A{c:03d}", amount * 0.99, "TRANSFER", 1),
                (step + 2, f"A{c:03d}", f"A{a:03d}", amount * 0.98, "TRANSFER", 1),
            ])
    aml = pd.DataFrame(transactions, columns=["step", "orig_acct", "bene_acct", "amount", "tx_type", "is_sar"])
    aml = aml.sort_values("step", kind="stable").reset_index(drop=True)
    aml["transaction_id"] = range(len(aml))
    return {"credit": credit, "fraud": fraud, "aml": aml}


def run_demo(data_dir: Path, registry: Registry):
    data_dir.mkdir(parents=True, exist_ok=True)
    aml_frame = None
    for domain, frame in demo_frames().items():
        frame.to_csv(data_dir / f"{domain}.csv", index=False)
        if domain == "aml":
            aml_frame = frame
        yield train(domain, frame, registry, TrainingOptions(source=SOURCE, fast=True))
    history = aml_frame[aml_frame["step"] < 590]
    history.to_csv(data_dir / "aml_history.csv", index=False)
    aml_frame[aml_frame["step"] >= 590].to_csv(data_dir / "aml_batch.csv", index=False)
