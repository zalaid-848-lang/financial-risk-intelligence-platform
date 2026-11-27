# Reports and governance

Each training run writes a versioned model card, holdout report and scored preview to the model registry. The JSON report includes source provenance, data quality, fold sizes, candidate validation metrics, threshold policy and holdout results. Use `frip report` to export a report.

## Validation scope

| Domain | Candidate selection | Decision threshold | Holdout review |
| --- | --- | --- | --- |
| Credit | Lowest validation Brier score after separate sigmoid calibration | Best validation F1 | Discrimination, calibration, confusion matrix and expected-loss scenario |
| Fraud | Highest validation average precision | Lowest validation false-positive and false-negative cost | Average precision, recall, precision, F1, three chronological windows and scenario cost |
| AML with SAR labels | Highest validation average precision | Best validation F1 | Ranking, alert rate, network and three chronological windows |
| AML without labels | Isolation Forest default | Validation anomaly-score quantile | Alert rate, network and three chronological windows |

Average precision summarizes the precision–recall curve with recall-weighted precision. PR-AUC uses trapezoidal integration. The report includes the holdout positive rate when labels exist. Threshold ties are resolved by selecting the smaller number of alerts. AML also uses the validation score quantile when validation labels cover a single class. Ties can move realized alert volume above its target.

## Monitoring and review

- Record the dataset source and the registry version whenever comparing runs.
- Review train-versus-window PSI and alert volumes. Supplement drift with outcome-based checks when labels arrive.
- Review credit PD calibration on recent outcomes, subgroup outcomes where permitted, and separate empirical LGD and EAD estimates before any lending application.
- Review fraud costs with the operating team and AML cases with investigators. Threshold adjustments require another holdout or prospective validation.
- Keep the registry private. Pickle-based joblib artifacts can execute code during load. Reports can contain application IDs or AML account identifiers in previews. The SHAP background contains a small transformed training sample.
