# Dataset benchmark

## Payment fraud

The ULB Credit Card Fraud Detection v3 dataset contains 284,807 transactions. The chronological test set had 56,962 transactions, including 75 frauds. Validation average precision selected Random Forest. The decision threshold was chosen on validation data for the assumed costs of 5 per false positive and 100 per missed fraud.

| Holdout measure | Result |
| --- | ---: |
| Average precision | 0.8145 |
| PR-AUC | 0.8147 |
| ROC AUC | 0.9397 |
| Precision | 58.10% |
| Recall | 81.33% |
| F1 | 0.6778 |
| True positives | 61 |
| False positives | 44 |
| Missed fraud cases | 14 |
| Scenario cost | 1,620 |
| Scenario cost with no alerts | 7,500 |

Source: [Kaggle ULB Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## AML

IBM's upstream sample has 45 rows with no transaction-level SAR labels. The adapter trained on 27 rows, selected an alert cutoff on 9 rows, and evaluated the pipeline on the final 9 rows. The test covers CSV normalization, ordered account-graph construction, scoring and alert output. The small sample and tied anomaly scores limit the value of the alert-rate estimate. The demo provides a separate labeled synthetic run.

Source: [IBM AMLSim sample transaction export](https://github.com/IBM/AMLSim/blob/master/sample/outputs/tx.csv)

## Credit risk

The demo validates the training and scoring workflow on invented applications. A benchmark on Home Credit requires accessing the Kaggle competition and placing `application_train.csv` in `data/credit_risk/`. The synthetic run supplies no estimate of Home Credit performance.

Source: [Kaggle Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data)
