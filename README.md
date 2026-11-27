# Financial Risk Intelligence Platform

FRIP combines three independent financial risk models with a shared Python training, validation, scoring and monitoring workflow. Run a single domain from the command line or review all three in the Streamlit dashboard.

| Domain | Dataset | Models and outputs |
| --- | --- | --- |
| Credit risk | [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data) | Logistic regression, Random Forest and XGBoost. Calibrated probability of default (PD), expected loss and SHAP. |
| Payment fraud | [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | Weighted Random Forest and XGBoost, plus Isolation Forest. Risk scores, cost-sensitive thresholds and chronological testing. |
| AML | [IBM AMLSim](https://github.com/IBM/AMLSim) | NetworkX features, Isolation Forest and K-means distance. Suspicious-activity ranking, account links and optional SAR-based evaluation. |

## Run locally

In PowerShell with Python 3.11–3.14:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\frip.exe demo
```

The demo creates invented records and trains all three domains. Use a dedicated registry on subsequent demo runs if you already have trained models. The active model is updated per domain after successful training.

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboards/app.py
```

In a second terminal, start FastAPI:

```powershell
.\.venv\Scripts\python.exe -m uvicorn frip.api:app --host 127.0.0.1 --port 8000
```

The dashboard is at [localhost:8501](http://localhost:8501). The OpenAPI UI is at [localhost:8000/docs](http://localhost:8000/docs). The local services assume trusted operators and datasets.

## Train with the selected datasets

**Credit.** Join the Kaggle competition, accept the rules, and place `application_train.csv` in `data/credit_risk/`. Credit uses the application table and the source definition of serious payment difficulties. Provide empirical `LGD` (0–1) and `EAD` on a scoring row when available. Otherwise, the model uses the configured LGD and the requested credit amount as the EAD proxy. Expected loss is `PD × LGD × EAD`, expressed in the same unit as EAD.

**Fraud.** Extract `creditcard.csv` to `data/fraud_detection/`. Training requires `Time`, `Amount`, `V1`–`V28` and `Class`. The example threshold assumes a cost of 5 per false positive and 100 per missed fraud. Use operating costs when benchmarking your scenario.

**AML.** Use the master branch and the simulator dependencies described in IBM's README. Run its transaction graph generator, Java build and simulation, then `python3 scripts/convert_logs.py conf.json`. Place the all-transactions export in `data/aml/transactions.csv`. The 1K export uses `tran_id,orig_acct,bene_acct,tx_type,base_amt,tran_timestamp,is_sar`. The included adapter also accepts `time,sender,receiver,amount` with optional `transaction_type,is_sar,transaction_id`. The small upstream `sample/outputs/tx.csv` uses an older schema and lacks SAR labels. Its `end` field supplies the available time and each export row is treated as one observation. [AMLSim setup and citation](https://github.com/IBM/AMLSim#introduction-for-running-amlsim)

Commands below use `frip` from the activated environment:

```powershell
.\.venv\Scripts\Activate.ps1
frip train credit --input data/credit_risk/application_train.csv --dataset "Kaggle Home Credit Default Risk" --lgd 0.45
frip train fraud --input data/fraud_detection/creditcard.csv --dataset "Kaggle ULB Credit Card Fraud Detection v3" --false-positive-cost 5 --false-negative-cost 100
frip train aml --input data/aml/transactions.csv --dataset "IBM AMLSim 1K export"
```

Use an earlier-history CSV for AML inference so the graph can recover existing account connections. It must end before the scoring batch begins. Transactions that share a timestamp read the same prior graph.

```powershell
frip profile credit --input data/demo/credit.csv
frip score credit --input data/demo/credit.csv --output reports/generated/credit_scores.csv
frip score aml --input data/demo/aml_batch.csv --history data/demo/aml_history.csv
frip monitor aml --input data/demo/aml_batch.csv --history data/demo/aml_history.csv
frip report fraud --output reports/generated/fraud_report.json
```

Use `frip explain credit --input application.csv` for local SHAP values on up to 20 rows. `--input` also accepts an HTTP endpoint returning a JSON array of records. For a database source, set `FRIP_DATABASE_URL` to a SQLAlchemy connection URL such as `postgresql+psycopg://user:password@localhost/risk` and use `--table public.applications`. The EDA notebooks under `notebooks/` use the selected dataset when it exists and use the demo CSV as a fallback.

## API

All paths use one of `credit`, `fraud` or `aml` as the domain.

| Method and path | Response |
| --- | --- |
| GET `/health` | Active models by domain |
| GET `/v1/{domain}/report` | Version, holdout performance, data quality and limitations |
| POST `/v1/{domain}/score` | Model version, scores and flags |
| POST `/v1/{domain}/monitor` | Numeric population stability index (PSI) and alert volume |
| POST `/v1/{domain}/explain` | Model version and local SHAP values |

Example body for `POST /v1/credit/score`:

```json
{"records":[{"SK_ID_CURR":100001,"AMT_CREDIT":450000,"AMT_INCOME_TOTAL":175000,"EXT_SOURCE_2":0.62}]}
```

AML endpoints accept `history` as an optional second array. Each score and monitor call accepts up to 2,000 observations and 25,000 history rows. Explanations accept up to 20 observations.

## Evaluation and deployment

The preprocessor fits on each domain's training fold. Credit has separate folds for fitting, calibration, model selection and testing. Fraud and AML use chronological folds and keep equal timestamps together. AML graph features use only past events. [Validation and monitoring details](reports/README.md) · [Dataset benchmark](reports/benchmark.md)

Models, holdout previews and model cards live under `models/<domain>/versions/<version>/`. Set `FRIP_MODEL_DIR` or pass `frip --model-dir PATH` to choose a different registry. Keep downloaded data and generated models outside Git.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
docker compose run --build --rm demo
docker compose up --build
```

Compose binds both services locally and saves models in a shared volume. The portfolio demo uses local data and requires independent validation and access controls for operational deployment.
