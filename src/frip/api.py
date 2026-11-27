"""Local FastAPI service for versioned scoring, explanations, and monitoring."""

import json
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from frip.common.data import DataError
from frip.common.registry import ModelUnavailable, Registry
from frip.platform import DOMAINS, explain, monitor, predict

Domain = Literal["credit", "fraud", "aml"]
Cell = str | int | float | bool | None


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    records: list[dict[str, Cell]] = Field(min_length=1, max_length=2000)
    history: list[dict[str, Cell]] | None = Field(default=None, min_length=1, max_length=25000)


def create_app(registry=None):
    registry = registry or Registry()
    app = FastAPI(title="Financial Risk Intelligence Platform", version="0.1.0")

    @app.get("/health")
    def health():
        return {"service": "frip", "models": {key: registry.available(key) for key in DOMAINS}}

    @app.get("/v1/{domain}/report")
    def model_report(domain: Domain):
        try:
            return registry.report(domain)
        except ModelUnavailable as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    def run(domain, batch, operation):
        try:
            artifact = registry.load(domain)
            frame = pd.DataFrame(batch.records)
            history = pd.DataFrame(batch.history) if batch.history else None
            return artifact, operation(artifact, frame, history)
        except ModelUnavailable as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except DataError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.post("/v1/{domain}/score")
    def score(domain: Domain, batch: Batch):
        artifact, rows = run(domain, batch, predict)
        return {"version": artifact["version"], "results": json.loads(rows.to_json(orient="records", date_format="iso"))}

    @app.post("/v1/{domain}/monitor")
    def drift(domain: Domain, batch: Batch):
        _, result = run(domain, batch, monitor)
        return result

    @app.post("/v1/{domain}/explain")
    def explain_batch(domain: Domain, batch: Batch):
        artifact, contributions = run(domain, batch, explain)
        return {"version": artifact["version"], "explanations": contributions}

    return app


app = create_app()
