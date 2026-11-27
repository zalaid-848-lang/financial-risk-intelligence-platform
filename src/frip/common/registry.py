"""Versioned local artifacts and atomic promotion metadata."""

import json
import os
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp
from uuid import uuid4

import joblib
import pandas as pd


class ModelUnavailable(FileNotFoundError):
    """A requested trained model is unavailable."""


class Registry:
    def __init__(self, root=None):
        self.root = Path(root or os.environ.get("FRIP_MODEL_DIR", "models"))

    def available(self, domain):
        return (self.root / domain / "active.json").is_file()

    def publish(self, domain, version, artifact, report, preview, card):
        directory = self.root / domain
        versions = directory / "versions"
        versions.mkdir(parents=True, exist_ok=True)
        staging = Path(mkdtemp(prefix=".staging-", dir=versions))
        pointer = directory / f".active-{uuid4().hex}.json"
        try:
            joblib.dump(artifact, staging / "model.joblib", compress=3)
            self._json(staging / "report.json", report)
            preview.to_csv(staging / "holdout_preview.csv", index=False)
            (staging / "model_card.md").write_text(card, encoding="utf-8")
            staging.rename(versions / version)
            self._json(pointer, {"version": version})
            os.replace(pointer, directory / "active.json")
        finally:
            if staging.is_dir():
                rmtree(staging)
            pointer.unlink(missing_ok=True)

    def _active_path(self, domain):
        try:
            active = json.loads((self.root / domain / "active.json").read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise ModelUnavailable(f"No trained {domain} model. Run frip train {domain} or frip demo.") from error
        return self.root / domain / "versions" / active["version"]

    def load(self, domain):
        """Load only artifacts created locally or obtained from a trusted source."""
        return joblib.load(self._active_path(domain) / "model.joblib")

    def bundle(self, domain):
        directory = self._active_path(domain)
        return (
            json.loads((directory / "report.json").read_text(encoding="utf-8")),
            pd.read_csv(directory / "holdout_preview.csv"),
            (directory / "model_card.md").read_text(encoding="utf-8"),
        )

    def report(self, domain):
        directory = self._active_path(domain)
        return json.loads((directory / "report.json").read_text(encoding="utf-8"))

    @staticmethod
    def _json(path, value):
        path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
