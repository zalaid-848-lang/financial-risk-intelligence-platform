"""Command-line entry points for the domain workflows."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy.exc import SQLAlchemyError

from frip.common.data import DataError, read_source
from frip.common.registry import ModelUnavailable, Registry
from frip.demo import run_demo
from frip.platform import DOMAINS, TrainingOptions, data_profile, explain, monitor, predict, train


def _parser():
    parser = argparse.ArgumentParser(prog="frip", description="Financial Risk Intelligence Platform")
    parser.add_argument("--model-dir", type=Path, help="Registry directory (default: FRIP_MODEL_DIR or models)")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("profile", "train", "score", "monitor", "explain"):
        sub = commands.add_parser(command)
        sub.add_argument("domain", choices=DOMAINS)
        source = sub.add_mutually_exclusive_group(required=True)
        source.add_argument("--input", help="CSV path or HTTP JSON records endpoint")
        source.add_argument("--table", help="PostgreSQL table via FRIP_DATABASE_URL")
        sub.add_argument("--output", type=Path, help="Write output to a file")
        if command in ("score", "monitor", "explain"):
            sub.add_argument("--history", type=Path, help="Earlier AML transaction CSV")
        if command == "train":
            sub.add_argument("--dataset", required=True, help="Source name, version or provenance link")
            sub.add_argument("--seed", type=int, default=42)
            sub.add_argument("--fast", action="store_true")
            sub.add_argument("--lgd", type=float, default=0.45)
            sub.add_argument("--false-positive-cost", type=float, default=5.0)
            sub.add_argument("--false-negative-cost", type=float, default=100.0)
            sub.add_argument("--aml-alert-fraction", type=float, default=0.02)
    report = commands.add_parser("report")
    report.add_argument("domain", choices=DOMAINS)
    report.add_argument("--output", type=Path)
    demo = commands.add_parser("demo")
    demo.add_argument("--data-dir", type=Path, default=Path("data/demo"))
    return parser


def _write(text, target=None):
    if target is None:
        print(text, end="" if text.endswith("\n") else "\n")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    registry = Registry(args.model_dir)
    try:
        if args.command == "demo":
            for report in run_demo(args.data_dir, registry):
                print(f"{report['domain']}: {report['selected_model']} ({report['version']})")
            return
        if args.command == "report":
            result = registry.report(args.domain)
        else:
            csv_dtype = "string" if args.domain == "aml" else None
            frame = read_source(args.input or "", args.table, csv_dtype=csv_dtype)
            if args.command == "profile":
                result = data_profile(args.domain, frame)
            elif args.command == "train":
                result = train(args.domain, frame, registry, TrainingOptions(
                    source=args.dataset, seed=args.seed, fast=args.fast, lgd=args.lgd,
                    false_positive_cost=args.false_positive_cost,
                    false_negative_cost=args.false_negative_cost,
                    aml_alert_fraction=args.aml_alert_fraction,
                ))
            else:
                artifact = registry.load(args.domain)
                history = read_source(str(args.history), csv_dtype=csv_dtype) if args.history else None
                if args.command == "score":
                    _write(predict(artifact, frame, history).to_csv(index=False), args.output)
                    return
                operation = monitor if args.command == "monitor" else explain
                result = operation(artifact, frame, history)
        _write(json.dumps(result, indent=2, allow_nan=False), args.output)
    except (DataError, ModelUnavailable, OSError) as error:
        print(f"frip: {error}", file=sys.stderr)
        return 1
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError) as error:
        print(f"frip: Could not read the input file: {error}", file=sys.stderr)
        return 1
    except SQLAlchemyError as error:
        print(f"frip: Database read failed ({type(error).__name__}). Check the connection URL and table.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
