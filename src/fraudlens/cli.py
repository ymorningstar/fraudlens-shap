"""Command-line interface for generation, training, scoring, and explanations."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import numpy as np
import pandas as pd

from . import __version__
from .data import SimulationConfig, generate_transactions, load_transactions, write_dataset
from .explain import explain_local, global_importance
from .features import build_features
from .metrics import Evaluation, evaluate, risk_band
from .model import load_model, metadata_path, predict_scores, save_model, train_model
from .report import render_report, write_report
from .splits import TemporalSplit, temporal_split


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, default=str))


def _pipeline(data_path: str) -> tuple[pd.DataFrame, pd.DataFrame, TemporalSplit]:
    raw = load_transactions(data_path)
    features, meta = build_features(raw)
    return features, meta, temporal_split(meta)


def _labels(meta: pd.DataFrame) -> np.ndarray:
    return np.asarray(meta["is_fraud"].to_numpy(), dtype=np.int64)


def _metric_lines(evaluation: Evaluation) -> list[str]:
    return [
        f"threshold (validation F1): {evaluation.threshold:.4f}",
        f"PR-AUC: {evaluation.average_precision:.4f}",
        f"ROC-AUC: {evaluation.roc_auc:.4f}",
        f"Brier: {evaluation.brier:.4f}",
        f"precision: {evaluation.precision:.4f}",
        f"recall: {evaluation.recall:.4f}",
        f"alerts: {evaluation.alerts} ({evaluation.support} frauds in window)",
    ]


def command_generate(args: argparse.Namespace) -> int:
    config = SimulationConfig(
        accounts=args.accounts,
        days=args.days,
        seed=args.seed,
        target_fraud_rate=args.fraud_rate,
    )
    frame = generate_transactions(config)
    target = write_dataset(frame, args.out)
    payload = {
        "path": str(target),
        "rows": len(frame),
        "accounts": config.accounts,
        "days": config.days,
        "seed": config.seed,
        "frauds": int(frame["is_fraud"].sum()),
        "fraud_rate": round(float(frame["is_fraud"].mean()), 6),
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"wrote {len(frame):,} transactions to {target}")
        print(f"accounts: {config.accounts:,} | days: {config.days} | seed: {config.seed}")
        print(
            f"frauds: {int(frame['is_fraud'].sum()):,} "
            f"({float(frame['is_fraud'].mean()):.2%})"
        )
    return 0


def command_train(args: argparse.Namespace) -> int:
    features, meta, split = _pipeline(args.data)
    labels = _labels(meta)
    bundle = train_model(
        features[split.train],
        labels[split.train],
        features[split.validation],
        labels[split.validation],
        backend=args.backend,
        seed=args.seed,
    )
    path = save_model(bundle, args.model)
    scores = predict_scores(bundle, features[split.test])
    evaluation = evaluate(labels[split.test], scores, bundle.threshold)
    payload = {
        "model": str(path),
        "metadata": str(metadata_path(path)),
        "backend": bundle.backend,
        "seed": args.seed,
        "split": split.describe(),
        "validation": bundle.metadata["validation"],
        "test": evaluation.as_dict(),
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"model saved: {path}")
        print(f"metadata: {metadata_path(path)}")
        print(f"backend: {bundle.backend} | seed: {args.seed}")
        print(
            "split: "
            + " | ".join(
                f"{name} {count['rows']:,} rows / {count['fraud']} fraud"
                for name, count in split.counts.items()
            )
        )
        print("held-out test window:")
        for line in _metric_lines(evaluation):
            print(f"  {line}")
    return 0


def command_evaluate(args: argparse.Namespace) -> int:
    bundle = load_model(args.model)
    features, meta, split = _pipeline(args.data)
    labels = _labels(meta)
    scores = predict_scores(bundle, features[split.test])
    evaluation = evaluate(labels[split.test], scores, bundle.threshold)
    at_half = evaluate(labels[split.test], scores, 0.5)
    payload = {
        "model": str(args.model),
        "backend": bundle.backend,
        "threshold": bundle.threshold,
        "split": split.describe(),
        "test": evaluation.as_dict(),
        "at_0_5": at_half.as_dict(),
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"model: {args.model} ({bundle.backend})")
        print("at the stored threshold:")
        for line in _metric_lines(evaluation):
            print(f"  {line}")
        print(
            "at 0.5: "
            f"PR-AUC {at_half.average_precision:.4f} | precision {at_half.precision:.4f} | "
            f"recall {at_half.recall:.4f}"
        )
        one = evaluation.top_fractions["top_1%"]
        five = evaluation.top_fractions["top_5%"]
        print(
            "queue precision at top 1%: "
            f"{one['precision']:.4f} (recall {one['recall']:.4f}) | "
            f"top 5%: {five['precision']:.4f} (recall {five['recall']:.4f})"
        )
    return 0


def command_score(args: argparse.Namespace) -> int:
    bundle = load_model(args.model)
    features, meta, _ = _pipeline(args.data)
    scores = predict_scores(bundle, features)
    frame = meta.copy()
    frame["score"] = scores
    frame["band"] = [risk_band(float(score), bundle.threshold) for score in scores]
    alerts = int((scores >= bundle.threshold).sum())
    if args.band:
        frame = frame.loc[frame["band"] == args.band]
    frame = frame.sort_values("score", ascending=False).head(args.limit)
    records = []
    for row in frame.itertuples(index=False):
        record: dict[str, Any] = {
            "txn_id": str(row.txn_id),
            "account_id": str(row.account_id),
            "timestamp": str(row.timestamp),
            "amount_usd": float(row.amount_usd),
            "score": round(float(row.score), 6),
            "band": str(row.band),
        }
        if args.explain:
            explanation = explain_local(bundle, features, meta, str(row.txn_id), top=args.reasons)
            record["reasons"] = explanation.top
        records.append(record)
    payload = {
        "model": str(args.model),
        "threshold": bundle.threshold,
        "rows_scored": len(meta),
        "alerts": alerts,
        "displayed": len(records),
        "explained": bool(args.explain),
        "transactions": records,
    }
    if args.json:
        _print_json(payload)
    else:
        print(
            f"scored {len(meta):,} transactions | threshold {bundle.threshold:.4f} | "
            f"{alerts:,} alerts"
        )
        print(f"{'score':>8}  {'band':<6}  {'txn':<10}  {'amount':>10}  timestamp")
        for row in records:
            print(
                f"{row['score']:>8.4f}  {row['band']:<6}  {row['txn_id']:<10}  "
                f"${row['amount_usd']:>9,.2f}  {row['timestamp']}"
            )
            if args.explain:
                for item in row["reasons"]:
                    print(f"          why: {item['feature']}: {item['effect']}")
    return 0


def command_explain(args: argparse.Namespace) -> int:
    bundle = load_model(args.model)
    features, meta, _ = _pipeline(args.data)
    explanation = explain_local(bundle, features, meta, args.txn_id, top=args.top)
    payload = {
        "model": str(args.model),
        "backend": bundle.backend,
        **explanation.as_dict(),
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"transaction: {explanation.txn_id}")
        print(f"score: {explanation.probability:.4f}")
        print(
            f"margin: {explanation.margin:.4f} log-odds "
            f"(base {explanation.base_value:.4f} + contributions)"
        )
        print("top reasons:")
        for item in explanation.top:
            print(
                f"  {item['feature']} = {item['value']}: {item['effect']}"
            )
    return 0


def command_report(args: argparse.Namespace) -> int:
    bundle = load_model(args.model)
    features, meta, split = _pipeline(args.data)
    labels = _labels(meta)
    scores = predict_scores(bundle, features[split.test])
    evaluation = evaluate(labels[split.test], scores, bundle.threshold)
    importance = global_importance(bundle, features[split.test])
    order = np.argsort(scores)[::-1][: args.limit]
    test_meta = meta[split.test]
    alerts: list[tuple[dict[str, Any], float, Any]] = []
    for position in order:
        row = test_meta.iloc[int(position)]
        txn_id = str(row["txn_id"])
        explanation = explain_local(bundle, features, meta, txn_id, top=3)
        alerts.append(
            (
                {
                    "txn_id": txn_id,
                    "timestamp": str(row["timestamp"]),
                    "amount_usd": float(row["amount_usd"]),
                },
                float(scores[int(position)]),
                explanation,
            )
        )
    content = render_report(
        bundle,
        evaluation,
        importance,
        alerts,
        split.describe(),
        source=str(args.data),
    )
    target = write_report(args.out, content)
    if args.json:
        _print_json({"report": str(target), "alerts_explained": len(alerts)})
    else:
        print(f"report written: {target}")
        print(f"alerts explained: {len(alerts)} | threshold: {bundle.threshold:.4f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fraudlens",
        description="Card-not-present fraud scoring with causal features and SHAP reasons.",
    )
    parser.add_argument("--version", action="version", version=f"fraudlens {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="simulate a labelled transaction dataset")
    generate.add_argument("--out", default="data/transactions.csv")
    generate.add_argument("--accounts", type=int, default=8000)
    generate.add_argument("--days", type=int, default=180)
    generate.add_argument("--seed", type=int, default=7)
    generate.add_argument("--fraud-rate", type=float, default=0.022)
    generate.add_argument("--json", action="store_true")
    generate.set_defaults(handler=command_generate)

    train = subparsers.add_parser("train", help="train and persist a model on a temporal split")
    train.add_argument("--data", required=True)
    train.add_argument("--model", default="artifacts/model.txt")
    train.add_argument("--backend", choices=("lightgbm", "xgboost"), default="lightgbm")
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--json", action="store_true")
    train.set_defaults(handler=command_train)

    evaluate_command = subparsers.add_parser("evaluate", help="evaluate a saved model")
    evaluate_command.add_argument("--data", required=True)
    evaluate_command.add_argument("--model", required=True)
    evaluate_command.add_argument("--json", action="store_true")
    evaluate_command.set_defaults(handler=command_evaluate)

    score = subparsers.add_parser("score", help="score transactions and list the riskiest")
    score.add_argument("--data", required=True)
    score.add_argument("--model", required=True)
    score.add_argument("--limit", type=int, default=10)
    score.add_argument("--band", choices=("high", "medium", "low"))
    score.add_argument("--explain", action="store_true", help="attach SHAP reasons")
    score.add_argument("--reasons", type=int, default=3)
    score.add_argument("--json", action="store_true")
    score.set_defaults(handler=command_score)

    explain = subparsers.add_parser("explain", help="explain one transaction with TreeSHAP")
    explain.add_argument("--data", required=True)
    explain.add_argument("--model", required=True)
    explain.add_argument("--txn-id", required=True)
    explain.add_argument("--top", type=int, default=6)
    explain.add_argument("--json", action="store_true")
    explain.set_defaults(handler=command_explain)

    report = subparsers.add_parser("report", help="write a self-contained HTML review report")
    report.add_argument("--data", required=True)
    report.add_argument("--model", required=True)
    report.add_argument("--out", default="reports/report.html")
    report.add_argument("--limit", type=int, default=5)
    report.add_argument("--json", action="store_true")
    report.set_defaults(handler=command_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "limit", 1) < 1:
        print("error: --limit must be at least 1", file=sys.stderr)
        return 2
    try:
        return int(args.handler(args))
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except KeyError as error:
        print(f"error: unexpected record shape: {error}", file=sys.stderr)
        return 2
