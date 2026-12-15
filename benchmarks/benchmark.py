"""Measured pipeline benchmark: simulation, features, training, SHAP, scoring, report."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost

from fraudlens import __version__
from fraudlens.data import SimulationConfig, generate_transactions, write_dataset
from fraudlens.explain import explain_local, global_importance
from fraudlens.features import build_features
from fraudlens.metrics import evaluate
from fraudlens.model import ModelBundle, predict_scores, save_model, train_model
from fraudlens.report import render_report, write_report
from fraudlens.splits import temporal_split


def timed(label: str, function):
    started = time.perf_counter()
    value = function()
    elapsed = time.perf_counter() - started
    print(f"{label:<38} {elapsed:8.3f} s")
    return value, elapsed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--accounts", type=int, default=8000)
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    results: dict[str, object] = {}
    config = SimulationConfig(accounts=args.accounts, days=args.days, seed=args.seed)
    frame, results["generate_s"] = timed(
        "simulate transactions", lambda: generate_transactions(config)
    )
    results["rows"] = int(len(frame))
    results["fraud_rate"] = round(float(frame["is_fraud"].mean()), 6)

    (features, meta), results["features_s"] = timed(
        "build causal features", lambda: build_features(frame)
    )
    split, results["split_s"] = timed("split by timestamp", lambda: temporal_split(meta))
    results["split_counts"] = split.counts
    labels = meta["is_fraud"].to_numpy(dtype=int)

    for backend in ("lightgbm", "xgboost"):
        bundle, training = timed(
            f"train {backend}",
            lambda backend=backend: train_model(
                features[split.train],
                labels[split.train],
                features[split.validation],
                labels[split.validation],
                backend=backend,
                seed=args.seed,
            ),
        )
        scores = predict_scores(bundle, features[split.test])
        evaluation = evaluate(labels[split.test], scores, bundle.threshold)
        count = len(features[split.test])
        results[f"{backend}_train_s"] = training
        results[f"{backend}_metrics"] = {
            "threshold": round(bundle.threshold, 6),
            "average_precision": round(evaluation.average_precision, 6),
            "roc_auc": round(evaluation.roc_auc, 6),
            "brier": round(evaluation.brier, 6),
            "precision": round(evaluation.precision, 6),
            "recall": round(evaluation.recall, 6),
            "alerts": evaluation.alerts,
            "confusion": evaluation.confusion,
            "top_fractions": evaluation.top_fractions,
        }
        started = time.perf_counter()
        for _ in range(3):
            predict_scores(bundle, features[split.test])
        elapsed = (time.perf_counter() - started) / 3
        results[f"{backend}_rows_per_s"] = round(count / elapsed, 1)
        results[f"{backend}_score_ms"] = round(1000 * elapsed / count, 4)

        if backend == "lightgbm":
            lightgbm_bundle = bundle
            artifact = Path("benchmarks/tmp/model.txt")
            save_model(bundle, artifact)
            results["lightgbm_model_bytes"] = artifact.stat().st_size

    assert isinstance(lightgbm_bundle, ModelBundle)
    sample = features[split.test].head(1000)
    (_, global_ms) = timed(
        "global SHAP, 1000 rows",
        lambda: global_importance(lightgbm_bundle, features[split.test].head(1000)),
    )
    results["global_shap_1000_ms"] = round(global_ms * 1000, 1)
    started = time.perf_counter()
    explainer = shap.TreeExplainer(lightgbm_bundle.booster)
    explainer_s = time.perf_counter() - started
    started = time.perf_counter()
    explainer.shap_values(sample, check_additivity=False)
    batch_s = time.perf_counter() - started
    results["explainer_init_ms"] = round(explainer_s * 1000, 1)
    results["batch_shap_1000_ms"] = round(batch_s * 1000, 1)

    alert_ids = (
        meta[split.test].sort_values("txn_id").head(10)["txn_id"].astype(str).tolist()
    )
    started = time.perf_counter()
    for txn_id in alert_ids:
        explain_local(lightgbm_bundle, features, meta, txn_id, top=5)
    per_case = (time.perf_counter() - started) / len(alert_ids)
    results["local_explain_ms"] = round(per_case * 1000, 2)

    scores = predict_scores(lightgbm_bundle, features[split.test])
    evaluation = evaluate(labels[split.test], scores, lightgbm_bundle.threshold)
    order = np.argsort(scores)[::-1][:5]
    test_meta = meta[split.test]
    alerts = []
    for position in order:
        row = test_meta.iloc[int(position)]
        explanation = explain_local(
            lightgbm_bundle, features, meta, str(row["txn_id"]), top=3
        )
        alerts.append(
            (
                {
                    "txn_id": str(row["txn_id"]),
                    "timestamp": str(row["timestamp"]),
                    "amount_usd": float(row["amount_usd"]),
                },
                float(scores[int(position)]),
                explanation,
            )
        )
    started = time.perf_counter()
    content = render_report(
        lightgbm_bundle,
        evaluation,
        global_importance(lightgbm_bundle, features[split.test]),
        alerts,
        split.describe(),
        source="benchmark",
    )
    write_report("benchmarks/tmp/report.html", content)
    results["report_s"] = round(time.perf_counter() - started, 3)

    results["environment"] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "xgboost": xgboost.__version__,
        "shap": shap.__version__,
        "fraudlens": __version__,
    }
    print(json.dumps(results, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
