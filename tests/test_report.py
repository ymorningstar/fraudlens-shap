from __future__ import annotations

from pathlib import Path

import numpy as np

from fraudlens.metrics import evaluate, select_threshold
from fraudlens.report import render_report, write_report


def _evaluation() -> object:
    labels = np.array([0] * 40 + [1] * 10)
    scores = np.concatenate([np.linspace(0.0, 0.4, 40), np.linspace(0.6, 1.0, 10)])
    threshold, _ = select_threshold(labels, scores)
    return evaluate(labels, scores, threshold)


def test_report_contains_metrics_and_escaping() -> None:
    evaluation = _evaluation()
    content = render_report(
        bundle=type("Bundle", (), {"backend": "lightgbm"})(),  # minimal duck-typed bundle
        evaluation=evaluation,  # type: ignore[arg-type]
        importance=[
            {"feature": "geo_mismatch", "mean_abs_shap": 0.5},
            {"feature": "device_age_days", "mean_abs_shap": 0.2},
        ],
        alerts=[
            (
                {"txn_id": "T00000001", "timestamp": "2025-01-01", "amount_usd": 120.0},
                0.91,
                None,
            )
        ],
        split={"counts": {"test": {"rows": 50, "fraud": 10}}},
        source="<script>alert(1)</script>",
    )
    assert "<!doctype html>" in content
    assert "PR-AUC" in content
    assert "Global importance" in content
    assert "Calibration" in content
    assert "geo_mismatch" in content
    assert "T00000001" in content
    assert "<script>alert(1)</script>" not in content
    assert "&lt;script&gt;" in content


def test_report_with_no_alerts() -> None:
    content = render_report(
        bundle=type("Bundle", (), {"backend": "xgboost"})(),  # type: ignore[arg-type]
        evaluation=_evaluation(),  # type: ignore[arg-type]
        importance=[],
        alerts=[],
        split={"counts": {"test": {"rows": 50, "fraud": 10}}},
        source="fixture.csv",
    )
    assert "no alerts at this threshold" in content
    assert "no importance data" in content


def test_write_report_creates_parent_directories(tmp_path: Path) -> None:
    target = write_report(tmp_path / "nested" / "report.html", "<html></html>")
    assert target.exists()
    assert target.read_text(encoding="utf-8") == "<html></html>"
