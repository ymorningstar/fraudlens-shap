"""Self-contained HTML review report for a trained model and its explanations."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from .explain import LocalExplanation
from .metrics import Evaluation
from .model import ModelBundle


def _metric_card(label: str, value: str, note: str) -> str:
    return (
        f'<article class="card"><p>{html.escape(label)}</p>'
        f"<strong>{html.escape(value)}</strong><span>{html.escape(note)}</span></article>"
    )


def _importance_rows(importance: list[dict[str, Any]]) -> str:
    if not importance:
        return '<tr><td colspan="2">no importance data</td></tr>'
    peak = max(float(row["mean_abs_shap"]) for row in importance) or 1.0
    rows = []
    for row in importance:
        width = 100.0 * float(row["mean_abs_shap"]) / peak
        rows.append(
            "<tr>"
            f"<th scope=\"row\">{html.escape(str(row['feature']))}</th>"
            f'<td><div class="bar"><span style="width:{width:.2f}%"></span></div></td>'
            f"<td class=\"num\">{float(row['mean_abs_shap']):.4f}</td>"
            "</tr>"
        )
    return "".join(rows)


def _calibration_rows(calibration: list[dict[str, float]]) -> str:
    rows = []
    for bucket in calibration:
        rows.append(
            "<tr>"
            f"<td>{bucket['lower']:.1f} - {bucket['upper']:.1f}</td>"
            f"<td class=\"num\">{int(bucket['count'])}</td>"
            f"<td class=\"num\">{bucket['mean_prediction']:.4f}</td>"
            f"<td class=\"num\">{bucket['observed_rate']:.4f}</td>"
            "</tr>"
        )
    return "".join(rows) or '<tr><td colspan="4">no scored rows</td></tr>'


def _alert_rows(alerts: list[tuple[dict[str, Any], float, LocalExplanation | None]]) -> str:
    rows = []
    for meta, probability, explanation in alerts:
        reasons = ""
        if explanation is not None:
            reasons = "<ul>" + "".join(
                f"<li>{html.escape(str(item['feature']))} = {html.escape(str(item['value']))}: "
                f"{html.escape(str(item['effect']))}</li>"
                for item in explanation.top[:3]
            ) + "</ul>"
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(meta['txn_id']))}</code></td>"
            f"<td>{html.escape(str(meta['timestamp']))}</td>"
            f"<td class=\"num\">${float(meta['amount_usd']):,.2f}</td>"
            f"<td class=\"num\">{probability:.4f}</td>"
            f"<td>{reasons}</td>"
            "</tr>"
        )
    return "".join(rows) or '<tr><td colspan="5">no alerts at this threshold</td></tr>'


def render_report(
    bundle: ModelBundle,
    evaluation: Evaluation,
    importance: list[dict[str, Any]],
    alerts: list[tuple[dict[str, Any], float, LocalExplanation | None]],
    split: dict[str, Any],
    source: str,
) -> str:
    metrics = evaluation.as_dict()
    split_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(name))}</td>"
        f'<td class="num">{int(counts["rows"])}</td>'
        f'<td class="num">{int(counts["fraud"])}</td>'
        "</tr>"
        for name, counts in dict(split["counts"]).items()
    )
    cards = "".join(
        [
            _metric_card("PR-AUC", f"{evaluation.average_precision:.3f}", "held-out test window"),
            _metric_card("ROC-AUC", f"{evaluation.roc_auc:.3f}", "held-out test window"),
            _metric_card("Brier", f"{evaluation.brier:.4f}", "lower is better"),
            _metric_card(
                "Operating threshold",
                f"{evaluation.threshold:.3f}",
                "max F1 on validation",
            ),
            _metric_card(
                "Precision / recall",
                f"{evaluation.precision:.2f} / {evaluation.recall:.2f}",
                f"{evaluation.alerts} alerts, {evaluation.support} frauds",
            ),
        ]
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>fraudlens-shap review report</title>
<style>
:root {{ color-scheme: light; }}
body {{ margin: 0; background: #f6f4ef; color: #1e2a26; font: 15px/1.5 system-ui, sans-serif; }}
main {{ max-width: 1040px; margin: 0 auto; padding: 32px 20px 60px; }}
h1 {{ font-size: 1.7rem; margin: 0 0 4px; }}
h2 {{ margin: 34px 0 12px; font-size: 1.1rem; }}
p.sub {{ color: #5b6660; margin: 0 0 24px; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; }}
.card {{ background: #fffdf8; border: 1px solid #ddd6c8; border-radius: 10px; padding: 14px; }}
.card p {{ margin: 0; font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; color: #6b756f; }}
.card strong {{ display: block; font-size: 1.5rem; margin: 6px 0 2px; }}
.card span {{ font-size: .78rem; color: #6b756f; }}
table {{ width: 100%; border-collapse: collapse; background: #fffdf8; border: 1px solid #ddd6c8; }}
th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #ece5d8; vertical-align: top; }}
thead th {{ font-size: .78rem; text-transform: uppercase; letter-spacing: .05em; color: #6b756f; }}
.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.bar {{ background: #ece5d8; height: 8px; border-radius: 4px; overflow: hidden; min-width: 80px; }}
.bar span {{ display: block; height: 100%; background: #2f6b52; }}
ul {{ margin: 0; padding-left: 18px; }}
code {{ font-size: .85em; }}
.grid {{ display: grid; grid-template-columns: 1.05fr .95fr; gap: 24px; }}
@media (max-width: 760px) {{ .grid {{ grid-template-columns: 1fr; }} }}
footer {{ margin-top: 40px; color: #6b756f; font-size: .82rem; }}
</style>
</head>
<body>
<main>
<h1>fraudlens-shap review report</h1>
<p class="sub">source: {html.escape(source)} | backend: {html.escape(bundle.backend)} |
threshold selected on validation, metrics on the held-out test window</p>
<section class="cards">{cards}</section>

<h2>Data split</h2>
<table>
<thead><tr><th>Window</th><th>Rows</th><th>Frauds</th></tr></thead>
<tbody>
{split_rows}
</tbody>
</table>

<div class="grid">
<section>
<h2>Global importance (mean absolute SHAP)</h2>
<table>
<thead><tr><th>Feature</th><th>Share</th><th class="num">Value</th></tr></thead>
<tbody>{_importance_rows(importance)}</tbody>
</table>
</section>
<section>
<h2>Calibration</h2>
<table>
<thead><tr><th>Score bucket</th><th class="num">Rows</th><th class="num">Predicted</th><th class="num">Observed</th></tr></thead>
<tbody>{_calibration_rows(metrics['calibration'])}</tbody>
</table>
</section>
</div>

<h2>Confusion at the operating threshold</h2>
<table>
<thead><tr><th>True negative</th><th>False positive</th><th>False negative</th><th>True positive</th></tr></thead>
<tbody><tr><td class="num">{metrics['confusion']['true_negative']}</td><td class="num">{metrics['confusion']['false_positive']}</td><td class="num">{metrics['confusion']['false_negative']}</td><td class="num">{metrics['confusion']['true_positive']}</td></tr></tbody>
</table>

<h2>Highest-scoring transactions</h2>
<table>
<thead><tr><th>Transaction</th><th>Timestamp</th><th class="num">Amount</th><th class="num">Score</th><th>Top reasons</th></tr></thead>
<tbody>{_alert_rows(alerts)}</tbody>
</table>
<footer>Generated by fraudlens-shap. The dataset is synthetic; this report is a
reproducible benchmark artefact, not a production compliance record.</footer>
</main>
</body>
</html>
"""


def write_report(path: Path | str, content: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target
