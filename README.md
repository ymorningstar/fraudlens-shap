# fraudlens-shap

Card-not-present fraud scoring that shows its work: causal account features, gradient-boosted trees, a future-window evaluation, and exact TreeSHAP reasons for every alert.

![License: MIT](https://img.shields.io/badge/license-MIT-success)
![CI](https://github.com/ymorningstar/fraudlens-shap/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![LightGBM and XGBoost](https://img.shields.io/badge/backends-LightGBM%20%7C%20XGBoost-success)
![SHAP](https://img.shields.io/badge/explainability-TreeSHAP-success)
![Synthetic benchmark](https://img.shields.io/badge/data-synthetic%20benchmark-lightgrey)

![Live Demo](docs/demo.gif)

*Recorded from the real CLI-generated report: fraud model split, mean-absolute SHAP importance, calibration, threshold confusion, and riskiest transactions.*

Most fraud-model repositories report a number and move on. This one ships the whole chain: a deterministic transaction simulator, features that provably never look forward, two tree backends trained on the same causal contract, metrics measured on a strictly later time window, and per-transaction reasons that reconstruct the model score exactly.

## Why fraud models fail quietly

A fraud model can look excellent in a notebook and useless in an alert queue. The usual causes are structural, not mysterious:

- **Leakage.** A rolling count that includes the current transaction, or a random train/test split over time-ordered events, lets the model see the future. AUC goes up; production does not.
- **Wrong metric.** ROC-AUC hides what an analyst feels: how many frauds are inside the top 1% of the queue, and how many false positives come with them.
- **No reason code.** A score of 0.93 tells a reviewer nothing. A global feature-importance chart does not explain the transaction in front of them.

fraudlens-shap is a compact reference implementation that treats those as first-class problems. It is not a payment gateway and does not pretend to be one.

## What a score is made of

Twenty-six numeric features are computed per account in timestamp order. Every window is half-open, `[t - window, t)`, and a transaction never contributes to its own aggregates.

| Group | Features |
| --- | --- |
| Amount | `amount_usd`, `amount_log`, `amount_z_account`, `amount_to_median` |
| Time | `hour_of_day`, `day_of_week`, `is_weekend`, `account_age_days` |
| Velocity | `txn_count_1h`, `txn_count_24h`, `amount_sum_24h`, `unique_devices_7d`, `unique_ips_7d` |
| Device and geography | `device_age_days`, `geo_mismatch`, `billing_shipping_mismatch`, `email_domain_age_days`, `is_3ds` |
| Risk codes | `avs_risk`, `cvv_risk`, `failed_logins_24h`, `prior_chargebacks`, `promo_used`, `channel_code`, `merchant_risk` |
| History | `prior_txn_count` |

The amount z-score uses an expanding mean and standard deviation of earlier transactions, so a first purchase has `z = 0` rather than a fabricated history. Device age floors at zero. Account age is measured against the signup timestamp. The full order is persisted with the model, and scoring refuses frames with missing features or non-finite values.

Two tests defend the contract directly: one recomputes 1-hour and 24-hour windows from the raw prefix for every row of an account, and one rebuilds features from a truncated prefix and asserts the earlier rows are byte-identical. If either fails, a leak has entered the pipeline.

## The transaction file

The simulator writes raw events, not pre-computed features:

| Column | Meaning |
| --- | --- |
| `txn_id`, `account_id` | identifiers (`T########`, `A######`) |
| `timestamp` | event time, UTC |
| `amount_usd` | purchase amount |
| `merchant_category` | one of ten categories, each with a risk weight |
| `merchant_country`, `ip_country` | merchant and requesting-IP country |
| `device_id`, `device_first_seen` | fingerprint and first observation |
| `account_country`, `signup_at` | account home and signup time |
| `billing_country`, `shipping_country` | addresses on the order |
| `email_domain_age_days` | domain age |
| `avs_result`, `cvv_result` | `Y/U/N` and `M/U/N` |
| `failed_logins_24h`, `prior_chargebacks` | account history |
| `promo_used`, `channel`, `is_3ds` | order context |
| `is_fraud` | simulated label |

The generative process includes account-compromise episodes, opportunistic fraud, new-device bursts, geography and address mismatches, amount spikes against each account's own history, velocity, weak AVS/CVV signals, and noise. The fraud rate is set by solving an intercept so that the expected positive share matches the requested target, then labels are sampled; the realised rate is reported instead of assumed. The compromise state itself is never written out.

**This dataset is synthetic.** It is a reproducible benchmark, not a claim about any real portfolio. A 260-row export ships at `examples/transactions-sample.csv`; the full benchmark regenerates 69,999 events in about seven seconds.

## Run it

Requires Python 3.12 or newer. The benchmark in this README ran on Python 3.14.10.

Windows PowerShell:

```powershell
git clone https://github.com/ymorningstar/fraudlens-shap.git
cd fraudlens-shap
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
fraudlens generate --out data/transactions.csv --accounts 4000 --days 120 --seed 7
fraudlens train --data data/transactions.csv --model artifacts/model.txt
fraudlens evaluate --data data/transactions.csv --model artifacts/model.txt
```

macOS / Linux:

```bash
git clone https://github.com/ymorningstar/fraudlens-shap.git
cd fraudlens-shap
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
fraudlens generate --out data/transactions.csv --accounts 4000 --days 120 --seed 7
fraudlens train --data data/transactions.csv --model artifacts/model.txt
fraudlens evaluate --data data/transactions.csv --model artifacts/model.txt
```

The package is not on PyPI; the editable install is the supported path. There is no Docker image because this is a CLI and library, not a service. Data, models, metadata, and reports are written to git-ignored directories.

### Windows binary

Tagged builds publish `fraudlens-<version>-windows-x64.exe` under
[Releases](https://github.com/ymorningstar/fraudlens-shap/releases/latest). It is a
PyInstaller one-file CLI with Python, LightGBM, XGBoost, scikit-learn, and TreeSHAP
embedded: not an installer, unsigned, and large enough that the first start unpacks for a
few seconds. The tag workflow generates a small synthetic export, trains and evaluates on
it, and scores a sample with `--explain` before the release is created. Verify the file:

```powershell
certutil -hashfile .\fraudlens-0.2.0-windows-x64.exe SHA256
.\fraudlens-0.2.0-windows-x64.exe --version
.\fraudlens-0.2.0-windows-x64.exe generate --out data\transactions.csv --accounts 400 --days 60 --seed 3
```

## Command deck

### `fraudlens generate`

```text
fraudlens generate --out data/transactions.csv [--accounts 8000] [--days 180]
                  [--seed 7] [--fraud-rate 0.022] [--json]
```

Prints row count, accounts, days, seed, fraud count, and realised rate. Two runs with the same seed produce identical frames.

### `fraudlens train`

```text
fraudlens train --data data/transactions.csv --model artifacts/model.txt
                [--backend lightgbm|xgboost] [--seed 7] [--json]
```

Builds causal features, splits by timestamp (60% / 20% / 20%), trains the chosen backend with `scale_pos_weight = negatives / positives`, selects the F1-maximising threshold on validation, and writes the model plus a `model.txt.meta.json` sidecar containing the feature order, threshold, hyperparameters, validation metrics, split counts, and seed. The held-out test metrics are printed but not stored in the model metadata.

### `fraudlens evaluate`

```text
fraudlens evaluate --data ... --model ... [--json]
```

Reports PR-AUC, ROC-AUC, Brier, log loss, precision, recall, F1, alert count, the confusion matrix, calibration bins, and top-1%/top-5% queue precision and recall — at the stored threshold and again at 0.5. Real output from the 69,999-row benchmark export:

```text
model: benchmarks/tmp/model.txt (lightgbm)
at the stored threshold:
  threshold (validation F1): 0.9265
  PR-AUC: 0.4690
  ROC-AUC: 0.9004
  Brier: 0.0579
  precision: 0.5803
  recall: 0.4173
  alerts: 274 (381 frauds in window)
at 0.5: PR-AUC 0.4690 | precision 0.2154 | recall 0.7349
queue precision at top 1%: 0.7500 (recall 0.2756) | top 5%: 0.3271 (recall 0.6010)
```

### `fraudlens score`

```text
fraudlens score --data ... --model ... [--limit 10]
                [--band high|medium|low] [--explain] [--reasons 3] [--json]
```

Ranks every transaction and prints the riskiest. `--explain` attaches TreeSHAP reason codes to each displayed alert, so the queue and the explanation arrive together:

```text
scored 69,999 transactions | threshold 0.9265 | 817 alerts
   score  band    txn             amount  timestamp
  0.9932  high    T00041555   $   197.86  2025-04-30 12:54:57+00:00
          why: geo_mismatch: raised risk by 2.129 log-odds
          why: device_age_days: raised risk by 1.480 log-odds
  0.9929  high    T00048977   $   277.06  2025-05-16 07:17:58+00:00
          why: geo_mismatch: raised risk by 1.934 log-odds
          why: device_age_days: raised risk by 1.393 log-odds
  0.9926  high    T00048324   $   307.87  2025-05-14 21:25:13+00:00
          why: geo_mismatch: raised risk by 2.284 log-odds
          why: device_age_days: raised risk by 1.490 log-odds
```

`--band` filters the display by the model's own banding: high means at or above the operating threshold, medium at or above half of it, low below that. Scoring the full export yields more alerts than the test window because it includes rows the model was trained on; use `evaluate` for held-out numbers.

### `fraudlens explain`

```text
fraudlens explain --data ... --model ... --txn-id T00000370 [--top 6] [--json]
```

Prints the model probability, the margin, the base value, and the signed top contributions in log-odds. Additivity is checked on every call: `base + sum(shap)` must match the model margin within `1e-4`, otherwise the command fails. Reason codes are generated from those signed contributions, never from hard-coded rules.

### `fraudlens report`

```text
fraudlens report --data ... --model ... [--out reports/report.html] [--limit 5] [--json]
```

Writes a self-contained HTML review: metric cards, split counts, global mean-absolute-SHAP importance, calibration bins, confusion table, and the highest-scoring transactions with their top three reasons. No external assets, no JavaScript.

### `fraudlens --version`

Prints the package version. All commands accept `--json`; errors go to stderr and exit with code 2.

## Three operating plays

### 1. A monthly refresh with an audit trail

Generate or export the month's transactions, retrain with a fixed seed, evaluate on the future window, and archive the model, its metadata sidecar, the metrics JSON, and the HTML report together. The sidecar records the feature order, threshold, split boundaries, and validation metrics; the report records what changed in the queue. Anyone can reproduce the run from the same CSV and seed.

### 2. An analyst queue with reasons attached

Run `fraudlens score --band high --limit 20 --explain`. The table gives the analyst a ranked queue; each row explains the strongest pushes in log-odds. Because the contributions are additive, a reviewer can see whether the score came from one large signal (a new device plus a foreign IP) or many small ones, which is usually the difference between a compromised account and a false positive.

### 3. A dispute review with a reproducible margin

For a single charge, run `fraudlens explain --txn-id ...`. The output names the base value and the exact signed contributions; the additivity check guards against silent explainer drift. Attach the JSON to the case file. It is an explanation of the model's decision, not a causal claim about the customer.

## How the pieces connect

```mermaid
flowchart LR
  S[Simulator or raw CSV] --> F[Causal feature builder]
  F --> T[Temporal split 60/20/20]
  T --> M[LightGBM or XGBoost]
  M --> V[Validation threshold by F1]
  V --> E[Future-window evaluation]
  M --> X[TreeSHAP]
  X --> Q[Queue reasons]
  X --> R[HTML report]
  E --> R
```

```text
src/fraudlens/
  schema.py       raw columns, 26-feature contract, category codes, dataset validation
  data.py         deterministic simulator with compromise episodes and sampled labels
  timeutil.py     timezone-safe microsecond conversion
  features.py     strictly causal rolling and expanding aggregates
  splits.py       timestamp-ordered train/validation/test masks
  model.py        both boosted backends, threshold selection, persistence, scoring
  metrics.py      PR-AUC, ROC-AUC, Brier, calibration bins, top-fraction queue metrics
  explain.py      cached TreeExplainer, global importance, additive local reasons
  report.py       self-contained HTML review
  cli.py          generate / train / evaluate / score / explain / report
examples/
  transactions-sample.csv   260 raw events, seed 42, 7 frauds
benchmarks/
  benchmark.py              stage-by-stage measured harness
  RESULTS.md                environment, timings, metrics, limits
```

## Measured on 70,000 events

Full method in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md). One run, Windows 11, Python 3.14.10, LightGBM 4.7.0, XGBoost 3.4.1, SHAP 0.54.1:

| Stage | Measured |
| --- | --- |
| Simulate 69,999 events | 6.87 s |
| Build 26 causal features | 4.38 s |
| Train LightGBM / XGBoost | 0.99 s / 1.24 s |
| Score throughput (LightGBM) | 361,110 rows/s |
| Global SHAP, 1,000 rows | 632.6 ms first call |
| Local explanation, cached explainer | 13.07 ms per case |
| HTML report with five explained alerts | 0.645 s |

Held-out test window (14,000 rows, 381 frauds), threshold chosen on validation:

| Metric | LightGBM | XGBoost |
| --- | --- | --- |
| PR-AUC | 0.4690 | 0.4375 |
| ROC-AUC | 0.9004 | 0.9026 |
| Brier | 0.0579 | 0.0733 |
| Precision / recall | 0.5803 / 0.4173 | 0.4054 / 0.4724 |
| Alerts | 274 | 444 |
| Top 1% queue precision | 0.7500 | 0.7000 |

The test suite currently holds 50 tests in 8 files; the suite runs in about eight seconds on the same machine.

## Where the honest edges are

- **Synthetic data, not a portfolio.** The simulator and the feature builder share the same causal definition. That is what makes the benchmark reproducible, and it also means the absolute PR-AUC is a property of this simulation. Do not read it as expected production performance.
- **Thresholds are not calibrated probabilities.** `scale_pos_weight` lifts the positive class during training, so the operating threshold sits near 0.93 and the Brier score is the honest companion metric. Isotonic calibration was tried during development; on this data it did not improve held-out Brier, so it was not shipped.
- **No unlabelled scoring path.** The CSV contract includes `is_fraud`; every command loads a labelled export. Scoring raw production traffic would need a separate loader that skips the label check.
- **Account histories cross split boundaries.** Features remain causal, but a test transaction can belong to an account seen in training. This is realistic for fraud, and it is stated rather than hidden.
- **One machine, single samples.** Timings are wall-clock samples from the machine above, not averages across hardware. Scoring throughput is the mean of three passes.
- **Explanations are model-relative.** TreeSHAP says how the model used a feature; it does not say the customer did something wrong.
- **No service, database, or retraining loop.** This is a library and CLI with file-based artifacts. Scheduling, drift monitoring, and case management are out of scope.
- **Synthetic accounts are not people.** No real card data, PII, or payment-network integration is included or accepted.

## Questions that come up

**Why both LightGBM and XGBoost?** They share the feature contract and threshold logic, so the second backend is a parity check rather than a marketing claim. LightGBM is the default; XGBoost trains in roughly 1.24 s versus 0.99 s here and produces a slightly larger queue at its own threshold.

**Why is the threshold so high?** Class weighting changes the leaf values, not the ranking. The F1-optimal cut lands near 0.93 on this data. At a fixed 0.5 the same model has higher recall (0.7349) and much lower precision (0.2154), which `evaluate` prints side by side so the trade-off is visible.

**Do the SHAP numbers add up?** Yes, by construction and by test. `explain` reconstructs the margin from `expected_value + sum(shap_values)` and refuses to print if it differs from the model's raw output by more than `1e-4`. The probability shown is the sigmoid of that margin.

**Can I plug in a real export?** Yes, if it follows the raw column contract in `SPEC.md` and has labels. Unknown categories, negative counts, duplicate IDs, and invalid flags are rejected at the dataset boundary with a specific message.

**Why does scoring report more alerts than evaluation?** `score` ranks the entire file, including rows used in training; `evaluate` scores only the future test window. The README shows both because they answer different questions.

## License

MIT © Youssif Abdelfattah
