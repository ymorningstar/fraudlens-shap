# SPEC — fraudlens-shap

**A card-not-present fraud detector that trains on transaction history, evaluates on a
strictly future time window, and explains every score with exact TreeSHAP attributions.**

## Problem

Fraud models are easy to demo and hard to trust. Two failure modes show up repeatedly in
small payment teams:

- **Leakage disguised as skill.** Rolling aggregates that include the current transaction,
  random splits over time-ordered events, or target-derived features produce impressive
  metrics that collapse in production.
- **Opaque decisions.** A probability without a reason is useless to an analyst reviewing
  a held order, and a global feature-importance bar chart does not explain the one case in
  front of them.

This project is a small, auditable reference implementation:

- a deterministic synthetic transaction simulator with a documented generative process;
- causal feature engineering where every aggregate is computed from strictly earlier
  events of the same account;
- LightGBM and XGBoost backends trained with class weighting on a temporal split;
- evaluation on a held-out future window with PR-AUC, ROC-AUC, Brier score, calibration
  bins, and an explicitly selected operating threshold;
- exact TreeSHAP attributions, global and per transaction, checked for additivity.

## Domain and dataset

Card-not-present (CNP) e-commerce transactions. The simulator produces raw events, not
pre-computed features:

| Raw column | Meaning |
| --- | --- |
| `txn_id` | sequential identifier |
| `account_id` | synthetic customer |
| `timestamp` | event time, UTC |
| `amount_usd` | transaction amount |
| `merchant_category` | one of ten categories with different risk |
| `merchant_country` | merchant's country |
| `ip_country` | country of the requesting IP |
| `device_id` | device fingerprint |
| `device_first_seen` | first time this device was seen for the account |
| `account_country`, `signup_at` | account home country and signup time |
| `billing_country`, `shipping_country` | addresses on the order |
| `email_domain_age_days` | age of the email domain |
| `avs_result` | `Y`, `U`, or `N` |
| `cvv_result` | `M`, `U`, or `N` |
| `failed_logins_24h` | failed login attempts before the purchase |
| `prior_chargebacks` | chargebacks on the account before this event |
| `promo_used` | promo code applied |
| `channel` | `web`, `ios`, or `android` |
| `is_3ds` | 3-D Secure authentication completed |
| `is_fraud` | simulated outcome, the training label |

The generative process includes account compromise episodes, opportunistic fraud, device
novelty, geography mismatch, address mismatch, amount spikes against the account's own
history, velocity bursts, and weak signals (AVS/CVV, failed logins, promo use). Fraud is
not a deterministic function of any single column; the label is sampled from a latent
logistic score with noise, and the realised fraud rate is reported rather than assumed.

The simulator is not a claim about any real portfolio. It is a reproducible benchmark with
known structure, and the README says so.

## Causal feature contract

Features are computed per account in timestamp order. For a transaction at time `t`:

- rolling counts and sums cover the half-open window `[t - window, t)`;
- expanding amount mean/std use only earlier transactions;
- device age is `t - device_first_seen`, floor zero;
- account age is `t - signup_at`;
- `avs`/`cvv`/channel/category are mapped to fixed ordinal risk codes;
- the label and any future row are never inputs.

`FEATURES` fixes the model input order and is persisted with the model. A model refuses to
score a frame missing any required feature or containing non-finite values.

## Splits

Temporal, not random: the earliest 60% of transactions by timestamp train, the next 20%
validate (threshold selection), the final 20% test. Account histories may cross split
boundaries, but features for a row never look forward. The split report records the
timestamp boundaries and fraud counts on each side.

## Models and training

- Backends: LightGBM (default) and XGBoost, both gradient-boosted trees.
- Class imbalance: `scale_pos_weight = negatives / positives` from the training split.
- Fixed, documented hyperparameters; no test-set tuning.
- Operating threshold selected on the validation split by maximising F1, with the chosen
  threshold stored in the model metadata. Metrics at 0.5 are also reported so the choice
  is visible.
- Reproducibility: fixed seeds; LightGBM `deterministic=true`, `num_threads=2`;
  XGBoost `hist` tree method with a fixed seed.

## Metrics

On the test window: PR-AUC (average precision), ROC-AUC, Brier score, log loss, precision,
recall, F1, alert volume at the operating threshold, and a confusion matrix. Reliability
is reported as decile calibration bins (mean predicted probability vs observed fraud rate)
with counts, plus precision and recall inside the highest-scoring 1% and 5% of the queue.
No metric is computed on training data and presented as generalisation.

## Explanations

`shap.TreeExplainer` produces exact additive attributions for tree ensembles:

- global importance = mean absolute SHAP value per feature over a sample;
- local explanation = the top-k signed contributions for one transaction, in margin
  (log-odds) space, with a base value and a reconstructed margin that is also shown as a
  probability;
- additivity is asserted within a small tolerance (`base + sum(shap) == model margin`);
- reason codes are generated from the signed contributions, not from hard-coded rules.

## CLI

```
fraudlens generate --out data/transactions.csv [--accounts N] [--days N] [--seed N]
fraudlens train --data data/transactions.csv --model artifacts/model.txt [--backend lightgbm|xgboost]
fraudlens evaluate --data ... --model ... [--json]
fraudlens score --data ... --model ... [--limit N] [--band high|medium|low]
                [--explain] [--reasons N] [--json]
fraudlens explain --data ... --model ... --txn-id ID [--top 6] [--json]
fraudlens report --data ... --model ... --out reports/report.html
fraudlens --version
```

All commands print human-readable output by default and stable JSON with `--json`.
Errors (missing columns, unknown transaction, model/feature mismatch) exit non-zero with a
one-line explanation.

## Non-goals

- No real card data, PII, or network integration.
- No deep learning; gradient-boosted trees are the right tool for this tabular problem.
- No automatic retraining, drift monitoring service, or database.
- No claim of production readiness; the threshold and metrics are a reference, not a
  compliance artefact.
- No attempt to hide the synthetic nature of the benchmark.
