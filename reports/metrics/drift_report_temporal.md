# Temporal drift - TRAIN (steps 1-500) vs TEST (steps 601-743)

Rows scored: 43,550. PSI: < 0.1 stable, 0.1-0.25 moderate, > 0.25 significant. KS / chi-square drift if p < 0.05.

## Data drift - numeric features

| Feature | PSI | Status | KS stat | KS p-value | KS drift | Train mean | Current mean |
|---|---:|---|---:|---:|---|---:|---:|
| hour_of_day | 0.0867 | stable | 0.0742 | 2.17e-12 | yes | 15.29 | 15.13 |
| oldbalanceOrg | 0.0591 | stable | 0.1306 | 1.45e-37 | yes | 46,074.22 | 119,155.77 |
| errorBalanceDest | 0.0522 | stable | 0.0670 | 3.52e-10 | yes | -30,733.42 | 29,620.70 |
| oldbalanceDest | 0.0283 | stable | 0.0724 | 8.13e-12 | yes | 1,698,817.76 | 1,708,742.72 |
| errorBalanceOrig | 0.0232 | stable | 0.0480 | 1.98e-05 | yes | 287,747.76 | 241,103.76 |
| newbalanceDest | 0.0217 | stable | 0.0732 | 4.53e-12 | yes | 2,047,509.08 | 2,009,153.76 |
| newbalanceOrig | 0.0024 | stable | 0.0162 | 5.28e-01 | no | 15,864.08 | 30,227.80 |
| amount | 0.0003 | stable | 0.0162 | 5.28e-01 | no | 317,957.90 | 330,031.73 |
| log_amount | 0.0003 | stable | 0.0218 | 1.86e-01 | no | 11.93 | 11.92 |
| orig_emptied | 0.0000 | stable | 0.0176 | 4.21e-01 | no | 0.90 | 0.89 |

## Data drift - category mix (`type`)

| Category | Train share | Current share |
|---|---:|---:|
| CASH_OUT | 80.92% | 76.75% |
| TRANSFER | 19.08% | 23.25% |

Chi-square = 491.4, p = 7.01e-109 -> **drift**; PSI = 0.0105 (stable).

## Prediction drift (no labels needed)

Score PSI = **0.0072 (stable)**. Mean score: train 0.00211 -> current 0.03673.

| Decision | Validation (reference) | Current |
|---|---:|---:|
| APPROVE | 97.63% | 95.27% |
| REVIEW | 0.50% | 0.52% |
| BLOCK | 1.87% | 4.21% |

BLOCK share ratio ×2.25 -> **ALERT** (alert if ≥ ×2 or ≤ ×0.5).

## Performance (needs delayed labels)

| Metric | Validation (reference) | Current |
|---|---:|---:|
| Recall at BLOCK | 1.0000 | 1.0000 |
| Precision at BLOCK | 0.6926 | 0.8719 |
| Recall at REVIEW or BLOCK | – | 1.0000 |
| Frauds APPROVED (missed) | – | 0 |
| PR-AUC | – | 1.0000 |

## Label / prior drift (needs delayed labels)

Fraud rate: train 0.210% -> current 3.674% (×17.5).

## Summary

Numeric features with significant PSI: 0, moderate: 0, KS drift: 6 of 10.

### Alerts

- BLOCK share x2.25 vs validation (1.87% -> 4.21%)
