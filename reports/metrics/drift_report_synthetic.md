# Synthetic drift - TEST with injected shift vs TRAIN

Rows scored: 43,550. PSI: < 0.1 stable, 0.1-0.25 moderate, > 0.25 significant. KS / chi-square drift if p < 0.05.

Injected: `amount × 1.3`, TRANSFER share set to 60%.

## Data drift - numeric features

| Feature | PSI | Status | KS stat | KS p-value | KS drift | Train mean | Current mean |
|---|---:|---|---:|---:|---|---:|---:|
| errorBalanceDest | 11.3503 | significant | 0.9636 | 0.00e+00 | yes | -30,733.42 | 232,711.73 |
| errorBalanceOrig | 1.0023 | significant | 0.2458 | 5.82e-133 | yes | 287,747.76 | 567,048.23 |
| amount | 0.3700 | significant | 0.2684 | 8.98e-159 | yes | 317,957.90 | 685,097.75 |
| log_amount | 0.3700 | significant | 0.2660 | 6.41e-156 | yes | 11.93 | 12.58 |
| hour_of_day | 0.0981 | stable | 0.0820 | 4.84e-15 | yes | 15.29 | 14.98 |
| oldbalanceDest | 0.0394 | stable | 0.0618 | 1.01e-08 | yes | 1,698,817.76 | 1,926,196.00 |
| newbalanceDest | 0.0261 | stable | 0.0510 | 4.48e-06 | yes | 2,047,509.08 | 2,378,582.03 |
| oldbalanceOrg | 0.0228 | stable | 0.0726 | 7.03e-12 | yes | 46,074.22 | 167,818.28 |
| newbalanceOrig | 0.0025 | stable | 0.0176 | 4.21e-01 | no | 15,864.08 | 49,768.76 |
| orig_emptied | 0.0000 | stable | 0.0204 | 2.49e-01 | no | 0.90 | 0.92 |

## Data drift - category mix (`type`)

| Category | Train share | Current share |
|---|---:|---:|
| CASH_OUT | 80.92% | 40.00% |
| TRANSFER | 19.08% | 60.00% |

Chi-square = 47,249.5, p = 0.00e+00 -> **drift**; PSI = 0.7573 (significant).

## Prediction drift (no labels needed)

Score PSI = **0.0684 (stable)**. Mean score: train 0.00211 -> current 0.00311.

| Decision | Validation (reference) | Current |
|---|---:|---:|
| APPROVE | 97.63% | 96.14% |
| REVIEW | 0.50% | 1.89% |
| BLOCK | 1.87% | 1.97% |

BLOCK share ratio ×1.05 -> ok (alert if ≥ ×2 or ≤ ×0.5).

## Performance (needs delayed labels)

| Metric | Validation (reference) | Current |
|---|---:|---:|
| Recall at BLOCK | 1.0000 | 0.2316 |
| Precision at BLOCK | 0.6926 | 0.6803 |
| Recall at REVIEW or BLOCK | – | 0.4120 |
| Frauds APPROVED (missed) | – | 1,480 |
| PR-AUC | – | 0.4941 |

## Label / prior drift (needs delayed labels)

Fraud rate: train 0.210% -> current 5.780% (×27.5).

## Summary

Numeric features with significant PSI: 4, moderate: 0, KS drift: 8 of 10.

### Alerts

- PSI 0.37 > 0.25 on `amount`
- PSI 0.37 > 0.25 on `log_amount`
- PSI 1.00 > 0.25 on `errorBalanceOrig`
- PSI 11.35 > 0.25 on `errorBalanceDest`
- category mix PSI 0.76 > 0.25 (`type`)
- recall at BLOCK dropped 1.00 -> 0.23 (delayed labels)
