# Model comparison

Costs in INR: missed fraud = transaction amount; false alarm = 500 per review.
Model thresholds = cost-minimising BLOCK threshold chosen on validation. Rules have a fixed 0/1 output.

## Validation (steps 501-600, fraud rate 1.30%)

| Model | PR-AUC | ROC-AUC | Recall @ P>=0.90 | Threshold | Precision | Recall | F1 | False alarms | Missed frauds | Total cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rule A: isFlaggedFraud | 0.0149 | 0.5010 | 0.0019 | 1 | 1.0000 | 0.0019 | 0.0038 | 0 | 1,050 | 1,378,367,234 |
| Rule B: drained account & amount > X | 0.0298 | 0.7218 | 0.0000 | 1 | 0.0384 | 0.6616 | 0.0725 | 17,443 | 356 | 182,136,140 |
| Logistic Regression | 0.8576 | 0.9936 | 0.6502 | 0.422 | 0.2085 | 0.9838 | 0.3441 | 3,928 | 17 | 6,960,160 |
| LightGBM | 0.9997 | 1.0000 | 0.9990 | 2.57e-05 | 0.6926 | 1.0000 | 0.8184 | 467 | 0 | 233,500 |
| LightGBM (no errorBalance*) - ablation | 0.7616 | 0.9890 | 0.0000 | 0.00958 | 0.4808 | 0.9753 | 0.6441 | 1,108 | 26 | 4,826,625 |

Champion: **lightgbm** - chosen on validation PR-AUC.
Frozen thresholds: REVIEW = 9.89e-06, BLOCK = 2.57e-05 (REVIEW rule: review_band_share)

## Final TEST evaluation - run once with frozen thresholds (fraud rate 3.67%)

| Model | PR-AUC | ROC-AUC | Recall @ P>=0.90 | Threshold | Precision | Recall | F1 | False alarms | Missed frauds | Total cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 1.0000 | 1.0000 | 1.0000 | 2.57e-05 | 0.8719 | 1.0000 | 0.9316 | 235 | 0 | 117,500 |
| Rule B: drained account & amount > X | 0.0719 | 0.6979 | 0.0000 | 1 | 0.0922 | 0.6338 | 0.1610 | 9,986 | 586 | 549,638,744 |
| Rule A: isFlaggedFraud | 0.0416 | 0.5025 | 0.0050 | 1 | 1.0000 | 0.0050 | 0.0100 | 0 | 1,592 | 2,615,895,709 |

Decision bands on TEST (champion):

| Band | Transactions | Share | Frauds | Fraud rate in band |
|---|---:|---:|---:|---:|
| APPROVE | 41,488 | 95.27% | 0 | 0.00% |
| REVIEW | 227 | 0.52% | 0 | 0.00% |
| BLOCK | 1,835 | 4.21% | 1,600 | 87.19% |
