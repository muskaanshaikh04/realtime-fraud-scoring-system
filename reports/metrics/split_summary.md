# Split summary (time-based on `step`)

Source rows: 6,362,620 -> after TRANSFER/CASH_OUT filter: 2,770,409
Train legit sample_frac: 1.0

| Split | Steps | Days | Rows | Frauds | Fraud rate (%) |
|---|---|---|---:|---:|---:|
| train | 1-500 | 0.0-20.8 | 2,645,779 | 5,561 | 0.2102 |
| validation | 501-600 | 20.9-25.0 | 81,080 | 1,052 | 1.2975 |
| test | 601-743 | 25.0-31.0 | 43,550 | 1,600 | 3.6739 |

## Fraud by transaction type (before filter)

| Type | Rows | Frauds | Fraud rate (%) |
|---|---:|---:|---:|
| CASH_OUT | 2,237,500 | 4,116 | 0.1840 |
| TRANSFER | 532,909 | 4,097 | 0.7688 |
| CASH_IN | 1,399,284 | 0 | 0.0000 |
| DEBIT | 41,432 | 0 | 0.0000 |
| PAYMENT | 2,151,495 | 0 | 0.0000 |
