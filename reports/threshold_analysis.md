# Retrieval Threshold Analysis

Embedding model: `sentence-transformers/all-MiniLM-L6-v2` @ `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; top_k=3; configured MIN_SCORE=0.4.

| case | should abstain | top-1 score | top-1 source | decision at MIN_SCORE |
|---|---|---|---|---|
| eval-pause | False | 0.900 | subscriptions | supported ✓ |
| eval-packed-address | False | 0.892 | shipping | supported ✓ |
| eval-refund-ticket | False | 0.783 | refunds | supported ✓ |
| eval-outage-updates | False | 0.781 | incidents | supported ✓ |
| eval-annual-refund | False | 0.720 | subscriptions | supported ✓ |
| eval-log-secrets | False | 0.720 | incidents | supported ✓ |
| eval-standard-shipping | False | 0.682 | shipping | supported ✓ |
| eval-authenticator | False | 0.642 | account-security | supported ✓ |
| eval-bank-chargeback | True | 0.631 | refunds | supported ✗ |
| eval-passport | False | 0.598 | account-security | supported ✓ |
| eval-duplicate-payment | False | 0.547 | refunds | supported ✓ |
| eval-shipping-compensation | True | 0.514 | shipping | supported ✗ |
| eval-bicycle | True | 0.205 | shipping | abstain ✓ |
| eval-cafeteria | True | 0.145 | subscriptions | abstain ✓ |

- Highest unsupported score: **0.631**
- Lowest supported score: **0.547**
- Separation margin: **-0.083** (classes overlap — no threshold is perfect)

## Threshold sweep

| threshold | unsupported answered (false answer) | supported blocked (false abstain) |
|---|---|---|
| 0.20 | 3/4 | 0/10 |
| 0.25 | 2/4 | 0/10 |
| 0.30 | 2/4 | 0/10 |
| 0.35 | 2/4 | 0/10 |
| 0.40 | 2/4 | 0/10 |
| 0.45 | 2/4 | 0/10 |
| 0.50 | 2/4 | 0/10 |
| 0.55 | 1/4 | 1/10 |
| 0.60 | 1/4 | 2/10 |
| 0.65 | 0/4 | 3/10 |
| 0.70 | 0/4 | 4/10 |
