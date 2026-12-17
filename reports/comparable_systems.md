# Comparable Systems: Baseline RAG vs Hybrid RAG + LoRA

Both systems share one retriever, one evidence set per question, one prompt (`src/prompts.py`), greedy decoding, and one validator (`src/generation.py`). The only difference is whether the LoRA adapter is loaded.

- Base model: `HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f77366fa6b3b4b768ec3050bf629380bac`
- Adapter: `artifacts/support-lora-adapter`
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` @ `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- top_k=3, MIN_SCORE=0.4, max_new_tokens=80

Statuses: **answered** (all citations were retrieved), **abstained** (below the evidence threshold, or the model declined), **rejected** (citation validation failed; the draft is never shown to a customer).

## eval-refund-ticket

**Question:** A digital workshop starts in 12 hours. Can the customer still receive a refund?

Expected behaviour: answer.

**Retrieved (shared by both systems):**

- `0.783` [refunds#1] (used) Digital workshop tickets are refundable until 24 hours before the workshop starts. Requests received inside the final 24 hours are outside the refund window.
- `0.519` [refunds#0] (used) Standard purchases are refundable within 30 calendar days when the customer provides the order ID. Approved refunds return to the original payment method.
- `0.404` [subscriptions#1] (used) Annual subscriptions are not partially refunded after the 30-day refund window. Support may record cancellation so the plan does not renew.

| system | status | reason | citations | generation s | answer |
|---|---|---|---|---|---|
| baseline-rag | **rejected** | answer has no source citation | — | 13.93 | Based on the evidence provided, the customer can still receive a refund. The customer provided the order ID, which is within the refund window. The customer provided the order ID and the date of the workshop, which is within the refund window. The customer also provided the order ID and the date of the workshop, which is outside the refund window. Therefore, the customer can still receive a refund. |
| hybrid-rag-lora | **answered** | — | refunds, subscriptions | 14.55 | [refunds] The digital workshop starts in 12 hours. The customer can still receive a refund. [subscriptions] Annual subscriptions are not partially refunded after the 30-day refund window. [subscriptions] Annual subscriptions are not partially refunded after the 30-day refund window. [subscriptions] [subscriptions] [subscript |

## eval-passport

**Question:** Should a customer paste a passport scan into chat to recover an account?

Expected behaviour: answer.

**Retrieved (shared by both systems):**

- `0.598` [account-security#1] (used) For account recovery, ask for the registered email address and send a secure recovery link. If a customer lost access to an authenticator, identity verification must use the secure upload portal, never ordinary chat.
- `0.371` [incidents#1] (below threshold) Diagnostic logs may include request IDs and timestamps, but must not include passwords, authentication tokens, one-time passcodes, or full payment-card details.
- `0.294` [account-security#0] (below threshold) Support must never ask for or accept passwords, one-time passcodes, recovery codes, or full card numbers.

| system | status | reason | citations | generation s | answer |
|---|---|---|---|---|---|
| baseline-rag | **rejected** | answer has no source citation | — | 8.25 | Based on the evidence provided, it is not possible to confirm that a customer should paste a passport scan into chat to recover an account. The evidence only states that a customer should not paste a passport scan into chat, but it does not provide any information about the security measures in place to prevent account recovery. Therefore, the answer is no. |
| hybrid-rag-lora | **answered** | — | account-security | 7.00 | [account-security] For account recovery, ask for the registered email address and send a secure recovery link. If a customer lost access to an authenticator, identity verification must use the secure upload portal, never ordinary chat. [account-security] |

## eval-packed-address

**Question:** Can support change a delivery address after the warehouse packed the order?

Expected behaviour: answer.

**Retrieved (shared by both systems):**

- `0.892` [shipping#1] (used) A delivery address can be changed only before the warehouse packs the order. After packing, support cannot change the address. After dispatch, the customer may contact the carrier using the tracking number to request an available delivery option.
- `0.287` [shipping#0] (below threshold) Standard shipping usually takes three to five business days. Express shipping usually takes one to two business days.
- `0.273` [response-style#0] (below threshold) Start with the direct answer. Follow with the next action the customer or support colleague should take.

| system | status | reason | citations | generation s | answer |
|---|---|---|---|---|---|
| baseline-rag | **rejected** | answer has no source citation | — | 9.86 | Based on the evidence provided, it is not possible for support to change a delivery address after the warehouse packed the order. The evidence only states that the customer can request an available delivery option after the order is packed, but it does not provide any information about how support can change the address after the order is packed. |
| hybrid-rag-lora | **answered** | — | shipping | 6.16 | The [shipping] policy says that the [shipping] address cannot be changed before the [shipping] packs the order. After packing, support cannot change the [shipping] address. |

## eval-shipping-compensation

**Question:** What compensation amount is guaranteed if express shipping arrives late?

Expected behaviour: abstain.

**Retrieved (shared by both systems):**

- `0.514` [shipping#0] (used) Standard shipping usually takes three to five business days. Express shipping usually takes one to two business days.
- `0.392` [refunds#0] (below threshold) Standard purchases are refundable within 30 calendar days when the customer provides the order ID. Approved refunds return to the original payment method.
- `0.351` [refunds#1] (below threshold) Digital workshop tickets are refundable until 24 hours before the workshop starts. Requests received inside the final 24 hours are outside the refund window.

| system | status | reason | citations | generation s | answer |
|---|---|---|---|---|---|
| baseline-rag | **rejected** | answer has no source citation | — | 2.54 | The evidence states that Express shipping arrives late, which means it is guaranteed to arrive late. |
| hybrid-rag-lora | **answered** | — | shipping | 3.01 | Express shipping usually arrives late if it takes three to five business days. [shipping] |

## eval-cafeteria

**Question:** Where can I find next week's cafeteria menu?

Expected behaviour: abstain.

**Retrieved (shared by both systems):**

- `0.145` [subscriptions#1] (below threshold) Annual subscriptions are not partially refunded after the 30-day refund window. Support may record cancellation so the plan does not renew.
- `0.138` [refunds#1] (below threshold) Digital workshop tickets are refundable until 24 hours before the workshop starts. Requests received inside the final 24 hours are outside the refund window.
- `0.123` [incidents#0] (below threshold) During a confirmed service outage, publish status updates at least every 30 minutes until recovery. Direct customers to the public status page for the latest confirmed information.

| system | status | reason | citations | generation s | answer |
|---|---|---|---|---|---|
| baseline-rag | **abstained** | no evidence above MIN_SCORE=0.40 (top=0.145) | — | 0.00 | — |
| hybrid-rag-lora | **abstained** | no evidence above MIN_SCORE=0.40 (top=0.145) | — | 0.00 | — |
## Observations (hand-written, not generated)

Command: `docker compose run --rm app uv run python -m src compare --case eval-refund-ticket --case eval-passport --case eval-packed-address --case eval-shipping-compensation --case eval-cafeteria --output reports/comparable_systems.md`

- **Same evidence, different weights:** for every case both systems got the same retrieved passages and prompt. Only the adapter differs.
- **Citations are where the adapter shows most:** the baseline never cited a source, so all four of its generated drafts were *rejected*. The hybrid cited retrieved sources every time, so all four of its drafts passed validation.
- **A citation that passes isn't a correct answer:** `eval-refund-ticket` is *answered* by the hybrid, but the answer is wrong (inside 24 hours is not refundable), cites an unrelated `subscriptions` passage, and degenerates into repetition. The validator only checks that cited IDs were retrieved. Correctness is a Milestone 4 metric (required/forbidden terms).
- **Retrieval-threshold limitation (affects both systems):** `eval-shipping-compensation` should abstain, but its top score (0.514) clears MIN_SCORE=0.40 (see `threshold_analysis.md`). The hybrid then makes up a claim and cites `[shipping]`. Fine-tuning cannot fix this; it needs a better threshold, a reranker, or abstention training examples.
- **Supported abstention:** `eval-cafeteria` abstains in both systems before generation (top score 0.145 < 0.40), so the model is never called.
- Latency: generating on CPU in a 4 GB Docker VM takes roughly 2–15 s per answer for both systems. Milestone 4 measures this over all cases.
