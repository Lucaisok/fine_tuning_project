## Analysis

Everything below refers to the tables above. With 10 supported and 4 unsupported cases,
one case moves coverage by 0.10 and decision accuracy by about 0.07. Read the deltas as
large-or-not, not as precise estimates.

### What changed when the adapter was loaded

| behaviour | baseline RAG | hybrid RAG + LoRA |
|---|---|---|
| supported cases with a released answer | 0 / 10 | 10 / 10 |
| drafts rejected by the citation gate | 12 / 12 generated | 0 / 12 generated |
| raw coverage of drafts, before the gate | 0.55 | 0.75 |
| released answers that fully meet the style policy | 0 / 10 | 2 / 10 |
| model declined on an unsupported case that passed the threshold | 0 / 2 | 0 / 2 |

The largest change is in **format**. The base model never writes a `[source]` tag, so
every one of its drafts is rejected. The adapter writes one in every draft, and all of its
citations refer to evidence that was actually retrieved. Most of the +0.75 coverage gain
comes from that: the drafts' own content improves by only +0.20 (raw coverage 0.55 →
0.75). Some baseline drafts are already correct and only miss the tag. For example, the
`eval-pause` draft says a subscription "can be paused once per calendar quarter for up to
30 days".

The adapter does **not** reproduce the training-answer style (direct answer, next action,
citation at the end). It mostly copies evidence lines in the context format,
`[source] <policy sentence>`, sometimes repeated and sometimes including the
`response-style` paragraph itself (`eval-authenticator`). That is why only 2 of 10
released answers pass all four style rules even though style rises from 0.59 to 0.80.

### Failure and fragile-success analysis

1. **`eval-refund-ticket`: a wrong answer passes every gate.** The hybrid says "The
   customer can still receive a refund", but a workshop 12 hours away is *inside* the
   final 24 hours and outside the refund window. The citation is valid, so the validator
   releases it. The labelled forbidden phrase ("eligible inside the final 24 hours")
   doesn't match the wording, so the faithfulness proxy marks it ✓. Only required-term
   coverage (0.00) catches it. The citation-based faithfulness metric measures
   *attribution*, not *entailment*, and this case is the clearest evidence of that gap.
2. **`eval-pause`: an empty answer is released.** The hybrid emits sixteen
   `[subscriptions]` tags and nothing else. Every tag is a retrieved source, so the
   validator returns *answered* and a customer would see it. The baseline draft for the
   same question was correct but uncited. The adapter fixed the format and lost the
   content. Coverage and the `no_repetition` style rule flag it; the validator does not.
3. **`eval-shipping-compensation` and `eval-bank-chargeback`: retrieval leaks, the adapter
   invents.** Both unsupported questions clear MIN_SCORE (0.514 and 0.631) because
   "express shipping" and "duplicate payment" match real policy paragraphs. The hybrid
   then answers confidently with a valid citation: "Express shipping usually arrives late
   if it takes three to five business days. [shipping]" is an unsupported claim with an
   apparently legitimate source. The baseline scores ✓ on both only because its drafts
   lacked citations and were rejected. That is luck, not judgement. Neither model ever
   produced the trained refusal phrase on retrieved evidence, despite `train-style-02`.
4. **Base-only (no retrieval)** answers 13/14 questions with coverage 0.05 and plain
   inventions ("The usual standard shipping time for a refund is 30 days"). Retrieval is
   clearly necessary. Base-only's 0.79 decision accuracy only reflects that it nearly
   always answers on a set where most cases are supported.

### Retrieval threshold

Retrieval itself is not the bottleneck on this set: recall@3 = MRR = evidence
recall = 1.00. The abstention decision is. On top-1 cosine scores
(`reports/threshold_analysis.md`), the lowest supported case (`eval-duplicate-payment`,
0.547) sits below the highest unsupported case (`eval-bank-chargeback`, 0.631), so **no
single threshold is correct on all 14 cases**. MIN_SCORE = 0.40 accepts 0 false
abstentions in exchange for 2/4 false answers. Any value from 0.21 to 0.51 gives that same
outcome on this set. 0.40 sits in the middle of that band, so small score shifts on new
questions don't flip known-supported cases. Raising it to 0.55 would block `eval-shipping-compensation`, but also
`eval-duplicate-payment`, an answerable policy question. A dense top-1 score cannot
separate "the topic matches" from "the specific fact is covered", and that limits both
systems whatever the fine-tuning does.

### Cost

| item | measured |
|---|---|
| training | 328.6 s on CPU (Docker, Intel Mac), 16 examples × 8 epochs |
| adapter | 921,600 trainable params (0.68% of 135M); 3.7 MB safetensors, saved separately |
| inference | mean latency about equal to baseline (see aggregate table); the unmerged adapter's extra matmuls are offset by shorter outputs |
| memory | one extra 3.7 MB weight set; base weights shared if both systems are served |

Training and serving cost is negligible at this scale. The real costs are maintenance:
the adapter is tied to the base-model revision, the system prompt and the
`[source] text` context format, so it must be retrained and re-benchmarked whenever any of
them change. Policy text changes don't require retraining, because the adapter's
behaviour is to copy the evidence it is shown.

## Recommendation: revise, do not ship as-is

Keep the hybrid direction; it is the only configuration that produces releasable,
correctly attributed answers (10/10 vs 0/10). Don't ship this adapter yet: the measured
gain is mostly citation formatting and evidence copying, one released answer is wrong
(`eval-refund-ticket`), one is empty (`eval-pause`), and it doesn't refuse when evidence
is off-topic. Before any further training effort, revise in this order:

1. **Validator (no training needed):** reject answers whose text outside citations is
   shorter than a few words, or that contain runs of repeated tags. This would have
   blocked `eval-pause`.
2. **Training data:** add training-only examples whose evidence is *related but
   insufficient*, with the refusal as the target answer. Also add examples where the
   answer must reason across a boundary (e.g. "12 hours before" vs "24-hour window").
   Write them fresh; never copy held-out cases.
3. **Abstention gate:** add a second signal on top of top-1 cosine (a cross-encoder
   reranker or a question-vs-chunk entailment check) to stop the two leaking unsupported
   cases. That helps both systems.

## Answers to the submission questions

1. **Which held-out behaviours changed after loading the adapter?** Citation behaviour,
   from none to always and always valid. Released answers went from 0/10 to 10/10.
   Coverage went from 0.00 to 0.75, raw coverage from 0.55 to 0.75, style from 0.59 to
   0.80, and decision accuracy from 0.29 to 0.86. Outputs became extractive copies of the
   evidence. Two behaviours did not change: no model-initiated abstention, and answers
   on leaked unsupported cases.
2. **Evidence use, style, both, or neither?** Mainly evidence *attribution* (citing
   retrieved sources) plus a modest gain in content (+0.20 raw coverage). Style improved
   only partly: answers are cited and usually short, but rarely open with the direct
   answer, and some degenerate into loops.
3. **Which retrieval errors limit both systems?** Topic-matching distractors that clear
   the threshold: `eval-bank-chargeback` → `refunds#2` (0.631) and
   `eval-shipping-compensation` → `shipping#0` (0.514). Supported and unsupported scores
   overlap, so no MIN_SCORE fixes this. Lower-ranked off-topic chunks above the threshold
   (`response-style#0`, `subscriptions#1`) also reach the prompt and get copied.
4. **Does the improvement justify training and maintenance?** At this cost (~5 CPU
   minutes, 3.7 MB), yes, as an experiment worth continuing, but not as a production
   decision. Most of the gain could plausibly come from a cheaper non-trained fix, and the
   adapter adds failure modes (empty loops, confident cited inventions) that the baseline
   didn't show only because nothing it produced was released.
5. **What experiment would most reduce uncertainty?** A third, untrained system: baseline
   RAG plus a stronger citation instruction or a one-shot example, or deterministic
   attachment of the top evidence ID to the draft. Run it on the same cases, ideally with a
   larger held-out set of ~50 cases including more near-miss unsupported questions. If it
   reaches similar coverage and faithfulness, the adapter's value is only formatting and
   it should be rejected. If the hybrid still leads on raw coverage and refusals once
   formatting is equalised, adapter training is justified.
