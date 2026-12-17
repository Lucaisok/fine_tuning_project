# LoRA Training Run

## Configuration

| setting | value |
|---|---|
| base model | `HuggingFaceTB/SmolLM2-135M-Instruct` |
| base revision | `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| prompt format | tokenizer chat template (ChatML): system=SYSTEM_PROMPT, user='Evidence:\n[source_id] text...\n\nQuestion: ...', assistant=answer + eos; loss on assistant tokens only |
| target modules | q_proj, k_proj, v_proj, o_proj |
| rank / alpha / dropout | 8 / 16 / 0.05 |
| batch size | 4 (micro-batch 1, gradient accumulation) |
| max sequence length | 256 |
| epochs | 8 |
| learning rate | 0.0002 (AdamW, no schedule, grad clip 1.0) |
| random seed | 42 |
| device | cpu |
| training examples | 16 (truncated: 0) |
| trainable / total params | 921,600 / 135,436,608 (0.6805%) |
| adapter output | `support-lora-adapter` under `ADAPTER_PATH` (git-ignored) |
| wall time | 328.6s |

## Loss history (mean per epoch)

| epoch | loss |
|---|---|
| 1 | 1.8770 |
| 2 | 1.7949 |
| 3 | 1.6898 |
| 4 | 1.5595 |
| 5 | 1.4098 |
| 6 | 1.2604 |
| 7 | 1.2141 |
| 8 | 1.1413 |

Per-step losses (32 steps) are in `training_metadata.json` next to the adapter.

A falling training loss only shows the optimizer fitted 16 examples; whether the adapter
helps is decided on the held-out benchmark (Milestone 4).
