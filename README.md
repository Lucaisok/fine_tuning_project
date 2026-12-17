# Northstar Hybrid Support Assistant: RAG + LoRA

A support assistant for the fictional Northstar team. It retrieves current policy
evidence from approved Markdown sources and generates short, cited replies with a small
local model. The project asks one question: **does a locally trained LoRA adapter improve
on plain RAG enough to justify training and maintaining it?** Both systems run on the same
held-out cases with the same retriever, prompt, and checks, so the adapter is the only
difference.

See [project-description.md](project-description.md) for the full brief.

## Architecture

```mermaid
flowchart LR
    KB["data/knowledge_base/*.md"] --> CH["Chunk per paragraph<br/>(doc_id, title, position, text)"]
    CH --> EMB["MiniLM embeddings"] --> QD[("Qdrant<br/>cosine")]
    TR["data/training/*.jsonl"] --> LORA["PEFT LoRA training<br/>answer-token loss"] --> AD["artifacts/support-lora-adapter"]
    Q["Question"] --> RET["Retrieve top-k=3"]
    QD --> RET
    RET --> TH{"top-1 ≥ MIN_SCORE?"}
    TH -- no --> ABS["abstained"]
    TH -- yes --> P["Shared prompt<br/>[source_id] evidence"]
    P --> BASE["Baseline RAG<br/>SmolLM2-135M"]
    P --> HYB["Hybrid RAG + LoRA<br/>SmolLM2-135M + adapter"]
    AD --> HYB
    BASE --> V{"Citation validator"}
    HYB --> V
    V --> OUT["answered / abstained / rejected"]
    OUT --> EV["Benchmark on data/evaluation/cases.json"]
```

| module | responsibility |
|---|---|
| [src/config.py](src/config.py) | settings from `.env`; pinned model revisions |
| [src/data.py](src/data.py) | validation of policies, training examples, and eval cases, including train/eval separation |
| [src/retrieval.py](src/retrieval.py) | paragraph chunking, Sentence-Transformers embeddings, Qdrant index, top-k + threshold |
| [src/prompts.py](src/prompts.py) | the one prompt format used for training, baseline, and hybrid |
| [src/training.py](src/training.py) | explicit PyTorch + PEFT LoRA loop; saves only the adapter; greedy generation |
| [src/generation.py](src/generation.py) | shared answer pipeline and citation validator (`answered` / `abstained` / `rejected`) |
| [src/evaluation.py](src/evaluation.py) | benchmark metrics: retrieval scored once, answers scored per system |
| [src/reporting.py](src/reporting.py) | Markdown reports |
| [src/cli.py](src/cli.py) | `python -m src <command>` |

Key rules:

- **Retrieval threshold:** if the best match scores below `MIN_SCORE`, the system abstains
  without calling the model. Hits below the threshold are never shown to the model and
  can't be cited.
- **Citation validator:** an answer is released only if it cites at least one
  `[source_id]` and every citation was in the evidence the model saw. A refusal phrase
  makes it *abstained*; anything else is *rejected* and never shown to a customer.

## Setup

PyTorch has no wheels for Intel Macs, so the project runs in Docker. The image installs
the locked dependencies, the source is mounted at runtime, and Hugging Face downloads are
cached in a named volume.

```bash
cp .env.example .env          # local defaults; no API key needed
docker compose build
docker compose run --rm app uv run python -m src --help
```

On platforms with PyTorch wheels you can run `uv sync` and use the same commands without
the `docker compose run --rm app` prefix.

## Commands

Run each command with the `docker compose run --rm app` prefix.

| command | output |
|---|---|
| `uv run python -m src inspect-data` | data validation summary and warnings |
| `uv run python -m src chunks` | sample chunks with source metadata |
| `uv run python -m src retrieve "<question>"` | top-k hits and the abstention decision |
| `uv run python -m src threshold` | [reports/threshold_analysis.md](reports/threshold_analysis.md) |
| `uv run python -m src train` | adapter in `artifacts/` and [reports/training_run.md](reports/training_run.md) |
| `uv run python -m src generate "<question>" [--no-adapter]` | one answer from the hybrid or baseline |
| `uv run python -m src compare --case <id>` | baseline vs hybrid on identical evidence ([example](reports/comparable_systems.md)) |
| `uv run python -m src benchmark` | [reports/evaluation_report.md](reports/evaluation_report.md) and `artifacts/benchmark.json` |
| `uv run pytest -q tests` | tests; these use scripted generators and a hash embedder, so no model download |

Configuration is set in `.env` (see [.env.example](.env.example)): `TOP_K=3`,
`MIN_SCORE=0.40`, `MAX_NEW_TOKENS=80`, and LoRA training at 8 epochs, lr 2e-4, seed 42.
Generated adapters, vector storage, and traces stay under the git-ignored `artifacts/`.

## Results

Fourteen held-out cases: 10 the policies can answer and 4 they can't. Every metric is a
deterministic rule and needs no API key; the definitions are in the report.

| system | coverage | faithfulness | style | decision accuracy | answered / abstained / rejected | mean latency |
|---|---|---|---|---|---|---|
| base-only (no retrieval) | 0.05 | n/a | 0.59 | 0.79 | 13 / 1 / 0 | 4.3 s |
| baseline RAG | 0.00 | 0.29 | 0.59 | 0.29 | 0 / 2 / 12 | 6.2 s |
| hybrid RAG + LoRA | 0.75 | 0.86 | 0.80 | 0.86 | 12 / 2 / 0 | 5.6 s |

Retrieval: recall@3 = MRR = 1.00. The threshold lets 2 of the 4 unsupported questions
through, and no single threshold separates them on this set.

**Recommendation: revise the hybrid, don't ship it as-is.** The adapter takes released
answers from 0/10 to 10/10, but most of the gain is citation formatting and copying the
evidence: on drafts before the citation check, coverage rises only from 0.55 to 0.75.
The hybrid still releases one wrong answer and one answer that is nothing but citation
tags, and it confidently answers both unsupported questions that pass the threshold.
Next steps, in order: tighten the validator, add training examples where the evidence is
related but insufficient, add a second abstention signal, and compare against an untrained
citation fix. The full analysis and the answers to the five submission questions are in
[reports/evaluation_report.md](reports/evaluation_report.md).

## Repository layout

```text
data/          knowledge_base/ (policies), training/ (LoRA examples), evaluation/ (held-out cases)
src/           implementation (see Architecture)
tests/         data contracts, retrieval metadata, abstention, citations, training, metrics, reports
reports/       threshold, training, comparison and evaluation reports; analysis.md is hand-written
solution/      the course's reference implementation, not used by src/
artifacts/     git-ignored adapter and benchmark trace
```

## References

- [Hugging Face PEFT LoRA guide](https://huggingface.co/docs/peft/developer_guides/lora)
- [Sentence Transformers semantic search](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)
- [Qdrant local quickstart](https://qdrant.tech/documentation/quickstart/)
- [Ragas metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/)
