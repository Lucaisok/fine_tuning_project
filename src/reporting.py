"""Markdown rendering for side-by-side baseline vs hybrid evidence."""

from src.config import Settings
from src.generation import AnswerResult
from src.retrieval import RetrievalResult

Run = tuple[str | None, bool | None, RetrievalResult, list[AnswerResult]]


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ") or "—"


def render_comparison(settings: Settings, runs: list[Run]) -> str:
    lines = [
        "# Comparable Systems: Baseline RAG vs Hybrid RAG + LoRA",
        "",
        "Both systems share one retriever, one evidence set per question, one prompt "
        "(`src/prompts.py`), greedy decoding, and one validator (`src/generation.py`). "
        "The only difference is whether the LoRA adapter is loaded.",
        "",
        f"- Base model: `{settings.base_model}` @ `{settings.base_model_revision}`",
        f"- Adapter: `{settings.adapter_path.relative_to(settings.adapter_path.parents[1])}`",
        f"- Embeddings: `{settings.embedding_model}` @ `{settings.embedding_revision}`",
        f"- top_k={settings.top_k}, MIN_SCORE={settings.min_score}, max_new_tokens={settings.max_new_tokens}",
        "",
        "Statuses: **answered** (all citations were retrieved), **abstained** (below the "
        "evidence threshold, or the model declined), **rejected** (citation validation failed; "
        "the draft is never shown to a customer).",
        "",
    ]
    for case_id, should_abstain, retrieval, results in runs:
        header = case_id or "ad-hoc question"
        lines += [f"## {header}", "", f"**Question:** {results[0].question}", ""]
        if should_abstain is not None:
            lines += [f"Expected behaviour: {'abstain' if should_abstain else 'answer'}.", ""]
        lines += ["**Retrieved (shared by both systems):**", ""]
        for hit in retrieval.hits:
            used = "used" if hit.score >= retrieval.min_score else "below threshold"
            lines.append(
                f"- `{hit.score:.3f}` [{hit.chunk.doc_id}#{hit.chunk.position}] ({used}) {hit.chunk.text}"
            )
        lines += [
            "",
            "| system | status | reason | citations | generation s | answer |",
            "|---|---|---|---|---|---|",
        ]
        for r in results:
            lines.append(
                f"| {r.system} | **{r.status}** | {_cell(r.reason)} | {_cell(', '.join(r.citations))} "
                f"| {r.generation_seconds:.2f} | {_cell(r.answer)} |"
            )
        lines.append("")
    return "\n".join(lines)
