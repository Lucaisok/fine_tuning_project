"""Command-line entry point: `python -m src <command>`."""

from pathlib import Path

import click

from src.config import PROJECT_ROOT, Settings
from src.data import DataValidationError, validate
from src.retrieval import SentenceTransformerEmbedder, build_retriever, load_chunks


def _embedder(settings: Settings) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_revision)


@click.group()
def cli() -> None:
    """Northstar hybrid RAG + LoRA support assistant."""


@cli.command("inspect-data")
def inspect_data() -> None:
    """Validate policies, training examples, and evaluation cases."""
    s = Settings.from_env()
    try:
        report = validate(s.knowledge_base_dir, s.training_file, s.evaluation_file)
    except DataValidationError as exc:
        raise click.ClickException(f"data validation failed:\n{exc}") from exc
    supported = sum(not c.should_abstain for c in report.evaluation)
    click.echo(f"sources ({len(report.source_ids)}): {', '.join(report.source_ids)}")
    click.echo(f"training examples: {len(report.training)}")
    click.echo(
        f"evaluation cases: {len(report.evaluation)} "
        f"({supported} supported, {len(report.evaluation) - supported} should abstain)"
    )
    for warning in report.warnings:
        click.echo(f"WARNING: {warning}")
    click.echo("OK: all hard checks passed")


@cli.command()
@click.option("--limit", default=5, help="How many sample chunks to print.")
def chunks(limit: int) -> None:
    """Show sample chunks with their source metadata."""
    s = Settings.from_env()
    all_chunks = load_chunks(s.knowledge_base_dir)
    click.echo(f"{len(all_chunks)} chunks")
    for c in all_chunks[:limit]:
        click.echo(f"[{c.doc_id}#{c.position}] {c.title}: {c.text[:90]}...")


@cli.command()
@click.argument("question")
def retrieve(question: str) -> None:
    """Retrieve evidence for one question and show the abstention decision."""
    s = Settings.from_env()
    retriever = build_retriever(s.knowledge_base_dir, _embedder(s), s.top_k, s.min_score)
    result = retriever.retrieve(question)
    for hit in result.hits:
        mark = "+" if hit.score >= s.min_score else "-"
        click.echo(f"{mark} {hit.score:.3f} [{hit.chunk.doc_id}#{hit.chunk.position}] {hit.chunk.text[:80]}...")
    click.echo(f"decision: {'SUPPORTED' if result.supported else 'ABSTAIN'} (min_score={s.min_score})")


@cli.command()
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=PROJECT_ROOT / "reports" / "threshold_analysis.md",
    show_default=True,
)
def threshold(output: Path) -> None:
    """Score every eval question and report where the evidence threshold should sit."""
    s = Settings.from_env()
    report = validate(s.knowledge_base_dir, s.training_file, s.evaluation_file)
    retriever = build_retriever(s.knowledge_base_dir, _embedder(s), s.top_k, s.min_score)

    rows = []
    for case in report.evaluation:
        result = retriever.retrieve(case.question)
        top = result.hits[0]
        rows.append((case, top.score, top.chunk.doc_id))
    sup = [score for case, score, _ in rows if not case.should_abstain]
    uns = [score for case, score, _ in rows if case.should_abstain]
    lo, hi = max(uns), min(sup)
    margin = hi - lo
    # Sweep candidate thresholds: false answers = unsupported cases let through,
    # false abstentions = supported cases blocked.
    sweep = []
    for t in [round(0.20 + 0.05 * i, 2) for i in range(11)]:
        false_answer = sum(score >= t for score in uns)
        false_abstain = sum(score < t for score in sup)
        sweep.append((t, false_answer, false_abstain))

    lines = [
        "# Retrieval Threshold Analysis",
        "",
        f"Embedding model: `{s.embedding_model}` @ `{s.embedding_revision}`; "
        f"top_k={s.top_k}; configured MIN_SCORE={s.min_score}.",
        "",
        "| case | should abstain | top-1 score | top-1 source | decision at MIN_SCORE |",
        "|---|---|---|---|---|",
    ]
    for case, score, doc in sorted(rows, key=lambda r: -r[1]):
        decision = "supported" if score >= s.min_score else "abstain"
        ok = decision == ("abstain" if case.should_abstain else "supported")
        lines.append(
            f"| {case.id} | {case.should_abstain} | {score:.3f} | {doc} | {decision} {'✓' if ok else '✗'} |"
        )
    lines += [
        "",
        f"- Highest unsupported score: **{lo:.3f}**",
        f"- Lowest supported score: **{hi:.3f}**",
        f"- Separation margin: **{margin:.3f}** "
        + ("(classes are separable)" if margin > 0 else "(classes overlap — no threshold is perfect)"),
        "",
        "## Threshold sweep",
        "",
        "| threshold | unsupported answered (false answer) | supported blocked (false abstain) |",
        "|---|---|---|",
        *(f"| {t:.2f} | {fa}/{len(uns)} | {fb}/{len(sup)} |" for t, fa, fb in sweep),
        "",
    ]
    text = "\n".join(lines)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    click.echo(text)
    click.echo(f"written to {output}")


@cli.command()
@click.option(
    "--report",
    type=click.Path(path_type=Path),
    default=PROJECT_ROOT / "reports" / "training_run.md",
    show_default=True,
    help="Where to write the configuration and loss-history summary.",
)
def train(report: Path) -> None:
    """Validate the data, then train and save the LoRA adapter."""
    from src.training import train_adapter, write_training_report

    s = Settings.from_env()
    try:
        data = validate(s.knowledge_base_dir, s.training_file, s.evaluation_file)
    except DataValidationError as exc:
        raise click.ClickException(f"data validation failed:\n{exc}") from exc
    result = train_adapter(s, data.training, log=click.echo)
    write_training_report(result, report)
    click.echo(f"training report written to {report}")


@cli.command()
@click.argument("question")
@click.option("--no-adapter", is_flag=True, help="Generate with the unchanged base model instead.")
def generate(question: str, no_adapter: bool) -> None:
    """Reload the saved adapter and answer QUESTION from retrieved evidence."""
    from src.prompts import format_evidence
    from src.training import generate as run_generation
    from src.training import load_generator

    s = Settings.from_env()
    retriever = build_retriever(s.knowledge_base_dir, _embedder(s), s.top_k, s.min_score)
    result = retriever.retrieve(question)
    if not result.supported:
        click.echo(f"ABSTAIN: no evidence above MIN_SCORE={s.min_score}")
        return
    context = format_evidence((h.chunk.doc_id, h.chunk.text) for h in result.evidence)
    try:
        tokenizer, model = load_generator(s, use_adapter=not no_adapter)
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"model: {s.base_model} {'(base only)' if no_adapter else f'+ adapter {s.adapter_path}'}")
    click.echo(f"evidence:\n{context}\n")
    click.echo(run_generation(tokenizer, model, context, question, s.max_new_tokens))
