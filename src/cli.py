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
    """Answer QUESTION through the shared pipeline (hybrid by default, baseline with --no-adapter)."""
    from src.generation import AnswerPipeline, model_generator
    from src.training import load_generator

    s = Settings.from_env()
    retriever = build_retriever(s.knowledge_base_dir, _embedder(s), s.top_k, s.min_score)
    try:
        tokenizer, model = load_generator(s, use_adapter=not no_adapter)
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc)) from exc
    name = "baseline-rag" if no_adapter else "hybrid-rag-lora"
    result = AnswerPipeline(name, retriever, model_generator(tokenizer, model, s.max_new_tokens)).answer(question)
    click.echo(f"system: {name} ({s.base_model}{'' if no_adapter else f' + adapter {s.adapter_path}'})")
    click.echo(f"evidence: {', '.join(result.evidence_ids) or '-'} (top score {result.top_score:.3f})")
    click.echo(f"status: {result.status.upper()}{f' — {result.reason}' if result.reason else ''}")
    click.echo(f"\n{result.answer or result.customer_text}")


@cli.command()
@click.option("--case", "case_ids", multiple=True, help="Evaluation case ID to run (repeatable).")
@click.option("--question", "questions", multiple=True, help="Free-text question to run (repeatable).")
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Write a Markdown evidence report to this path.",
)
def compare(case_ids: tuple[str, ...], questions: tuple[str, ...], output: Path | None) -> None:
    """Run baseline RAG and hybrid RAG + LoRA on the same questions and the same evidence."""
    from src.generation import build_systems, compare as run_compare
    from src.reporting import render_comparison

    s = Settings.from_env()
    data = validate(s.knowledge_base_dir, s.training_file, s.evaluation_file)
    cases = {c.id: c for c in data.evaluation}
    unknown = [c for c in case_ids if c not in cases]
    if unknown:
        raise click.ClickException(f"unknown case IDs: {', '.join(unknown)}")
    items = [(cid, cases[cid].question, cases[cid].should_abstain) for cid in case_ids]
    items += [(None, q, None) for q in questions]
    if not items:
        raise click.ClickException("give at least one --case or --question")

    retriever = build_retriever(s.knowledge_base_dir, _embedder(s), s.top_k, s.min_score)
    try:
        systems = build_systems(s, retriever)
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc)) from exc

    runs = []
    for case_id, question, should_abstain in items:
        retrieval, results = run_compare(question, retriever, systems)
        runs.append((case_id, should_abstain, retrieval, results))
        click.echo(f"\n=== {case_id or 'question'}: {question}")
        click.echo(f"evidence: {', '.join(results[0].evidence_ids) or '-'} (top {retrieval.top_score:.3f})")
        for r in results:
            reason = f" — {r.reason}" if r.reason else ""
            click.echo(f"[{r.system}] {r.status.upper()}{reason} ({r.generation_seconds:.2f}s)")
            if r.answer:
                click.echo(f"    {r.answer}")

    if output is not None:
        text = render_comparison(s, runs)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        click.echo(f"\nreport written to {output}")


@cli.command()
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=PROJECT_ROOT / "reports" / "evaluation_report.md",
    show_default=True,
)
@click.option(
    "--trace",
    type=click.Path(path_type=Path),
    default=PROJECT_ROOT / "artifacts" / "benchmark.json",
    show_default=True,
    help="Raw per-case JSON trace (git-ignored).",
)
@click.option("--skip-base-only", is_flag=True, help="Do not run the no-retrieval base-model system.")
@click.option("--limit", type=int, default=None, help="Only run the first N cases (smoke test).")
def benchmark(output: Path, trace: Path, skip_base_only: bool, limit: int | None) -> None:
    """Run every system on the held-out cases and write the evaluation report."""
    import json

    from src.evaluation import BaseOnlySystem, run_benchmark
    from src.generation import build_systems, model_generator
    from src.reporting import ANALYSIS_FILE, render_benchmark
    from src.training import METADATA_FILE

    s = Settings.from_env()
    try:
        data = validate(s.knowledge_base_dir, s.training_file, s.evaluation_file)
    except DataValidationError as exc:
        raise click.ClickException(f"data validation failed:\n{exc}") from exc
    cases = data.evaluation[:limit] if limit else data.evaluation

    retriever = build_retriever(s.knowledge_base_dir, _embedder(s), s.top_k, s.min_score)
    try:
        systems = build_systems(s, retriever)
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc)) from exc
    base_only = None
    if not skip_base_only:
        # Reuse the baseline's base weights: same model, just no evidence.
        base_only = BaseOnlySystem(systems[0].generate)

    # Warm up embeddings and both models so the first case's latency is not a load cost.
    retriever.retrieve("warm-up")
    for system in systems:
        system.generate("[refunds] warm-up", "warm-up?")

    bench = run_benchmark(cases, retriever, systems, base_only, log=click.echo)

    meta_path = s.adapter_path / METADATA_FILE
    training = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    analysis_path = output.parent / ANALYSIS_FILE
    analysis = analysis_path.read_text(encoding="utf-8") if analysis_path.exists() else None

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_benchmark(s, bench, training, analysis), encoding="utf-8")
    trace.parent.mkdir(parents=True, exist_ok=True)
    trace.write_text(json.dumps(bench.to_json(), indent=2), encoding="utf-8")

    for sm in bench.summaries.values():
        click.echo(
            f"{sm.system:16} coverage={sm.coverage:.3f} faithful={sm.faithfulness if sm.faithfulness is None else round(sm.faithfulness, 3)} "
            f"style={sm.style:.3f} decision={sm.decision_accuracy:.3f} mean_latency={sm.latency_mean:.2f}s"
        )
    click.echo(f"report written to {output}; trace written to {trace}")
