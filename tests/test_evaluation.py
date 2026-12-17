"""Benchmark metric and report tests with scripted generators: no model download."""

import pytest

from src.config import Settings
from src.data import EvalCase
from src.evaluation import (
    BASE_ONLY,
    BaseOnlySystem,
    contains_term,
    run_benchmark,
    style_checks,
    term_coverage,
)
from src.generation import AnswerPipeline
from src.reporting import render_benchmark
from src.retrieval import Chunk, Hit, RetrievalResult


def _hit(doc_id: str, score: float) -> Hit:
    return Hit(Chunk(doc_id=doc_id, title=doc_id, position=0, text=f"{doc_id} policy text."), score)


class ByQuestionRetriever:
    def __init__(self, results: dict[str, RetrievalResult]) -> None:
        self.results, self.calls = results, 0

    def retrieve(self, question: str) -> RetrievalResult:
        self.calls += 1
        return self.results[question]


def _case(cid: str, question: str, sources: list[str], terms: list[str], forbidden=(), abstain=False) -> EvalCase:
    return EvalCase(
        id=cid,
        question=question,
        expected_sources=sources,
        required_terms=terms,
        forbidden_terms=list(forbidden),
        should_abstain=abstain,
    )


CASES = [
    _case("c-refund", "refund?", ["refunds"], ["24 hours", "outside"], ["eligible inside"]),
    _case("c-ship", "ship?", ["shipping"], ["three to five business days"]),
    _case("c-menu", "menu?", [], [], abstain=True),  # below threshold
    _case("c-chargeback", "chargeback?", [], [], abstain=True),  # clears threshold anyway
]
RETRIEVALS = {
    "refund?": RetrievalResult([_hit("subscriptions", 0.6), _hit("refunds", 0.5)], 0.40),
    "ship?": RetrievalResult([_hit("shipping", 0.8)], 0.40),
    "menu?": RetrievalResult([_hit("shipping", 0.1)], 0.40),
    "chargeback?": RetrievalResult([_hit("refunds", 0.6)], 0.40),
}
BASELINE = {
    "refund?": "Based on the evidence, it is outside 24 hours.",  # no citation -> rejected
    "ship?": "Usually three to five business days. [shipping]",
    "chargeback?": "About ten days. [refunds]",  # unsupported, but answered
}
HYBRID = {
    "refund?": "No, inside 24 hours is outside the refund window [refunds]. Offer a credit.",
    "ship?": "[shipping] [shipping] [shipping]",  # degenerate loop, no required term
    "chargeback?": "The approved material is insufficient. Escalate for manual review.",
}


def _scripted(replies: dict[str, str]):
    return lambda context, question: replies[question]


@pytest.fixture
def bench():
    retriever = ByQuestionRetriever(RETRIEVALS)
    systems = [
        AnswerPipeline("baseline-rag", retriever, _scripted(BASELINE)),
        AnswerPipeline("hybrid-rag-lora", retriever, _scripted(HYBRID)),
    ]
    base = BaseOnlySystem(lambda context, question: "I cannot confirm that." if question == "menu?" else "Yes.")
    return run_benchmark(CASES, retriever, systems, base)


@pytest.mark.parametrize(
    ("text", "term", "found"),
    [("This is NOT allowed", "not", True), ("See the note", "not", False), ("30-day window", "30-day", True)],
)
def test_terms_match_whole_phrases_case_insensitively(text: str, term: str, found: bool) -> None:
    assert contains_term(text, term) is found


def test_term_coverage_is_a_fraction_and_empty_terms_score_one() -> None:
    assert term_coverage("outside the window", ["24 hours", "outside"]) == 0.5
    assert term_coverage("anything", []) == 1.0


def test_style_rules_flag_filler_length_missing_citation_and_loops() -> None:
    assert all(style_checks("No, it is outside the window [refunds]. Offer a credit.").values())
    checks = style_checks("Based on the evidence, yes.")
    assert not checks["direct_opening"] and not checks["cited"]
    assert not style_checks("[refunds] Yes.")["direct_opening"]
    assert not style_checks(" ".join(["word"] * 61) + " [refunds]")["concise"]
    assert not style_checks("Yes [a] [a] [a]")["no_repetition"]
    assert not style_checks("Yes it is. Yes it is. [a]")["no_repetition"]


def test_retrieval_is_scored_once_and_shared(bench) -> None:
    r = bench.retrieval
    assert r.recall_at_k == 1.0
    assert r.mrr == pytest.approx((1 / 2 + 1) / 2)  # refunds at rank 2, shipping at rank 1
    assert r.false_answers == ["c-chargeback"] and r.false_abstentions == []
    assert r.threshold_accuracy == 0.75


def test_per_case_scores(bench) -> None:
    base = {a.case_id: a for a in bench.answers["baseline-rag"]}
    hyb = {a.case_id: a for a in bench.answers["hybrid-rag-lora"]}

    # Rejected draft: no released coverage, but raw coverage keeps the diagnostic signal.
    assert base["c-refund"].status == "rejected" and base["c-refund"].coverage == 0.0
    assert base["c-refund"].raw_coverage == 1.0
    assert hyb["c-refund"].coverage == 1.0 and hyb["c-refund"].faithful is True

    # Released but empty of required terms and stylistically degenerate.
    assert hyb["c-ship"].status == "answered" and hyb["c-ship"].coverage == 0.0
    assert hyb["c-ship"].style["no_repetition"] is False

    # Unsupported case that slipped past the threshold: model refusal is the faithful outcome.
    assert base["c-chargeback"].decision_correct is False and base["c-chargeback"].faithful is False
    assert hyb["c-chargeback"].status == "abstained" and hyb["c-chargeback"].decision_correct is True

    # Threshold abstention is correct for both RAG systems and never called the model.
    assert base["c-menu"].status == hyb["c-menu"].status == "abstained"
    assert base["c-menu"].answer == "" and base["c-menu"].style_score == 1.0


def test_system_summaries(bench) -> None:
    b, h = bench.summaries["baseline-rag"], bench.summaries["hybrid-rag-lora"]
    assert (b.answered, b.abstained, b.rejected) == (2, 1, 1)
    assert b.decision_accuracy == 0.5 and h.decision_accuracy == 1.0
    assert b.coverage == 0.5 and h.coverage == 0.5  # (0 + 1) / 2 vs (1 + 0) / 2
    assert h.faithfulness == 1.0 and b.faithfulness == 0.5  # an uninformative but correctly cited reply is still faithful


def test_base_only_has_no_evidence_and_no_faithfulness(bench) -> None:
    rows = bench.answers[BASE_ONLY]
    assert all(r.evidence_ids == [] and r.faithful is None for r in rows)
    assert bench.summaries[BASE_ONLY].faithfulness is None
    menu = next(r for r in rows if r.case_id == "c-menu")
    assert menu.status == "abstained" and menu.decision_correct


def test_report_contains_every_section_case_and_system(bench) -> None:
    text = render_benchmark(Settings.from_env(), bench, training=None, analysis="## Recommendation\n\nKeep it.")
    for heading in ("## Configuration", "## Metric rubric", "## Retrieval", "## Aggregate comparison",
                    "## Per-case comparison", "Hybrid minus baseline RAG", "## Recommendation"):
        assert heading in text
    for case in CASES:
        assert f"### {case.id}" in text
    for system in ("base-only", "baseline-rag", "hybrid-rag-lora"):
        assert f"| {system} |" in text
    assert bench.to_json()["summaries"]["hybrid-rag-lora"]["decision_accuracy"] == 1.0
