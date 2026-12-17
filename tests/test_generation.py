"""Answer-path contract tests with scripted generators: no model download, deterministic."""

import pytest

from src.config import Settings
from src.generation import (
    AnswerPipeline,
    Status,
    compare,
    extract_citations,
    validate_answer,
)
from src.retrieval import Chunk, Hit, HashEmbedder, RetrievalResult, build_retriever


def _hit(doc_id: str, score: float) -> Hit:
    return Hit(Chunk(doc_id=doc_id, title=doc_id, position=0, text=f"{doc_id} policy text."), score)


class FixedRetriever:
    def __init__(self, result: RetrievalResult) -> None:
        self.result, self.calls = result, 0

    def retrieve(self, question: str) -> RetrievalResult:
        self.calls += 1
        return self.result


class Recorder:
    """Scripted generator that records exactly what it was shown."""

    def __init__(self, reply: str) -> None:
        self.reply, self.seen = reply, []

    def __call__(self, context: str, question: str) -> str:
        self.seen.append((context, question))
        return self.reply


SUPPORTED = RetrievalResult([_hit("refunds", 0.7), _hit("shipping", 0.45), _hit("incidents", 0.2)], 0.40)
UNSUPPORTED = RetrievalResult([_hit("shipping", 0.15)], 0.40)


def test_extract_citations_keeps_order_and_dedupes() -> None:
    text = "Yes [refunds]. Then ship [shipping] and refund again [refunds]. [Not An ID]"
    assert extract_citations(text) == ["refunds", "shipping"]


@pytest.mark.parametrize(
    ("text", "status"),
    [
        ("Refund within 30 days. [refunds]", Status.ANSWERED),
        ("Refund within 30 days. [subscriptions]", Status.REJECTED),  # not retrieved
        ("Refund within 30 days.", Status.REJECTED),  # uncited claim
        ("", Status.REJECTED),
        ("The approved material is insufficient. Escalate for manual review.", Status.ABSTAINED),
        ("I cannot confirm this from current policy.", Status.ABSTAINED),
        ("Cannot confirm, see [subscriptions].", Status.REJECTED),  # invented source beats refusal
    ],
)
def test_validation_rules(text: str, status: Status) -> None:
    assert validate_answer(text, {"refunds", "shipping"}).status is status


def test_below_threshold_abstains_without_calling_the_model() -> None:
    gen = Recorder("should never run [shipping]")
    result = AnswerPipeline("s", FixedRetriever(UNSUPPORTED), gen).answer("cafeteria menu?")
    assert result.status is Status.ABSTAINED
    assert "MIN_SCORE" in result.reason
    assert gen.seen == [] and result.generation_seconds == 0.0
    assert result.customer_text.startswith("The approved material is insufficient")


def test_model_only_sees_evidence_above_threshold() -> None:
    gen = Recorder("Yes. [refunds]")
    result = AnswerPipeline("s", FixedRetriever(SUPPORTED), gen).answer("refund?")
    context, question = gen.seen[0]
    assert context == "[refunds] refunds policy text.\n[shipping] shipping policy text."
    assert question == "refund?"
    assert result.evidence_ids == ["refunds", "shipping"]
    assert result.status is Status.ANSWERED and result.citations == ["refunds"]


def test_citing_a_below_threshold_hit_is_rejected() -> None:
    # incidents was retrieved in top-k but not shown to the model, so it may not be cited.
    result = AnswerPipeline("s", FixedRetriever(SUPPORTED), Recorder("Check status. [incidents]")).answer("q")
    assert result.status is Status.REJECTED
    assert "incidents" in result.reason
    assert "failed citation validation" in result.customer_text


def test_compare_retrieves_once_and_gives_both_systems_identical_inputs() -> None:
    retriever = FixedRetriever(SUPPORTED)
    base, hybrid = Recorder("Maybe."), Recorder("Yes, within 30 days. [refunds]")
    systems = [AnswerPipeline("baseline-rag", retriever, base), AnswerPipeline("hybrid-rag-lora", retriever, hybrid)]
    _, results = compare("refund?", retriever, systems)
    assert retriever.calls == 1
    assert base.seen == hybrid.seen
    assert [r.status for r in results] == [Status.REJECTED, Status.ANSWERED]
    assert results[0].retrieval_seconds == results[1].retrieval_seconds


def test_pipeline_runs_on_the_real_knowledge_base() -> None:
    s = Settings.from_env()
    retriever = build_retriever(s.knowledge_base_dir, HashEmbedder(), s.top_k, min_score=0.0)
    gen = Recorder("")
    result = AnswerPipeline("s", retriever, gen).answer("How long does standard shipping take?")
    cited = result.evidence_ids[0]
    gen.reply = f"Three to five business days. [{cited}]"
    assert AnswerPipeline("s", retriever, gen).answer("How long does standard shipping take?").status is Status.ANSWERED
