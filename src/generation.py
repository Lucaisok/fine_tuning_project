"""Comparable answer paths: baseline RAG and hybrid RAG + LoRA share everything but the weights.

Both systems go through the same `AnswerPipeline`:

    retrieve -> evidence threshold -> shared prompt -> generate -> validate citations

The pipeline takes the generator as a plain callable, so the only thing that
differs between the two systems is which model sits behind that callable. Retrieval
can be computed once and passed to both systems, guaranteeing identical evidence.
"""

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum

from src.prompts import format_evidence
from src.retrieval import RetrievalResult, Retriever

# A generator maps (evidence context, question) -> raw model text.
GenerateFn = Callable[[str, str], str]

# Source IDs are knowledge-base filename stems, e.g. [refunds], [account-security].
CITATION_PATTERN = re.compile(r"\[([a-z0-9][a-z0-9_-]*)\]")

# Phrases that mean the model itself declined; taken from the response-style policy
# and the shared system prompt, so both systems are judged by the same wording.
ABSTENTION_MARKERS = (
    "approved material is insufficient",
    "cannot confirm",
)


class Status(StrEnum):
    ANSWERED = "answered"
    ABSTAINED = "abstained"
    REJECTED = "rejected"


@dataclass(frozen=True)
class AnswerResult:
    system: str
    question: str
    status: Status
    reason: str  # why this status was assigned; empty for a valid answer
    answer: str  # raw model text (kept for audit even when rejected); empty if never generated
    citations: list[str]
    evidence_ids: list[str]  # sources the model was shown, in retrieval order
    top_score: float
    generation_seconds: float  # 0.0 when the threshold abstained before generation
    retrieval_seconds: float = 0.0

    @property
    def latency_seconds(self) -> float:
        return self.retrieval_seconds + self.generation_seconds

    @property
    def customer_text(self) -> str:
        """What may be shown to a customer: rejected drafts are never released."""
        if self.status is Status.ANSWERED:
            return self.answer
        if self.status is Status.ABSTAINED:
            return self.answer or "The approved material is insufficient. Escalate for manual review."
        return "The draft failed citation validation. Escalate for manual review."


@dataclass(frozen=True)
class Validation:
    status: Status
    reason: str
    citations: list[str] = field(default_factory=list)


def extract_citations(text: str) -> list[str]:
    """Bracketed source IDs in order of first appearance, without duplicates."""
    return list(dict.fromkeys(CITATION_PATTERN.findall(text)))


def is_abstention(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in ABSTENTION_MARKERS)


def validate_answer(text: str, evidence_ids: set[str]) -> Validation:
    """Deterministic gate applied identically to both systems.

    Order matters: an invented citation is a rejection even inside a refusal,
    because it means the model referenced material it was never shown.
    """
    citations = extract_citations(text)
    if not text.strip():
        return Validation(Status.REJECTED, "empty answer", citations)
    unretrieved = [c for c in citations if c not in evidence_ids]
    if unretrieved:
        return Validation(Status.REJECTED, f"cites sources that were not retrieved: {', '.join(unretrieved)}", citations)
    if is_abstention(text):
        return Validation(Status.ABSTAINED, "model declined: evidence insufficient", citations)
    if not citations:
        return Validation(Status.REJECTED, "answer has no source citation", citations)
    return Validation(Status.ANSWERED, "", citations)


class AnswerPipeline:
    """One system: a retriever plus a generator. Construct two of these to compare."""

    def __init__(self, name: str, retriever: Retriever, generate: GenerateFn) -> None:
        self.name, self.retriever, self.generate = name, retriever, generate

    def answer(self, question: str, retrieval: RetrievalResult | None = None) -> AnswerResult:
        retrieval_seconds = 0.0
        if retrieval is None:
            start = time.perf_counter()
            retrieval = self.retriever.retrieve(question)
            retrieval_seconds = time.perf_counter() - start

        evidence = retrieval.evidence
        evidence_ids = list(dict.fromkeys(h.chunk.doc_id for h in evidence))
        common = dict(
            system=self.name,
            question=question,
            evidence_ids=evidence_ids,
            top_score=retrieval.top_score,
            retrieval_seconds=retrieval_seconds,
        )

        if not retrieval.supported:
            return AnswerResult(
                status=Status.ABSTAINED,
                reason=f"no evidence above MIN_SCORE={retrieval.min_score:.2f} (top={retrieval.top_score:.3f})",
                answer="",
                citations=[],
                generation_seconds=0.0,
                **common,
            )

        context = format_evidence((h.chunk.doc_id, h.chunk.text) for h in evidence)
        start = time.perf_counter()
        text = self.generate(context, question).strip()
        generation_seconds = time.perf_counter() - start

        check = validate_answer(text, set(evidence_ids))
        return AnswerResult(
            status=check.status,
            reason=check.reason,
            answer=text,
            citations=check.citations,
            generation_seconds=generation_seconds,
            **common,
        )


def compare(
    question: str, retriever: Retriever, systems: list[AnswerPipeline]
) -> tuple[RetrievalResult, list[AnswerResult]]:
    """Retrieve once, then hand the identical evidence to every system."""
    start = time.perf_counter()
    retrieval = retriever.retrieve(question)
    elapsed = time.perf_counter() - start
    results = []
    for system in systems:
        results.append(replace(system.answer(question, retrieval), retrieval_seconds=elapsed))
    return retrieval, results


def model_generator(tokenizer, model, max_new_tokens: int) -> GenerateFn:
    """Wrap a loaded (tokenizer, model) pair as a GenerateFn using the shared prompt."""
    from src.training import generate

    def run(context: str, question: str) -> str:
        return generate(tokenizer, model, context, question, max_new_tokens)

    return run


def build_systems(settings, retriever: Retriever) -> list[AnswerPipeline]:
    """Baseline (base weights) and hybrid (base + saved adapter), same retriever and prompt."""
    from src.training import load_generator

    base_tok, base_model = load_generator(settings, use_adapter=False)
    lora_tok, lora_model = load_generator(settings, use_adapter=True)
    return [
        AnswerPipeline("baseline-rag", retriever, model_generator(base_tok, base_model, settings.max_new_tokens)),
        AnswerPipeline("hybrid-rag-lora", retriever, model_generator(lora_tok, lora_model, settings.max_new_tokens)),
    ]
