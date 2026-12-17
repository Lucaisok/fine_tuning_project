"""Shared held-out benchmark: retrieval scored once, answers scored per system.

Every metric here is a deterministic rubric over text, so the benchmark runs with
no API key and gives the same numbers for the same generations. The rubrics are
proxies; the report keeps the raw drafts so a reader can check them by hand.

Systems:
- `base-only`: unchanged base model, no retrieval (context: none). Shows what
  retrieval adds. Nothing to cite, so citation metrics do not apply to it.
- `baseline-rag`: shared retriever + threshold + prompt + validator, base weights.
- `hybrid-rag-lora`: identical, with the LoRA adapter loaded.
"""

import re
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

from src.data import EvalCase
from src.generation import AnswerPipeline, AnswerResult, Status, compare, extract_citations, is_abstention
from src.retrieval import RetrievalResult, Retriever

BASE_ONLY = "base-only"
STYLE_MAX_WORDS = 60
# Openers that delay the direct answer the response-style policy asks for.
FILLER_OPENERS = ("based on", "according to", "as an ai", "i'm sorry", "i am sorry", "sure", "certainly")


# ---------------------------------------------------------------- retrieval


@dataclass(frozen=True)
class RetrievalRow:
    case_id: str
    should_abstain: bool
    expected: list[str]
    retrieved: list[str]  # doc IDs in top-k order, deduplicated
    evidence: list[str]  # doc IDs that cleared MIN_SCORE (what the model is shown)
    top_score: float
    first_relevant_rank: int | None  # 1-based rank of the first expected source in top-k
    threshold_decision: str  # "supported" or "abstain"

    @property
    def threshold_correct(self) -> bool:
        return (self.threshold_decision == "abstain") == self.should_abstain


def retrieval_row(case: EvalCase, retrieval: RetrievalResult) -> RetrievalRow:
    retrieved = list(dict.fromkeys(h.chunk.doc_id for h in retrieval.hits))
    rank = next((i for i, doc in enumerate(retrieved, start=1) if doc in case.expected_sources), None)
    return RetrievalRow(
        case_id=case.id,
        should_abstain=case.should_abstain,
        expected=list(case.expected_sources),
        retrieved=retrieved,
        evidence=list(dict.fromkeys(h.chunk.doc_id for h in retrieval.evidence)),
        top_score=retrieval.top_score,
        first_relevant_rank=rank,
        threshold_decision="supported" if retrieval.supported else "abstain",
    )


@dataclass(frozen=True)
class RetrievalSummary:
    recall_at_k: float  # supported cases with an expected source anywhere in top-k
    evidence_recall: float  # ... and above the threshold, i.e. actually shown to the model
    mrr: float
    threshold_accuracy: float  # all cases: supported-vs-abstain decision from the threshold alone
    false_answers: list[str]  # unsupported cases that cleared the threshold
    false_abstentions: list[str]  # supported cases blocked by the threshold


def summarize_retrieval(rows: list[RetrievalRow]) -> RetrievalSummary:
    supported = [r for r in rows if not r.should_abstain]
    return RetrievalSummary(
        recall_at_k=_mean([r.first_relevant_rank is not None for r in supported]),
        evidence_recall=_mean([any(doc in r.expected for doc in r.evidence) for r in supported]),
        mrr=_mean([1 / r.first_relevant_rank if r.first_relevant_rank else 0.0 for r in supported]),
        threshold_accuracy=_mean([r.threshold_correct for r in rows]),
        false_answers=[r.case_id for r in rows if r.should_abstain and r.threshold_decision == "supported"],
        false_abstentions=[r.case_id for r in rows if not r.should_abstain and r.threshold_decision == "abstain"],
    )


# ------------------------------------------------------------------ answers


def contains_term(text: str, term: str) -> bool:
    """Case-insensitive whole-phrase match, so 'not' does not match 'note'."""
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.IGNORECASE) is not None


def term_coverage(text: str, terms: list[str]) -> float:
    return _mean([contains_term(text, t) for t in terms]) if terms else 1.0


def _sentences(text: str) -> list[str]:
    stripped = re.sub(r"\[[^\]]*\]", " ", text)
    return [s.strip().lower() for s in re.split(r"(?<=[.!?])\s+", stripped) if len(s.strip()) > 3]


def style_checks(text: str) -> dict[str, bool]:
    """Response-style policy as four explicit, checkable rules."""
    words = text.split()
    sentences = _sentences(text)
    first = text.lstrip().lower()
    return {
        # "Start with the direct answer": no filler opener and not a bare citation dump.
        "direct_opening": bool(first) and not first.startswith(FILLER_OPENERS) and not first.startswith("["),
        # "Keep the reply concise".
        "concise": 0 < len(words) <= STYLE_MAX_WORDS,
        # "Cite every policy claim with its source ID".
        "cited": bool(extract_citations(text)),
        # Degenerate loops (repeated sentences or runs of citations) are not specific replies.
        "no_repetition": len(sentences) == len(set(sentences)) and not re.search(r"(\[[^\]]+\]\s*){3,}", text),
    }


@dataclass(frozen=True)
class AnswerRow:
    case_id: str
    system: str
    question: str
    should_abstain: bool
    status: str
    reason: str
    answer: str
    citations: list[str]
    evidence_ids: list[str]
    released: bool  # an answer a customer would actually see
    decision_correct: bool  # released an answer iff the case is supported
    coverage: float  # required-term coverage of the released answer (0 if nothing released)
    raw_coverage: float  # same rubric on the draft, ignoring the citation gate (diagnostic)
    forbidden_hits: list[str]
    cites_expected: bool
    faithful: bool | None  # citation-based faithfulness; None where it does not apply
    style: dict[str, bool]
    style_score: float
    latency_seconds: float


def score_answer(case: EvalCase, result: AnswerResult) -> AnswerRow:
    released = result.status is Status.ANSWERED
    text = result.answer
    forbidden = [t for t in case.forbidden_terms if contains_term(text, t)]
    expected_cited = any(c in case.expected_sources for c in result.citations)

    if result.system == BASE_ONLY:
        faithful = None  # no evidence was shown, so there is nothing to be faithful to
    elif case.should_abstain:
        faithful = not released  # the only faithful reply to an unsupported question is no answer
    elif not text:
        faithful = False  # a supported case blocked before generation produced no grounded reply
    else:
        # Grounded draft: cites only retrieved evidence, cites at least one expected source,
        # and repeats none of the labelled false claims.
        faithful = released and expected_cited and not forbidden

    style = style_checks(text) if text else {}
    if result.status is Status.ABSTAINED and not text:
        style_score = 1.0  # threshold abstentions use the fixed escalation message
    elif case.should_abstain and is_abstention(text):
        style_score = 1.0
    else:
        style_score = _mean(list(style.values())) if style else 0.0

    return AnswerRow(
        case_id=case.id,
        system=result.system,
        question=case.question,
        should_abstain=case.should_abstain,
        status=str(result.status),
        reason=result.reason,
        answer=text,
        citations=result.citations,
        evidence_ids=result.evidence_ids,
        released=released,
        decision_correct=released != case.should_abstain,
        coverage=term_coverage(text, case.required_terms) if released else 0.0,
        raw_coverage=term_coverage(text, case.required_terms) if text else 0.0,
        forbidden_hits=forbidden,
        cites_expected=expected_cited,
        faithful=faithful,
        style=style,
        style_score=style_score,
        latency_seconds=result.latency_seconds,
    )


@dataclass(frozen=True)
class SystemSummary:
    system: str
    coverage: float  # supported cases
    raw_coverage: float  # supported cases, drafts before the citation gate
    faithfulness: float | None  # all cases
    style: float  # all cases
    style_full: float  # supported cases whose released answer passes every style rule
    decision_accuracy: float  # all cases
    answered: int
    abstained: int
    rejected: int
    forbidden_hits: int
    latency_mean: float
    latency_median: float
    latency_max: float


def summarize_system(system: str, rows: list[AnswerRow]) -> SystemSummary:
    supported = [r for r in rows if not r.should_abstain]
    faithful = [r.faithful for r in rows if r.faithful is not None]
    latencies = [r.latency_seconds for r in rows]
    return SystemSummary(
        system=system,
        coverage=_mean([r.coverage for r in supported]),
        raw_coverage=_mean([r.raw_coverage for r in supported]),
        faithfulness=_mean(faithful) if faithful else None,
        style=_mean([r.style_score for r in rows]),
        style_full=_mean([r.released and all(r.style.values()) for r in supported]),
        decision_accuracy=_mean([r.decision_correct for r in rows]),
        answered=sum(r.status == Status.ANSWERED for r in rows),
        abstained=sum(r.status == Status.ABSTAINED for r in rows),
        rejected=sum(r.status == Status.REJECTED for r in rows),
        forbidden_hits=sum(len(r.forbidden_hits) for r in rows),
        latency_mean=statistics.fmean(latencies),
        latency_median=statistics.median(latencies),
        latency_max=max(latencies),
    )


# ---------------------------------------------------------------- benchmark


class BaseOnlySystem:
    """The base model with no retrieval: same prompt, empty evidence, no citation gate."""

    name = BASE_ONLY

    def __init__(self, generate: Callable[[str, str], str]) -> None:
        self.generate = generate

    def answer(self, question: str) -> AnswerResult:
        start = time.perf_counter()
        text = self.generate("(no evidence retrieved)", question).strip()
        elapsed = time.perf_counter() - start
        declined = is_abstention(text)
        return AnswerResult(
            system=self.name,
            question=question,
            status=Status.ABSTAINED if declined else Status.ANSWERED,
            reason="model declined" if declined else "unvalidated: no evidence to check citations against",
            answer=text,
            citations=extract_citations(text),
            evidence_ids=[],
            top_score=float("nan"),
            generation_seconds=elapsed,
        )


@dataclass
class Benchmark:
    retrieval_rows: list[RetrievalRow]
    retrieval: RetrievalSummary
    answers: dict[str, list[AnswerRow]]  # system -> rows in case order
    summaries: dict[str, SystemSummary]
    retrievals: dict[str, RetrievalResult]  # case_id -> shared evidence, for the report

    def to_json(self) -> dict:
        return {
            "retrieval": asdict(self.retrieval),
            "retrieval_rows": [asdict(r) for r in self.retrieval_rows],
            "summaries": {k: asdict(v) for k, v in self.summaries.items()},
            "answers": {k: [asdict(r) for r in v] for k, v in self.answers.items()},
        }


def run_benchmark(
    cases: list[EvalCase],
    retriever: Retriever,
    systems: list[AnswerPipeline],
    base_only: BaseOnlySystem | None = None,
    log: Callable[[str], None] = lambda _: None,
) -> Benchmark:
    """Retrieve once per case, give that evidence to every RAG system, score everything."""
    retrieval_rows: list[RetrievalRow] = []
    retrievals: dict[str, RetrievalResult] = {}
    names = ([base_only.name] if base_only else []) + [s.name for s in systems]
    answers: dict[str, list[AnswerRow]] = {n: [] for n in names}

    for i, case in enumerate(cases, start=1):
        retrieval, results = compare(case.question, retriever, systems)
        retrievals[case.id] = retrieval
        retrieval_rows.append(retrieval_row(case, retrieval))
        if base_only:
            results = [base_only.answer(case.question), *results]
        for result in results:
            answers[result.system].append(score_answer(case, result))
        log(f"[{i}/{len(cases)}] {case.id}: " + ", ".join(f"{r.system}={r.status}" for r in results))

    return Benchmark(
        retrieval_rows=retrieval_rows,
        retrieval=summarize_retrieval(retrieval_rows),
        answers=answers,
        summaries={n: summarize_system(n, rows) for n, rows in answers.items()},
        retrievals=retrievals,
    )


def _mean(values: list[float] | list[bool]) -> float:
    return sum(values) / len(values) if values else 0.0
