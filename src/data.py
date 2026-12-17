"""Load and validate the three data layers: policies, training examples, eval cases."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError


class TrainingExample(BaseModel):
    id: str = Field(min_length=1)
    reference_ids: list[str] = Field(min_length=1)
    context: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class EvalCase(BaseModel):
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_sources: list[str]
    required_terms: list[str]
    forbidden_terms: list[str]
    should_abstain: bool


class DataValidationError(ValueError):
    """Raised when the supplied data violates a project contract."""


@dataclass
class DataReport:
    source_ids: list[str]
    training: list[TrainingExample]
    evaluation: list[EvalCase]
    warnings: list[str] = field(default_factory=list)


CITATION = re.compile(r"\[([a-z0-9-]+)\]")
_TOKEN = re.compile(r"[a-z0-9]+")


def knowledge_base_ids(kb_dir: Path) -> list[str]:
    """Source IDs are the Markdown filenames without extension."""
    return sorted(path.stem for path in kb_dir.glob("*.md"))


def load_training(path: Path) -> list[TrainingExample]:
    examples = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            examples.append(TrainingExample.model_validate_json(line))
        except ValidationError as exc:
            raise DataValidationError(f"{path.name}:{line_no}: {exc}") from exc
    return examples


def load_evaluation(path: Path) -> list[EvalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    try:
        return [EvalCase.model_validate(item) for item in raw]
    except ValidationError as exc:
        raise DataValidationError(f"{path.name}: {exc}") from exc


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


def jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    return len(ta & tb) / len(ta | tb) if ta | tb else 0.0


def validate(
    kb_dir: Path,
    training_file: Path,
    evaluation_file: Path,
    overlap_warning: float = 0.5,
) -> DataReport:
    """Run every contract check; raise on hard errors, collect soft warnings."""
    source_ids = knowledge_base_ids(kb_dir)
    known = set(source_ids)
    training = load_training(training_file)
    evaluation = load_evaluation(evaluation_file)
    errors: list[str] = []
    warnings: list[str] = []

    # Training: unique IDs, known sources, answer citations covered by reference_ids.
    train_ids = [ex.id for ex in training]
    for dup in sorted({i for i in train_ids if train_ids.count(i) > 1}):
        errors.append(f"duplicate training id: {dup}")
    for ex in training:
        for sid in ex.reference_ids:
            if sid not in known:
                errors.append(f"{ex.id}: unknown source id '{sid}'")
        for cited in CITATION.findall(ex.answer):
            if cited not in ex.reference_ids:
                errors.append(f"{ex.id}: answer cites '{cited}' not listed in reference_ids")

    # Evaluation: unique IDs, known sources, abstention labels consistent.
    eval_ids = [case.id for case in evaluation]
    for dup in sorted({i for i in eval_ids if eval_ids.count(i) > 1}):
        errors.append(f"duplicate evaluation id: {dup}")
    for case in evaluation:
        for sid in case.expected_sources:
            if sid not in known:
                errors.append(f"{case.id}: unknown expected source '{sid}'")
        if case.should_abstain and case.expected_sources:
            errors.append(f"{case.id}: abstention case must not list expected sources")
        if not case.should_abstain and not case.expected_sources:
            errors.append(f"{case.id}: supported case needs at least one expected source")

    # Separation: no shared IDs, no identical questions; flag near-duplicates.
    for shared in sorted(set(train_ids) & set(eval_ids)):
        errors.append(f"id used in both training and evaluation: {shared}")
    for case in evaluation:
        for ex in training:
            if case.question.strip().lower() == ex.question.strip().lower():
                errors.append(f"{case.id} duplicates training question {ex.id}")
            elif (score := jaccard(case.question, ex.question)) >= overlap_warning:
                warnings.append(
                    f"{case.id} overlaps {ex.id} (token Jaccard {score:.2f}): same scenario, "
                    "treat as in-domain check"
                )

    if errors:
        raise DataValidationError("\n".join(errors))
    return DataReport(source_ids, training, evaluation, warnings)
