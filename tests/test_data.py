import json
import shutil
from pathlib import Path

import pytest

from src.config import Settings
from src.data import DataValidationError, validate

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def data_copy(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A writable copy of the real data so tests can corrupt it."""
    shutil.copytree(ROOT / "data", tmp_path / "data")
    d = tmp_path / "data"
    return d / "knowledge_base", d / "training" / "instruction_examples.jsonl", d / "evaluation" / "cases.json"


def test_supplied_data_is_valid() -> None:
    s = Settings.from_env()
    report = validate(s.knowledge_base_dir, s.training_file, s.evaluation_file)
    assert len(report.training) == 16
    assert len(report.evaluation) == 14
    assert "refunds" in report.source_ids


def test_unknown_training_source_is_rejected(data_copy) -> None:
    kb, train, evals = data_copy
    lines = train.read_text().splitlines()
    record = json.loads(lines[0])
    record["reference_ids"] = ["no-such-policy"]
    lines[0] = json.dumps(record)
    train.write_text("\n".join(lines))
    with pytest.raises(DataValidationError, match="unknown source id 'no-such-policy'"):
        validate(kb, train, evals)


def test_missing_training_field_is_rejected(data_copy) -> None:
    kb, train, evals = data_copy
    record = json.loads(train.read_text().splitlines()[0])
    del record["answer"]
    train.write_text(json.dumps(record))
    with pytest.raises(DataValidationError, match="answer"):
        validate(kb, train, evals)


def test_duplicate_eval_ids_are_rejected(data_copy) -> None:
    kb, train, evals = data_copy
    cases = json.loads(evals.read_text())
    cases.append(cases[0])
    evals.write_text(json.dumps(cases))
    with pytest.raises(DataValidationError, match="duplicate evaluation id"):
        validate(kb, train, evals)


def test_eval_question_copied_into_training_is_rejected(data_copy) -> None:
    kb, train, evals = data_copy
    case = json.loads(evals.read_text())[0]
    record = json.loads(train.read_text().splitlines()[0])
    record["id"], record["question"] = "leak", case["question"]
    train.write_text(train.read_text() + "\n" + json.dumps(record))
    with pytest.raises(DataValidationError, match="duplicates training question leak"):
        validate(kb, train, evals)
