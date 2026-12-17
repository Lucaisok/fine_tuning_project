"""Environment-backed settings shared by every stage of the project."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Pinned revisions keep embeddings and generations reproducible.
DEFAULT_BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_BASE_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


@dataclass(frozen=True)
class Settings:
    knowledge_base_dir: Path
    training_file: Path
    evaluation_file: Path
    adapter_path: Path
    base_model: str
    base_model_revision: str | None
    embedding_model: str
    embedding_revision: str | None
    top_k: int
    min_score: float
    max_sequence_length: int
    max_new_tokens: int
    train_epochs: int
    learning_rate: float
    random_seed: int

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError("TOP_K must be positive")
        if not -1.0 <= self.min_score <= 1.0:
            raise ValueError("MIN_SCORE must be a cosine score in [-1, 1]")

    @classmethod
    def from_env(cls, root: Path = PROJECT_ROOT) -> "Settings":
        load_dotenv(root / ".env")

        def env(name: str, default: str) -> str:
            value = os.getenv(name, "").strip()
            return value or default

        def revision(model_var: str, rev_var: str, model_default: str, rev_default: str) -> str | None:
            # Only fall back to the pinned revision when the default model is used.
            explicit = os.getenv(rev_var, "").strip()
            if explicit:
                return explicit
            return rev_default if env(model_var, model_default) == model_default else None

        return cls(
            knowledge_base_dir=root / "data" / "knowledge_base",
            training_file=root / "data" / "training" / "instruction_examples.jsonl",
            evaluation_file=root / "data" / "evaluation" / "cases.json",
            adapter_path=root / env("ADAPTER_PATH", "artifacts/support-lora-adapter"),
            base_model=env("BASE_MODEL", DEFAULT_BASE_MODEL),
            base_model_revision=revision(
                "BASE_MODEL", "BASE_MODEL_REVISION", DEFAULT_BASE_MODEL, DEFAULT_BASE_REVISION
            ),
            embedding_model=env("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            embedding_revision=revision(
                "EMBEDDING_MODEL", "EMBEDDING_REVISION", DEFAULT_EMBEDDING_MODEL, DEFAULT_EMBEDDING_REVISION
            ),
            top_k=int(env("TOP_K", "3")),
            min_score=float(env("MIN_SCORE", "0.40")),
            max_sequence_length=int(env("MAX_SEQUENCE_LENGTH", "256")),
            max_new_tokens=int(env("MAX_NEW_TOKENS", "80")),
            train_epochs=int(env("TRAIN_EPOCHS", "8")),
            learning_rate=float(env("LEARNING_RATE", "0.0002")),
            random_seed=int(env("RANDOM_SEED", "42")),
        )
