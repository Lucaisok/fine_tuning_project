"""Real local LoRA fine-tuning with PEFT: an explicit PyTorch optimization loop.

The loss is computed on answer tokens only (prompt tokens are masked with -100), so
the adapter learns how to *reply given evidence*, not how to reproduce the evidence.
Adapter weights are saved on their own; the base model is never written to disk.
"""

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import Settings
from src.data import TrainingExample
from src.prompts import SYSTEM_PROMPT, render_prompt

IGNORE_INDEX = -100
METADATA_FILE = "training_metadata.json"


@dataclass(frozen=True)
class LoraSettings:
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    # All attention projections of the Llama-style blocks in SmolLM2.
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    batch_size: int = 4  # effective batch: micro_batch_size x gradient accumulation
    micro_batch_size: int = 1  # keeps peak memory inside a 4 GB Docker VM (49k-vocab logits are large)
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0


@dataclass
class Encoded:
    example_id: str
    input_ids: list[int]
    labels: list[int]
    answer_tokens: int
    truncated: bool


@dataclass
class TrainingResult:
    adapter_path: str
    base_model: str
    base_model_revision: str | None
    prompt_format: str
    system_prompt: str
    lora: dict
    max_sequence_length: int
    epochs: int
    learning_rate: float
    random_seed: int
    device: str
    examples: int
    truncated_examples: list[str]
    trainable_parameters: int
    total_parameters: int
    trainable_percent: float
    step_losses: list[float] = field(default_factory=list)
    epoch_losses: list[float] = field(default_factory=list)
    train_seconds: float = 0.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode_example(tokenizer, example: TrainingExample, max_length: int) -> Encoded:
    """Tokenize prompt + answer + EOS and mask the prompt out of the labels.

    If the pair exceeds `max_length`, the prompt is trimmed from the left so the
    answer (the supervised part) is kept whole; an answer that alone exceeds the
    limit is cut at the end.
    """
    prompt_ids = tokenizer(render_prompt(tokenizer, example.context, example.question), add_special_tokens=False)[
        "input_ids"
    ]
    answer_ids = tokenizer(example.answer + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    truncated = len(prompt_ids) + len(answer_ids) > max_length
    if truncated:
        answer_ids = answer_ids[:max_length]
        keep = max_length - len(answer_ids)
        prompt_ids = prompt_ids[len(prompt_ids) - keep :] if keep else []
    return Encoded(
        example_id=example.id,
        input_ids=prompt_ids + answer_ids,
        labels=[IGNORE_INDEX] * len(prompt_ids) + answer_ids,
        answer_tokens=len(answer_ids),
        truncated=truncated,
    )


def collate(batch: list[Encoded], pad_id: int) -> dict[str, torch.Tensor]:
    """Right-pad a batch; padding is excluded from attention and loss."""
    width = max(len(e.input_ids) for e in batch)
    ids, labels, mask = [], [], []
    for e in batch:
        pad = width - len(e.input_ids)
        ids.append(e.input_ids + [pad_id] * pad)
        labels.append(e.labels + [IGNORE_INDEX] * pad)
        mask.append([1] * len(e.input_ids) + [0] * pad)
    return {
        "input_ids": torch.tensor(ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(mask),
    }


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def load_tokenizer(settings: Settings):
    tokenizer = AutoTokenizer.from_pretrained(settings.base_model, revision=settings.base_model_revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(settings: Settings):
    return AutoModelForCausalLM.from_pretrained(
        settings.base_model, revision=settings.base_model_revision, dtype=torch.float32
    )


def train_adapter(
    settings: Settings,
    examples: list[TrainingExample],
    lora: LoraSettings = LoraSettings(),
    log=print,
) -> TrainingResult:
    set_seed(settings.random_seed)
    device = "cpu"  # deterministic and available everywhere, including the Docker image
    tokenizer = load_tokenizer(settings)
    model = load_base_model(settings)
    model = get_peft_model(
        model,
        LoraConfig(
            r=lora.rank,
            lora_alpha=lora.alpha,
            lora_dropout=lora.dropout,
            target_modules=list(lora.target_modules),
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.to(device)
    trainable, total = count_parameters(model)
    log(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.3f}%)")

    encoded = [encode_example(tokenizer, ex, settings.max_sequence_length) for ex in examples]
    truncated = [e.example_id for e in encoded if e.truncated]
    if truncated:
        log(f"WARNING: {len(truncated)} examples truncated to {settings.max_sequence_length} tokens: {truncated}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=settings.learning_rate, weight_decay=lora.weight_decay
    )
    rng = random.Random(settings.random_seed)
    step_losses: list[float] = []
    epoch_losses: list[float] = []
    model.train()
    start = time.perf_counter()
    for epoch in range(1, settings.train_epochs + 1):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        batch_losses = []
        for i in range(0, len(order), lora.batch_size):
            group = [encoded[j] for j in order[i : i + lora.batch_size]]
            micro = [group[k : k + lora.micro_batch_size] for k in range(0, len(group), lora.micro_batch_size)]
            # Weight each micro-batch by its supervised tokens so the step equals one full-batch loss.
            total_tokens = sum(e.answer_tokens for e in group)
            step_loss = 0.0
            for mb in micro:
                batch = {k: v.to(device) for k, v in collate(mb, tokenizer.pad_token_id).items()}
                weight = sum(e.answer_tokens for e in mb) / total_tokens
                loss = model(**batch).loss * weight
                loss.backward()
                step_loss += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), lora.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
            step_losses.append(step_loss)
            batch_losses.append(step_loss)
            log(f"  step {len(step_losses)}  loss {step_loss:.4f}")
        epoch_losses.append(float(np.mean(batch_losses)))
        log(f"epoch {epoch}/{settings.train_epochs}  loss {epoch_losses[-1]:.4f}")
    elapsed = time.perf_counter() - start

    out = settings.adapter_path
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)  # adapter_config.json + adapter_model.safetensors only
    tokenizer.save_pretrained(out)
    result = TrainingResult(
        adapter_path=str(out),
        base_model=settings.base_model,
        base_model_revision=settings.base_model_revision,
        prompt_format="tokenizer chat template (ChatML): system=SYSTEM_PROMPT, "
        "user='Evidence:\\n[source_id] text...\\n\\nQuestion: ...', assistant=answer + eos; "
        "loss on assistant tokens only",
        system_prompt=SYSTEM_PROMPT,
        lora={**asdict(lora), "target_modules": list(lora.target_modules)},
        max_sequence_length=settings.max_sequence_length,
        epochs=settings.train_epochs,
        learning_rate=settings.learning_rate,
        random_seed=settings.random_seed,
        device=device,
        examples=len(examples),
        truncated_examples=truncated,
        trainable_parameters=trainable,
        total_parameters=total,
        trainable_percent=round(100 * trainable / total, 4),
        step_losses=[round(x, 5) for x in step_losses],
        epoch_losses=[round(x, 5) for x in epoch_losses],
        train_seconds=round(elapsed, 1),
    )
    (out / METADATA_FILE).write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    log(f"adapter saved to {out} ({elapsed:.0f}s)")
    return result


def load_generator(settings: Settings, use_adapter: bool = True):
    """Return (tokenizer, model): the base model, optionally with the saved adapter attached."""
    tokenizer = load_tokenizer(settings)
    model = load_base_model(settings)
    if use_adapter:
        if not (settings.adapter_path / "adapter_config.json").exists():
            raise FileNotFoundError(f"no adapter at {settings.adapter_path}; run `python -m src train` first")
        model = PeftModel.from_pretrained(model, settings.adapter_path)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def generate(tokenizer, model, context: str, question: str, max_new_tokens: int) -> str:
    """Greedy decoding so baseline and hybrid outputs are reproducible."""
    prompt = render_prompt(tokenizer, context, question)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def write_training_report(result: TrainingResult, path: Path) -> str:
    lines = [
        "# LoRA Training Run",
        "",
        "## Configuration",
        "",
        "| setting | value |",
        "|---|---|",
        f"| base model | `{result.base_model}` |",
        f"| base revision | `{result.base_model_revision}` |",
        f"| prompt format | {result.prompt_format} |",
        f"| target modules | {', '.join(result.lora['target_modules'])} |",
        f"| rank / alpha / dropout | {result.lora['rank']} / {result.lora['alpha']} / {result.lora['dropout']} |",
        f"| batch size | {result.lora['batch_size']} (micro-batch {result.lora['micro_batch_size']}, "
        "gradient accumulation) |",
        f"| max sequence length | {result.max_sequence_length} |",
        f"| epochs | {result.epochs} |",
        f"| learning rate | {result.learning_rate} (AdamW, no schedule, grad clip {result.lora['max_grad_norm']}) |",
        f"| random seed | {result.random_seed} |",
        f"| device | {result.device} |",
        f"| training examples | {result.examples} (truncated: {len(result.truncated_examples)}) |",
        f"| trainable / total params | {result.trainable_parameters:,} / {result.total_parameters:,} "
        f"({result.trainable_percent}%) |",
        f"| adapter output | `{Path(result.adapter_path).name}` under `ADAPTER_PATH` (git-ignored) |",
        f"| wall time | {result.train_seconds}s |",
        "",
        "## Loss history (mean per epoch)",
        "",
        "| epoch | loss |",
        "|---|---|",
        *(f"| {i} | {loss:.4f} |" for i, loss in enumerate(result.epoch_losses, start=1)),
        "",
        f"Per-step losses ({len(result.step_losses)} steps) are in `{METADATA_FILE}` next to the adapter.",
        "",
        "A falling training loss only shows the optimizer fitted 16 examples; whether the adapter",
        "helps is decided on the held-out benchmark (Milestone 4).",
        "",
    ]
    text = "\n".join(lines)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text
