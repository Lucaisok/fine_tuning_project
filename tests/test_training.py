"""Training tests run on a tiny random Llama and a character tokenizer: no downloads."""

import json
from dataclasses import replace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from src import training
from src.config import Settings
from src.data import TrainingExample
from src.prompts import SYSTEM_PROMPT, format_evidence, render_prompt
from src.training import IGNORE_INDEX, LoraSettings, collate, encode_example


class CharTokenizer:
    """Minimal stand-in exposing the tokenizer surface training.py uses."""

    eos_token = "\x03"
    pad_token = "\x03"
    eos_token_id = 3
    pad_token_id = 3

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        ids = [min(ord(c), 255) for c in text]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(int(i)) for i in ids if not (skip_special_tokens and int(i) == self.eos_token_id))

    def save_pretrained(self, path):
        pass


EXAMPLE = TrainingExample(
    id="t1", reference_ids=["refunds"], context="[refunds] 30 days.", question="Refund?", answer="Yes. [refunds]"
)


def test_prompt_tokens_are_masked_and_answer_is_supervised() -> None:
    tok = CharTokenizer()
    enc = encode_example(tok, EXAMPLE, max_length=10_000)
    prompt_len = len(render_prompt(tok, EXAMPLE.context, EXAMPLE.question))
    assert enc.labels[:prompt_len] == [IGNORE_INDEX] * prompt_len
    assert enc.labels[prompt_len:] == enc.input_ids[prompt_len:]
    assert tok.decode(enc.labels[prompt_len:]) == EXAMPLE.answer
    assert enc.labels[-1] == tok.eos_token_id  # the model learns to stop
    assert not enc.truncated


def test_truncation_keeps_the_whole_answer() -> None:
    tok = CharTokenizer()
    enc = encode_example(tok, EXAMPLE, max_length=40)
    assert enc.truncated
    assert len(enc.input_ids) == 40
    assert enc.answer_tokens == len(EXAMPLE.answer) + 1
    assert tok.decode([t for t in enc.labels if t != IGNORE_INDEX]) == EXAMPLE.answer


def test_collate_pads_without_supervising_padding() -> None:
    tok = CharTokenizer()
    short = encode_example(tok, EXAMPLE, 10_000)
    long = encode_example(tok, EXAMPLE.model_copy(update={"answer": EXAMPLE.answer * 3}), 10_000)
    batch = collate([short, long], tok.pad_token_id)
    pad = len(long.input_ids) - len(short.input_ids)
    assert batch["input_ids"].shape == batch["labels"].shape == (2, len(long.input_ids))
    assert batch["attention_mask"][0, -pad:].sum() == 0
    assert (batch["labels"][0, -pad:] == IGNORE_INDEX).all()


def test_prompt_uses_shared_system_prompt_and_evidence_format() -> None:
    context = format_evidence([("refunds", "30 days."), ("shipping", "5 days.")])
    assert context == "[refunds] 30 days.\n[shipping] 5 days."
    prompt = render_prompt(CharTokenizer(), context, "Q?")
    assert SYSTEM_PROMPT in prompt and "Evidence:\n[refunds]" in prompt and prompt.endswith("<assistant>")


@pytest.fixture
def tiny_model(monkeypatch):
    def build(_settings):
        torch.manual_seed(0)
        config = LlamaConfig(
            vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=2048,
            pad_token_id=3, eos_token_id=3, bos_token_id=1,
        )  # fmt: skip
        return LlamaForCausalLM(config)

    monkeypatch.setattr(training, "load_tokenizer", lambda _s: CharTokenizer())
    monkeypatch.setattr(training, "load_base_model", build)


def test_training_loop_learns_saves_adapter_only_and_reloads(tiny_model, tmp_path) -> None:
    settings = replace(
        Settings.from_env(), adapter_path=tmp_path / "adapter", train_epochs=15, learning_rate=0.01,
        max_sequence_length=512,
    )  # fmt: skip
    examples = [EXAMPLE, EXAMPLE.model_copy(update={"id": "t2", "answer": "No. [refunds]"})]
    result = training.train_adapter(settings, examples, LoraSettings(batch_size=2), log=lambda _m: None)

    assert 0 < result.trainable_parameters < result.total_parameters
    assert len(result.epoch_losses) == 15
    assert result.epoch_losses[-1] < result.epoch_losses[0]  # a real optimization loop ran

    saved = {p.name for p in settings.adapter_path.iterdir()}
    assert {"adapter_config.json", "adapter_model.safetensors", training.METADATA_FILE} <= saved
    assert not saved & {"model.safetensors", "pytorch_model.bin"}  # base weights not copied
    meta = json.loads((settings.adapter_path / training.METADATA_FILE).read_text())
    assert meta["lora"]["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert meta["random_seed"] == settings.random_seed

    tok, model = training.load_generator(settings, use_adapter=True)
    assert any("lora_" in name for name, _ in model.named_parameters())
    assert isinstance(training.generate(tok, model, EXAMPLE.context, EXAMPLE.question, 5), str)


def test_missing_adapter_is_reported(tiny_model, tmp_path) -> None:
    settings = replace(Settings.from_env(), adapter_path=tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="python -m src train"):
        training.load_generator(settings)
