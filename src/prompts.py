"""One prompt serialization shared by training, baseline RAG, and the hybrid path.

Keeping this in a single module guarantees that the adapter is trained on exactly
the format it later sees at inference, and that baseline and hybrid differ only
in the loaded weights.
"""

from collections.abc import Iterable

SYSTEM_PROMPT = (
    "You are a Northstar customer-support assistant. Answer only from the evidence. "
    "Start with the direct answer, then give the next action. Cite every policy claim "
    "with its source ID in square brackets, e.g. [refunds]. If the evidence does not "
    "answer the question, say you cannot confirm it from current policy."
)


def format_evidence(passages: Iterable[tuple[str, str]]) -> str:
    """Render (source_id, text) pairs as `[source_id] text` lines, the training-data format."""
    return "\n".join(f"[{source_id}] {text}" for source_id, text in passages)


def user_message(context: str, question: str) -> str:
    return f"Evidence:\n{context}\n\nQuestion: {question}"


def chat_messages(context: str, question: str, answer: str | None = None) -> list[dict[str, str]]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message(context, question)},
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages


def render_prompt(tokenizer, context: str, question: str) -> str:
    """The text the model sees before it starts answering (ends with the assistant header)."""
    return tokenizer.apply_chat_template(
        chat_messages(context, question), tokenize=False, add_generation_prompt=True
    )
