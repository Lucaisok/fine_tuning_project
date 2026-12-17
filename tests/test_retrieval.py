"""Retrieval contract tests. HashEmbedder is a lexical stand-in, so these check
plumbing (metadata, ordering, threshold logic), not semantic quality."""

from src.config import Settings
from src.retrieval import HashEmbedder, build_retriever, chunk_markdown, load_chunks

MD = """# Shipping Policy

Standard shipping usually takes three to five business days.

A delivery address can be changed only before
the warehouse packs the order.
"""


def test_chunking_keeps_metadata_and_joins_wrapped_lines() -> None:
    chunks = chunk_markdown("shipping", MD)
    assert [c.position for c in chunks] == [0, 1]
    assert all(c.doc_id == "shipping" and c.title == "Shipping Policy" for c in chunks)
    assert chunks[1].text == "A delivery address can be changed only before the warehouse packs the order."


def test_every_knowledge_base_file_is_chunked() -> None:
    s = Settings.from_env()
    ids = {c.doc_id for c in load_chunks(s.knowledge_base_dir)}
    assert ids == {p.stem for p in s.knowledge_base_dir.glob("*.md")}


def test_metadata_survives_vector_storage() -> None:
    s = Settings.from_env()
    retriever = build_retriever(s.knowledge_base_dir, HashEmbedder(), top_k=3, min_score=0.1)
    result = retriever.retrieve("How long does standard shipping take?")
    top = result.hits[0].chunk
    assert top.doc_id == "shipping"
    assert top.title == "Shipping Policy"
    assert top.position == 0
    assert "three to five business days" in top.text
    assert [h.score for h in result.hits] == sorted((h.score for h in result.hits), reverse=True)


def test_low_scoring_question_abstains_and_exposes_no_evidence() -> None:
    s = Settings.from_env()
    retriever = build_retriever(s.knowledge_base_dir, HashEmbedder(), top_k=3, min_score=0.3)
    result = retriever.retrieve("zebra quantum lasagna")
    assert not result.supported
    assert result.evidence == []
    assert result.evidence_ids == set()
