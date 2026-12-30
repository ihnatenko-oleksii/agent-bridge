from pathlib import Path

from agentbridge.rag.ingest import chunk_text, ingest_documents
from agentbridge.rag.retriever import retrieve_relevant_chunks


def test_chunk_text_splits_long_documents_with_overlap():
    text = "\n\n".join(f"Paragraph {i}: " + ("word " * 40) for i in range(6))
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    assert len(chunks) >= 3
    assert all(len(c) <= 300 for c in chunks)


def test_ingest_documents_and_bm25_retrieval(tmp_path: Path):
    doc = tmp_path / "client_rfp.md"
    doc.write_text(
        "# Platform\n\nUses Python, PostgreSQL, and AWS EKS.\n\n"
        "# Compliance\n\nRequires HIPAA BAA and zero external SaaS telemetry.\n\n"
        "# Approval\n\nRefunds above $500 must pause for compliance officer approval.",
        encoding="utf-8",
    )

    chunks = ingest_documents([doc, tmp_path / "missing.md"], chunk_size=120, overlap=20)
    assert len(chunks) >= 2
    assert all(c.citation.startswith("doc://client_rfp.md#chunk-") for c in chunks)

    hits = retrieve_relevant_chunks("HIPAA telemetry compliance", chunks, top_k=2)
    assert len(hits) == 2
    assert "HIPAA" in hits[0]["text"]


def test_hybrid_rrf_retrieval_with_custom_embedder(tmp_path: Path):
    doc = tmp_path / "arch.md"
    doc.write_text(
        "Section A: TypeScript Next.js storefront on Vercel.\n\nSection B: Kafka event bus with PCI-DSS compliance.",
        encoding="utf-8",
    )
    chunks = ingest_documents([doc], chunk_size=80, overlap=0)

    def fake_embed(texts: list[str]) -> list[list[float]]:
        # Query vector aligns with chunk containing PCI-DSS
        return [[1.0, 0.0] if ("PCI" in t or "compliance" in t) else [0.0, 1.0] for t in texts]

    hits = retrieve_relevant_chunks("compliance", chunks, top_k=1, embed_fn=fake_embed)
    assert len(hits) == 1
    assert "PCI-DSS" in hits[0]["text"]
