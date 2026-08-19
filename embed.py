"""
embed.py — Local Batch Embedding → ChromaDB
=============================================
Embeds all leaf nodes (256-token chunks) using the local sentence-transformers
model (all-MiniLM-L6-v2) and stores them in a local ChromaDB vector store.

Key design decisions:
  - Uses sentence-transformers (runs 100% locally on CPU, no API limits)
  - ChromaDB uses cosine similarity (best for semantic search)
  - Upsert (not insert) so re-runs are safe — already embedded chunks
    are skipped.

Output:
  ./chroma_db/   — persistent ChromaDB collection "mpmc_rag"
                   (used by query.py with AutoMergingRetriever)

Usage:
    python embed.py
    python embed.py --check    # verify collection after embedding
"""

import json
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
CHUNKS_PATH     = Path("chunks.json")
CHROMA_DIR      = Path("chroma_db")
COLLECTION_NAME = "mpmc_rag"
EMBED_MODEL     = "all-MiniLM-L6-v2"
BATCH_SIZE      = 256    # Local batch size (higher is faster for CPU)

# ── Setup ─────────────────────────────────────────────────────────────────────
from sentence_transformers import SentenceTransformer
import chromadb

# Load model locally
print(f"\n📥  Loading local model: {EMBED_MODEL} (offline — using cache)...")
model = SentenceTransformer(EMBED_MODEL, local_files_only=True)

client_chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection    = client_chroma.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_already_embedded_ids():
    """Return set of node_ids already in ChromaDB (for safe resume)."""
    try:
        result = collection.get(include=[])
        return set(result["ids"])
    except Exception:
        return set()


# ── Main embedding loop ────────────────────────────────────────────────────────

def run_embedding(chunks):
    already_done = get_already_embedded_ids()
    pending      = [c for c in chunks if c["node_id"] not in already_done]

    if not pending:
        print("  ✅  All chunks already embedded — nothing to do.")
        print(f"      Collection has {collection.count()} vectors.\n")
        return

    if already_done:
        print(f"  ♻️   Resuming: {len(already_done)} already embedded, "
              f"{len(pending)} remaining.\n")
    else:
        print(f"  📡  Embedding {len(pending)} leaf chunks locally in batches of {BATCH_SIZE}...\n")

    total_batches = (len(pending) + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_num, i in enumerate(range(0, len(pending), BATCH_SIZE), start=1):
        batch   = pending[i: i + BATCH_SIZE]
        texts   = [c["text"]    for c in batch]
        ids     = [c["node_id"] for c in batch]
        metas   = [{
            "chunk_id":    c["chunk_id"],
            "parent_id":   c["parent_id"] or "",
            "source_pdf":  c["source_pdf"],
            "parser_type": c["parser_type"],
            "header":      c["header"],
            "char_count":  c["char_count"],
        } for c in batch]

        print(f"  Batch {batch_num:>3}/{total_batches}  "
              f"[chunks {i+1}–{min(i+BATCH_SIZE, len(pending))} of {len(pending)}]  "
              f"→ embedding locally...", end="", flush=True)

        embeddings = model.encode(texts, convert_to_numpy=True).tolist()

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metas,
        )

        print(f"  ✅  stored {len(batch)} vectors")

    print(f"\n  🎉  Embedding complete!")
    print(f"      Total vectors in collection : {collection.count():,}")


# ── Verification ──────────────────────────────────────────────────────────────

def run_check():
    """Quick sanity check: run a test query and print the top result."""
    print("\n  🔍  Running sanity check query: '8051 timer modes'")
    test_query   = "Explain the 8051 timer modes"
    q_embedding  = model.encode([test_query]).tolist()[0]

    results = collection.query(
        query_embeddings=[q_embedding],
        n_results=3,
        include=["documents", "metadatas", "distances"],
    )

    print(f"\n  Top 3 results:")
    print(f"  {'─'*58}")
    for rank, (doc, meta, dist) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ), start=1):
        print(f"  #{rank}  score={1-dist:.4f}  "
              f"[{meta['source_pdf']} | {meta['parser_type']}]")
        print(f"       {doc[:120].replace(chr(10),' ')}...")
        print()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="Run a test query after embedding to verify results")
    args = ap.parse_args()

    print(f"\n🚀  Local Embedding Pipeline")
    print(f"    Model      : {EMBED_MODEL} (sentence-transformers)")
    print(f"    Store      : {CHROMA_DIR}/  (collection: {COLLECTION_NAME})")
    print(f"    Batch size : {BATCH_SIZE}\n")

    if not CHUNKS_PATH.exists():
        print(f"❌  {CHUNKS_PATH} not found. Run chunk.py first."); return

    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    print(f"  📦  Loaded {len(chunks)} leaf chunks from {CHUNKS_PATH}")

    run_embedding(chunks)

    print(f"\n  💾  ChromaDB persisted to ./{CHROMA_DIR}/")

    if args.check:
        run_check()

    print(f"\n  🚀  Next step: run query.py to ask questions!\n")


if __name__ == "__main__":
    main()
