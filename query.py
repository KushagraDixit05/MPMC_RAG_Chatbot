"""
query.py — RAG Query Engine with AutoMerging Retrieval
=======================================================
Wires together:
  - ChromaDB          → vector search on leaf nodes (256-tok)
  - ./storage/        → docstore with parent nodes (512/1024-tok)
  - AutoMergingRetriever → merges leaf hits into parent context
  - Gemini Flash      → generates the final answer

How AutoMerging works:
  1. Your question is embedded with task_type=RETRIEVAL_QUERY
  2. ChromaDB finds the top-K most similar leaf chunks
  3. AutoMergingRetriever checks: if >50% of any parent's children
     are in the top-K → replace those children with the parent node
  4. The merged context (larger, more coherent) is sent to the LLM
  5. Gemini Flash generates a grounded answer with source citations

Usage:
    python query.py                          # interactive chat mode
    python query.py --query "8051 timers"    # single one-shot query
    python query.py --top-k 6               # retrieve more chunks
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from rag_logger import RAGLogger

load_dotenv()

GEMINI_API_KEY  = os.getenv("GEMINI_API_KEY")
CHROMA_DIR      = Path("chroma_db")
STORAGE_DIR     = Path("storage")
COLLECTION_NAME = "mpmc_rag"
EMBED_MODEL     = "all-MiniLM-L6-v2"
LLM_MODEL       = "" \
""
DEFAULT_TOP_K   = 5
MERGE_THRESHOLD = 0.5   # fraction of children needed to trigger merge

if not GEMINI_API_KEY:
    raise ValueError("❌  GEMINI_API_KEY not set in .env")

# ── Setup clients ─────────────────────────────────────────────────────────────
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer
import chromadb

client_gemini = genai.Client(api_key=GEMINI_API_KEY)
client_chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection    = client_chroma.get_collection(COLLECTION_NAME)

# Load local embedding model (no network calls)
model = SentenceTransformer(EMBED_MODEL, local_files_only=True)

# Initialise logger (shared across all queries in this session)
logger = RAGLogger()


# ── Load parent node docstore ─────────────────────────────────────────────────

def load_docstore():
    """Load the full node tree (all levels) from ./storage/."""
    docstore_path = STORAGE_DIR / "docstore.json"
    if not docstore_path.exists():
        return {}
    raw = json.loads(docstore_path.read_text(encoding="utf-8"))
    # LlamaIndex docstore format: {"docstore/data": {"<id>": {"__data__": {...}}}}
    data = raw.get("docstore/data", {})
    nodes = {}
    for node_id, node_obj in data.items():
        node_data = node_obj.get("__data__", {})
        nodes[node_id] = {
            "text":      node_data.get("text", ""),
            "metadata":  node_data.get("metadata", {}),
            "parent_id": (node_data.get("relationships", {})
                          .get("1", {})   # "1" = PARENT relationship type
                          .get("node_id")),
        }
    return nodes


# ── Embed a query ─────────────────────────────────────────────────────────────

def embed_query(text):
    return model.encode([text]).tolist()[0]


# ── Vector search ─────────────────────────────────────────────────────────────

def vector_search(query_embedding, top_k):
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({
            "text":        doc,
            "source_pdf":  meta.get("source_pdf", ""),
            "parser_type": meta.get("parser_type", ""),
            "parent_id":   meta.get("parent_id", ""),
            "node_id":     meta.get("node_id", ""),
            "score":       round(1 - dist, 4),
        })
    return hits


# ── AutoMerging logic ─────────────────────────────────────────────────────────

def auto_merge(hits, docstore, threshold=MERGE_THRESHOLD):
    """
    If >threshold of a parent's children are in hits, replace those
    children with the parent node for richer context.
    """
    if not docstore:
        return hits   # no docstore → skip merging

    # Group hits by parent_id
    parent_groups = {}
    no_parent     = []
    for h in hits:
        pid = h.get("parent_id")
        if pid and pid in docstore:
            parent_groups.setdefault(pid, []).append(h)
        else:
            no_parent.append(h)

    merged = list(no_parent)
    for pid, children in parent_groups.items():
        parent_node = docstore.get(pid, {})

        # Count how many children this parent has in the full docstore
        total_children = sum(
            1 for n in docstore.values() if n.get("parent_id") == pid
        )
        fraction = len(children) / max(total_children, 1)

        if fraction >= threshold and parent_node.get("text"):
            # Merge: replace children with the parent
            best_score = max(c["score"] for c in children)
            merged.append({
                "text":        parent_node["text"],
                "source_pdf":  parent_node["metadata"].get("source_pdf", ""),
                "parser_type": parent_node["metadata"].get("parser_type", ""),
                "parent_id":   parent_node.get("parent_id", ""),
                "score":       best_score,
                "merged":      True,
                "n_children":  len(children),
            })
        else:
            # Not enough children matched → keep individual hits
            merged.extend(children)

    # Sort by score descending
    return sorted(merged, key=lambda x: x["score"], reverse=True)


# ── Build prompt ──────────────────────────────────────────────────────────────

def build_prompt(query, context_chunks):
    sources = "\n\n".join(
        f"[Source {i+1}: {c['source_pdf']} | {c['parser_type']}]\n{c['text']}"
        for i, c in enumerate(context_chunks)
    )
    return f"""You are an expert teaching assistant for Microprocessors and Microcontrollers (MPMC).
Answer the student's question using ONLY the provided context. Be precise and technical.
If the answer is not in the context, say "I don't have enough information on this topic."

CONTEXT:
{sources}

STUDENT QUESTION: {query}

ANSWER:"""


# ── Generate answer ───────────────────────────────────────────────────────────

def generate_answer(prompt):
    response = client_gemini.models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,   # low temp = factual, deterministic
            max_output_tokens=1024,
        ),
    )
    return response.text


# ── Full RAG pipeline ─────────────────────────────────────────────────────────

def ask(query, top_k=DEFAULT_TOP_K, docstore=None, verbose=False, prompt_only=False):
    t0 = time.time()

    # 1. Embed query
    q_vec = embed_query(query)
    t_embed = time.time()

    # 2. Vector search
    hits = vector_search(q_vec, top_k)
    t_search = time.time()

    # 3. AutoMerging
    context = auto_merge(hits, docstore or {})
    t_merge = time.time()

    if verbose:
        print(f"\n  📎  Retrieved {len(hits)} chunks → merged to {len(context)} context block(s):")
        for i, c in enumerate(context):
            merged_tag = f" [MERGED from {c.get('n_children',1)} children]" if c.get("merged") else ""
            print(f"     #{i+1}  score={c['score']:.4f}  {c['source_pdf']}{merged_tag}")
            print(f"          {c['text'][:80].replace(chr(10),' ')}...")

    # 4. Build prompt + generate
    prompt = build_prompt(query, context)
    
    answer = "[PROMPT ONLY MODE - NO LLM API CALLED]"
    t_llm = time.time()

    if not prompt_only:
        answer = generate_answer(prompt)
        t_llm = time.time()

    # 5. Log everything
    timings = {
        "embed_ms":  int((t_embed  - t0)      * 1000),
        "search_ms": int((t_search - t_embed)  * 1000),
        "merge_ms":  int((t_merge  - t_search) * 1000),
        "llm_ms":    int((t_llm   - t_merge)   * 1000) if not prompt_only else 0,
        "total_ms":  int((time.time() - t0)    * 1000),
    }
    logger.log_query(query, hits, context, answer, timings, LLM_MODEL, EMBED_MODEL)

    if prompt_only:
        return prompt, context

    return answer, context


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="MPMC RAG Query Engine")
    ap.add_argument("--query",   type=str,  help="One-shot query string")
    ap.add_argument("--top-k",   type=int,  default=DEFAULT_TOP_K,
                    help=f"Chunks to retrieve (default: {DEFAULT_TOP_K})")
    ap.add_argument("--verbose", "-v", action="store_true",
                    help="Show retrieved chunks before the answer")
    ap.add_argument("--prompt-only", action="store_true",
                    help="Do not call the LLM API. Just output the context prompt to copy-paste.")
    args = ap.parse_args()

    print(f"\n🎓  MPMC RAG Query Engine")
    print(f"    LLM      : {LLM_MODEL}")
    print(f"    Embedder : {EMBED_MODEL}")
    print(f"    Vectors  : {collection.count():,}  (in ChromaDB)")

    # Load parent docstore for AutoMerging
    print("    Loading parent node docstore...", end="", flush=True)
    docstore = load_docstore()
    print(f" {len(docstore)} nodes loaded\n")

    if args.query:
        # One-shot mode
        answer, context = ask(args.query, args.top_k, docstore, args.verbose, args.prompt_only)
        print(f"❓  {args.query}\n")
        print(f"{'─'*60}")
        if args.prompt_only:
            print("📋  COPY THIS PROMPT TO WEB UI:\n")
        print(answer)
        print(f"{'─'*60}")
        print(f"\n📚  Sources: " +
              ", ".join(set(c["source_pdf"] for c in context)))
        return

    # Interactive chat mode
    print("💬  Interactive mode — type your question (or 'quit' to exit)\n")
    while True:
        try:
            query = input("❓  You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋  Goodbye!"); break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("👋  Goodbye!"); break

        print("\n⏳  Thinking...\n")
        try:
            answer, context = ask(query, args.top_k, docstore, args.verbose, args.prompt_only)
            if args.prompt_only:
                print(f"📋  COPY THIS PROMPT TO CHATGPT/GEMINI WEB:\n{'─'*60}\n")
            else:
                print(f"🤖  Answer:\n{'─'*60}\n")
            print(answer)
            print(f"\n{'─'*60}")
            print(f"📚  Sources: " +
                  ", ".join(set(c["source_pdf"] for c in context)))
            print()
        except Exception as e:
            print(f"❌  Error: {e}\n")


if __name__ == "__main__":
    main()
