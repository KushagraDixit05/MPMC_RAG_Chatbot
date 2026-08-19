"""
rag_logger.py — RAG Pipeline Audit Logger
==========================================
Logs every query session to two files inside ./rag_logs/:

  rag_logs/rag_audit.jsonl   — machine-readable (one JSON per line)
  rag_logs/rag_audit.log     — human-readable, pretty-printed

Each log entry records:
  - timestamp & session_id
  - user query
  - retrieved leaf chunks (before merging): score, source, text preview
  - auto-merge decisions: which chunks were merged into which parent
  - final context blocks sent to the LLM
  - LLM model used + generated answer
  - per-step latency

Usage (imported by query.py — not run directly):
    from rag_logger import RAGLogger
    logger = RAGLogger()
    logger.log_query(query, hits, context, answer, timings)
"""

import json
import uuid
from datetime import datetime
from pathlib import Path

LOG_DIR = Path("rag_logs")


class RAGLogger:
    def __init__(self):
        LOG_DIR.mkdir(exist_ok=True)
        self.jsonl_path = LOG_DIR / "rag_audit.jsonl"
        self.log_path   = LOG_DIR / "rag_audit.log"
        self.session_id = str(uuid.uuid4())[:8]   # short ID per process run

    # ── Public entry point ────────────────────────────────────────────────────

    def log_query(self, query, hits, context, answer, timings, llm_model, embed_model):
        """
        Parameters
        ----------
        query       : str  — original user question
        hits        : list — raw leaf chunks from vector search
                             [{text, score, source_pdf, parser_type, parent_id, ...}]
        context     : list — final context blocks after AutoMerging
        answer      : str  — LLM-generated answer
        timings     : dict — {"embed_ms": int, "search_ms": int, "merge_ms": int,
                               "llm_ms": int, "total_ms": int}
        llm_model   : str
        embed_model : str
        """
        ts    = datetime.now()
        entry = self._build_entry(
            query, hits, context, answer, timings,
            llm_model, embed_model, ts
        )
        self._write_jsonl(entry)
        self._write_human_log(entry, ts)

    # ── Build structured log entry ─────────────────────────────────────────────

    def _build_entry(self, query, hits, context, answer, timings,
                     llm_model, embed_model, ts):

        # Classify which hits were merged vs kept as-is
        context_ids = {c.get("node_id", "") for c in context}
        merged_set  = {c.get("node_id", "") for c in context if c.get("merged")}

        leaf_chunks = []
        for rank, h in enumerate(hits, start=1):
            nid    = h.get("node_id", "")
            status = "merged_into_parent" if nid in merged_set else \
                     ("kept" if nid in context_ids else "discarded")
            leaf_chunks.append({
                "rank":        rank,
                "node_id":     nid,
                "parent_id":   h.get("parent_id", ""),
                "score":       h.get("score"),
                "source_pdf":  h.get("source_pdf"),
                "parser_type": h.get("parser_type"),
                "status":      status,
                "text_preview": h["text"][:200].replace("\n", " "),
            })

        context_blocks = []
        for i, c in enumerate(context, start=1):
            context_blocks.append({
                "context_rank": i,
                "source_pdf":   c.get("source_pdf"),
                "parser_type":  c.get("parser_type"),
                "is_merged":    c.get("merged", False),
                "n_children_merged": c.get("n_children", 1),
                "score":        c.get("score"),
                "char_count":   len(c.get("text", "")),
                "text_preview": c["text"][:300].replace("\n", " "),
            })

        return {
            "session_id":    self.session_id,
            "timestamp":     ts.isoformat(),
            "query":         query,
            "models": {
                "embed": embed_model,
                "llm":   llm_model,
            },
            "retrieval": {
                "n_leaf_hits":    len(hits),
                "n_context_blocks": len(context),
                "n_merged":       sum(1 for c in context if c.get("merged")),
                "leaf_chunks":    leaf_chunks,
            },
            "context_sent_to_llm": context_blocks,
            "answer":        answer,
            "timings_ms":    timings,
        }

    # ── Writers ────────────────────────────────────────────────────────────────

    def _write_jsonl(self, entry):
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _write_human_log(self, entry, ts):
        sep  = "═" * 70
        sep2 = "─" * 70

        lines = [
            "",
            sep,
            f"  🕐  {ts.strftime('%Y-%m-%d %H:%M:%S')}   session={entry['session_id']}",
            sep,
            f"  ❓  QUERY : {entry['query']}",
            "",
            f"  📡  VECTOR SEARCH  ({entry['retrieval']['n_leaf_hits']} leaf chunks retrieved)",
            sep2,
        ]

        for lc in entry["retrieval"]["leaf_chunks"]:
            status_icon = {"kept": "✅", "merged_into_parent": "🔀", "discarded": "❌"}.get(lc["status"], "?")
            lines += [
                f"  #{lc['rank']:>2}  score={lc['score']:.4f}  {status_icon} {lc['status'].upper()}",
                f"       PDF  : {lc['source_pdf']} ({lc['parser_type']})",
                f"       IDs  : node={lc['node_id'][:12]}... → parent={lc['parent_id'][:12]}...",
                f"       TEXT : {lc['text_preview'][:120]}",
                "",
            ]

        r = entry["retrieval"]
        lines += [
            sep2,
            f"  🔀  AUTO-MERGE: {r['n_leaf_hits']} hits → {r['n_context_blocks']} context block(s)"
            f"  ({r['n_merged']} merge(s) triggered)",
            "",
            f"  📋  CONTEXT SENT TO LLM  ({entry['retrieval']['n_context_blocks']} block(s))",
            sep2,
        ]

        for cb in entry["context_sent_to_llm"]:
            merge_tag = f" [MERGED from {cb['n_children_merged']} children]" if cb["is_merged"] else ""
            lines += [
                f"  #{cb['context_rank']}  {cb['source_pdf']} | {cb['parser_type']}"
                f" | {cb['char_count']} chars{merge_tag}",
                f"     {cb['text_preview'][:150]}",
                "",
            ]

        t = entry["timings_ms"]
        lines += [
            sep2,
            f"  ⏱️   LATENCY: embed={t.get('embed_ms',0)}ms | search={t.get('search_ms',0)}ms"
            f" | merge={t.get('merge_ms',0)}ms | llm={t.get('llm_ms',0)}ms"
            f" | total={t.get('total_ms',0)}ms",
            "",
            f"  🤖  ANSWER  (model: {entry['models']['llm']})",
            sep2,
            entry["answer"],
            sep,
            "",
        ]

        with self.log_path.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
