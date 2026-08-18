"""
chunk.py — Hierarchical Chunking with AutoMerging support
==========================================================
Creates a 3-level chunk hierarchy from output.md:

  Level 0  (1024 tokens) ─ Section/topic context      [parent]
  Level 1  ( 512 tokens) ─ Sub-section context         [intermediate]
  Level 2  ( 256 tokens) ─ Precise retrieval units     [leaf ← embedded]

Strategy:
  1. Split output.md by Markdown headers (MarkdownNodeParser)
     → keeps each topic self-contained before hierarchy is applied
  2. Apply HierarchicalNodeParser per topic section
     → builds parent ↔ child relationships WITHIN each topic (never across)
  3. Persist ALL nodes to ./storage/ (LlamaIndex native format)
     → AutoMergingRetriever uses this to walk parent references at query time
  4. Save leaf nodes to chunks.json for inspection

During retrieval (embed.py / query.py):
  - VectorStoreIndex embeds ONLY leaf nodes (256 tokens) → high precision
  - AutoMergingRetriever: if >50% of a parent's children match → return parent
    → LLM gets full context, not just a fragment

Usage:
    python chunk.py
    python chunk.py --stats-only
"""

import argparse
import json
import re
from pathlib import Path

INPUT_PATH   = Path("output.md")
STORAGE_DIR  = Path("storage")
CHUNKS_PATH  = Path("chunks.json")

# ── Parse output.md into sections ─────────────────────────────────────────────

def parse_output_md(path: Path):
    """Split output.md on <!-- source: X | parser: Y --> markers."""
    text    = path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"<!--\s*source:\s*(?P<src>[^|]+?)\s*\|\s*parser:\s*(?P<typ>\w+)\s*-->"
    )
    matches  = list(pattern.finditer(text))
    sections = []

    for i, m in enumerate(matches):
        start   = m.end()
        end     = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip().lstrip("-").strip()
        if content:
            sections.append({
                "source_pdf":  m.group("src").strip(),
                "parser_type": m.group("typ").strip(),
                "content":     content,
            })

    if not sections:
        sections = [{"source_pdf": "output.md", "parser_type": "unknown",
                     "content": text}]
    return sections


# ── Build hierarchical nodes ───────────────────────────────────────────────────

def build_hierarchical_nodes(sections):
    """
    Two-pass node construction:
      Pass 1: MarkdownNodeParser splits each section on ## / ### headers
              → each resulting node = one coherent topic
      Pass 2: HierarchicalNodeParser subdivides each topic into 3 levels
              → parent-child relationships stay within a single topic
    """
    from llama_index.core import Document
    from llama_index.core.node_parser import (
        HierarchicalNodeParser,
        MarkdownNodeParser,
    )

    md_parser   = MarkdownNodeParser()
    hier_parser = HierarchicalNodeParser.from_defaults(
        chunk_sizes=[1024, 512, 256]
    )

    all_nodes = []

    for sec in sections:
        base_meta = {
            "source_pdf":  sec["source_pdf"],
            "parser_type": sec["parser_type"],
        }
        doc = Document(text=sec["content"], metadata=base_meta)

        # Pass 1 — split on headers
        try:
            md_nodes = md_parser.get_nodes_from_documents([doc])
        except Exception:
            md_nodes = [doc]

        # Pass 2 — build hierarchy within each header-section
        for md_node in md_nodes:
            node_text = getattr(md_node, "text", "").strip()
            if not node_text:
                continue

            # Merge metadata: base + any header info MarkdownNodeParser added
            merged_meta = {**base_meta}
            if hasattr(md_node, "metadata") and md_node.metadata:
                merged_meta.update({
                    k: v for k, v in md_node.metadata.items()
                    if k not in ("source_pdf", "parser_type")
                })

            sub_doc   = Document(text=node_text, metadata=merged_meta)
            sub_nodes = hier_parser.get_nodes_from_documents([sub_doc])
            all_nodes.extend(sub_nodes)

    return all_nodes


# ── Persist + stats ────────────────────────────────────────────────────────────

def persist_nodes(all_nodes):
    """Store all nodes in LlamaIndex's native docstore format."""
    from llama_index.core import StorageContext
    from llama_index.core.storage.docstore import SimpleDocumentStore

    docstore = SimpleDocumentStore()
    docstore.add_documents(all_nodes)

    ctx = StorageContext.from_defaults(docstore=docstore)
    STORAGE_DIR.mkdir(exist_ok=True)
    ctx.persist(persist_dir=str(STORAGE_DIR))
    return ctx


def save_leaf_chunks(leaf_nodes):
    """Save leaf nodes to chunks.json for inspection / manual embedding."""
    chunks = []
    for i, node in enumerate(leaf_nodes):
        meta = node.metadata or {}
        chunks.append({
            "chunk_id":    i,
            "node_id":     node.node_id,
            "parent_id":   (node.parent_node.node_id
                            if node.parent_node else None),
            "level":       2,   # leaf = level 2 in [1024, 512, 256]
            "source_pdf":  meta.get("source_pdf",  ""),
            "parser_type": meta.get("parser_type", ""),
            "header":      meta.get("Header_1", meta.get("header_path", "/")),
            "text":        node.text,
            "char_count":  len(node.text),
        })
    CHUNKS_PATH.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return chunks


def print_stats(all_nodes, leaf_nodes):
    from llama_index.core.node_parser import get_root_nodes

    root_nodes   = get_root_nodes(all_nodes)
    inter_nodes  = [n for n in all_nodes
                    if n not in leaf_nodes and n not in root_nodes]

    chars_leaf   = [len(n.text) for n in leaf_nodes]
    avg_leaf     = sum(chars_leaf) / len(chars_leaf) if chars_leaf else 0

    # Per-PDF breakdown (leaf nodes)
    by_pdf = {}
    for n in leaf_nodes:
        pdf = n.metadata.get("source_pdf", "unknown")
        by_pdf[pdf] = by_pdf.get(pdf, 0) + 1

    print(f"\n{'─'*62}")
    print(f"  📦  Hierarchical Chunking Statistics")
    print(f"{'─'*62}")
    print(f"  Level 0  (1024 tok)  root/section nodes : {len(root_nodes):>5}")
    print(f"  Level 1  ( 512 tok)  intermediate nodes : {len(inter_nodes):>5}")
    print(f"  Level 2  ( 256 tok)  leaf nodes (embed) : {len(leaf_nodes):>5}")
    print(f"  Total nodes in store               : {len(all_nodes):>5}")
    print(f"\n  Leaf node stats:")
    print(f"    Avg chars : {avg_leaf:.0f}")
    print(f"    Min chars : {min(chars_leaf) if chars_leaf else 0}")
    print(f"    Max chars : {max(chars_leaf) if chars_leaf else 0}")
    print(f"\n  Leaf nodes by PDF:")
    for pdf, count in by_pdf.items():
        print(f"    {pdf:<48} {count:>5}")
    print(f"{'─'*62}\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats-only", action="store_true",
                    help="Print stats only — don't save to disk")
    args = ap.parse_args()

    print("\n🏗️   Hierarchical Chunking Pipeline")
    print("    Levels: 1024 → 512 → 256 tokens  (root → intermediate → leaf)")

    if not INPUT_PATH.exists():
        print(f"❌  {INPUT_PATH} not found. Run ingest.py first."); return

    # Step 1: parse
    print("\n  📖  Parsing output.md sections...")
    sections = parse_output_md(INPUT_PATH)
    print(f"      {len(sections)} document section(s) found")

    # Step 2: build hierarchy
    print("  🏗️   Building hierarchical nodes (3 levels)...")
    all_nodes = build_hierarchical_nodes(sections)

    from llama_index.core.node_parser import get_leaf_nodes
    leaf_nodes = get_leaf_nodes(all_nodes)

    # Step 3: stats
    print_stats(all_nodes, leaf_nodes)

    if args.stats_only:
        print("  ⏭️   [stats-only] Skipping save."); return

    # Step 4: persist all nodes to ./storage/
    print("  💾  Persisting all nodes to ./storage/ ...")
    persist_nodes(all_nodes)
    print(f"      ✅ {len(all_nodes)} nodes saved (parents + children)")

    # Step 5: save leaf nodes to chunks.json
    print("  💾  Saving leaf nodes to chunks.json ...")
    save_leaf_chunks(leaf_nodes)
    print(f"      ✅ {len(leaf_nodes)} leaf chunks saved\n")

    print("  📌  How retrieval will work:")
    print("      1. embed.py embeds ONLY the leaf nodes (256-tok)")
    print("      2. At query time, AutoMergingRetriever fetches leaf matches")
    print("      3. If >50% of a parent's children match → parent is returned")
    print("         so the LLM gets the full 512 or 1024-token context block")
    print(f"\n  🚀  Next step: run embed.py to generate embeddings!\n")


if __name__ == "__main__":
    main()
