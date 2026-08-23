# MPMC RAG Chatbot — Detailed Project Documentation

> **Subject:** Microprocessors & Microcontrollers (MPMC), Sem 7  
> **Repository:** [KushagraDixit05/MPMC_RAG_Chatbot](https://github.com/KushagraDixit05/MPMC_RAG_Chatbot)  
> **Stack:** Python · LlamaParse · sentence-transformers · ChromaDB · Gemini Flash

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Motivation & Goals](#2-motivation--goals)
3. [High-Level Architecture](#3-high-level-architecture)
4. [Pipeline Deep-Dive](#4-pipeline-deep-dive)
   - [Stage 0 — Page Classification (`classify_pages.py`)](#stage-0--page-classification-classify_pagespy)
   - [Stage 1 — PDF Ingestion (`ingest.py`)](#stage-1--pdf-ingestion-ingestpy)
   - [Stage 2 — Hierarchical Chunking (`chunk.py`)](#stage-2--hierarchical-chunking-chunkpy)
   - [Stage 3 — Local Embedding (`embed.py`)](#stage-3--local-embedding-embedpy)
   - [Stage 4 — RAG Query Engine (`query.py`)](#stage-4--rag-query-engine-querypy)
   - [Stage 5 — Audit Logging (`rag_logger.py`)](#stage-5--audit-logging-rag_loggerpy)
5. [Key Design Decisions](#5-key-design-decisions)
6. [Data & Artifacts](#6-data--artifacts)
7. [Environment & Setup](#7-environment--setup)
8. [Usage Reference](#8-usage-reference)
9. [Challenges & How We Solved Them](#9-challenges--how-we-solved-them)
10. [What We Learned](#10-what-we-learned)

---

## 1. Project Overview

This project is a **Retrieval-Augmented Generation (RAG) chatbot** built specifically for the MPMC (Microprocessors and Microcontrollers) subject. It lets a student ask natural-language questions like *"How does the 8051 timer work?"* or *"Explain the 8086 memory segmentation"*, and the system answers by:

1. Searching a local vector database of textbook content
2. Retrieving the most relevant chunks (with automatic context expansion)
3. Feeding those chunks to Gemini Flash as grounded context
4. Returning a precise, source-cited answer

The entire retrieval pipeline (embedding + vector search + context merging) runs **100% locally** with no API calls at query time — only the final LLM generation uses the Gemini API.

---

## 2. Motivation & Goals

### The Problem

Standard LLMs like Gemini or ChatGPT have no knowledge of your specific MPMC textbook. Uploading a 12 MB PDF every session is slow and wasteful. Additionally, raw PDF text is noisy — it contains page headers, footers, page numbers, and mixed technical diagrams that confuse plain text parsers.

### Our Design Goals

| Goal | Approach |
|---|---|
| **Zero repeat API costs** | Cache LlamaParse results after first run |
| **Handle technical diagrams** | Dual-parser: standard for text, agentic (multimodal) for schematics |
| **Local, offline retrieval** | `sentence-transformers` + ChromaDB — no embedding API |
| **Rich context for LLM** | AutoMerging: expand small matching chunks into their parent sections |
| **Debuggable pipeline** | Full audit log of every query, retrieved chunk, and merge decision |
| **Resumable processing** | Incremental embedding — never re-embed what's already in ChromaDB |

---

## 3. High-Level Architecture

```
PDFs (MODULE-1.pdf, MODULE-3.pdf, etc.)
         │
         ▼
┌─────────────────────────────────────┐
│  classify_pages.py                  │
│  Local CV/structural analysis       │
│  → routes pages: text vs. diagram   │
└───────────────┬─────────────────────┘
                │
         ┌──────▼──────┐
         │  ingest.py  │
         │  LlamaParse │
         │  Standard   │  ← text pages     (1 credit/page)
         │  Agentic    │  ← diagram pages  (5 credits/page)
         │  + cache/   │  ← prevents re-billing
         └──────┬──────┘
                │  output.md
                ▼
┌─────────────────────────────────────┐
│  chunk.py                           │
│  3-level hierarchy:                 │
│    1024 tok → 512 tok → 256 tok     │
│  storage/ (docstore, all nodes)     │
│  chunks.json (leaf nodes export)    │
└───────────────┬─────────────────────┘
                │
                ▼
┌─────────────────────────────────────┐
│  embed.py                           │
│  all-MiniLM-L6-v2 (local, offline) │
│  ChromaDB collection "mpmc_rag"     │
│  cosine similarity, upsert-safe     │
└───────────────┬─────────────────────┘
                │
                ▼
┌─────────────────────────────────────┐
│  query.py                           │
│  1. embed query (local)             │
│  2. ChromaDB vector search          │
│  3. AutoMerging (leaf → parent)     │
│  4. Gemini Flash 2.5 → answer       │
│  5. RAGLogger audit                 │
└─────────────────────────────────────┘
```

---

## 4. Pipeline Deep-Dive

### Stage 0 — Page Classification (`classify_pages.py`)

Before spending any API credits, every page in every PDF is classified locally as either **text** or **diagram**. This is a fully local, zero-cost operation using PyMuPDF.

#### Why is this needed?

Technical textbooks have two fundamentally different types of content:
- **Text pages:** Prose explanations, data tables, numbered lists — best parsed by a fast standard markdown parser.
- **Diagram pages:** Block diagrams, timing diagrams, pin-out schematics, circuit drawings — need a vision/multimodal model to describe in text form.

Routing them to different parsers optimises both quality and cost (agentic parsing costs 5× standard).

#### How the Classifier Works

The classifier uses a **hybrid strategy** based on whether the PDF is "native" (has a real text layer) or "scanned" (is an image-only scan).

**Native PDF path (structural analysis):**
```
classify_native_page(page):
  chars    = count extracted characters
  images   = count embedded bitmap images
  drawings = count vector path elements
  
  → diagram if: has embedded images, OR
               many vector paths with sparse text, OR
               very few chars + any graphics
```

**Scanned PDF path (image analysis):**
```
classify_scanned_page(grayscale_image):
  1. Threshold → binary image (dark ink = 1)
  2. ink_fraction = mean ink density of page
  3. row_sums = horizontal projection profile
  4. Smooth + find peaks (text lines appear as regular peaks)
  
  → diagram if: ink too sparse (< 4%)  — whitespace-heavy diagrams
                too few peaks (< 8)    — not enough text lines
                irregular peak spacing — not regular text rows
```

The auto-detection between native and scanned is simple: if PyMuPDF can extract ≥ 80 characters from a page, it's native; otherwise it's treated as scanned and rendered to a grayscale image for analysis.

#### Output

Page numbers grouped into **range strings** like `"1-5,7,9-15"` — passed directly to LlamaParse's `target_pages` parameter.

---

### Stage 1 — PDF Ingestion (`ingest.py`)

Ingestion is the only stage that calls an external paid API. We spent significant effort making it safe, resumable, and credit-efficient.

#### Dual-Parser Strategy

Two LlamaParse parser instances are created with different system prompts:

**Standard Parser** (`premium_mode=False` — 1 credit/page):
```
System prompt: "Extract only the main body text and data tables.
STRICTLY IGNORE page headers, footers, chapter titles, and page numbers.
Preserve tables in Markdown table syntax."
```

**Agentic Parser** (`premium_mode=True` — 5 credits/page, uses vision model):
```
System prompt: "For every diagram/figure/schematic on the page:
(1) Identify the diagram type (block diagram, timing diagram, etc.)
(2) Describe all components, signals, buses, labels, arrows, connections
(3) Use the figure title as a Markdown heading
(4) Represent data tables in Markdown table format."
```

#### Credit Cache

Every successful API response is saved to `cache/<pdf>__<type>__<hash>.json`. On subsequent runs, the script loads from cache instead of calling the API. The cache key is:

```
<pdf_stem>__<parser_type>__<md5_of_page_range_string>.json
```

This means:
- Re-running `ingest.py` on an already-processed PDF costs **0 credits**
- Adding a new PDF only processes the new one
- `--clear-cache` forces a full fresh re-parse

#### Output

All parsed documents are combined into `output.md`, with HTML comment separators marking source metadata:
```html
<!-- source: MODULE-3.pdf | parser: standard -->

(markdown content here)

---

<!-- source: MODULE-3.pdf | parser: agentic -->

(diagram descriptions here)
```

---

### Stage 2 — Hierarchical Chunking (`chunk.py`)

Raw parsed markdown is too large to embed meaningfully. This stage creates a **3-level chunk hierarchy** that makes AutoMerging possible at query time.

#### Why Hierarchical Chunking?

The tension in RAG is:
- **Small chunks** → high precision (a 256-token chunk maps tightly to one concept), but the LLM gets too little context and can't synthesize a full answer.
- **Large chunks** → richer context for the LLM, but low precision — similarity search finds chunks that are only partially relevant.

**AutoMerging solves this**: embed small chunks for precision, but if enough small chunks from the same parent match a query, return the whole parent. The LLM gets rich context; vector search stays precise.

#### The Three Levels

```
Level 0 — 1024 tokens  (root / section)
  → Broadest context window. Represents a full topic section.
  → Used as fallback when many sub-sections match.

Level 1 — 512 tokens   (intermediate)
  → Sub-section granularity.
  → A parent of leaf nodes; a child of root nodes.

Level 2 — 256 tokens   (leaf)
  → Embedded into ChromaDB. The unit of retrieval.
  → High precision: maps to one specific idea or definition.
```

#### Two-Pass Construction

**Pass 1 — MarkdownNodeParser:**  
Splits each document section on `##` and `###` headers. This ensures the hierarchical chunker never creates parent-child relationships that straddle topic boundaries (e.g., a 1024-token parent that mixes "8051 timers" and "8086 interrupts").

**Pass 2 — HierarchicalNodeParser:**  
Applied within each header-section. Subdivides into the 3-level tree, creating `parent_node` and `child_node` references that LlamaIndex's AutoMergingRetriever can walk at query time.

#### Output

- `storage/docstore.json` — All nodes (all 3 levels) with parent-child relationships, saved in LlamaIndex's native JSON format
- `chunks.json` — Leaf nodes only, exported for easy inspection and incremental embedding

---

### Stage 3 — Local Embedding (`embed.py`)

This is the data ingest step into the vector database. It reads `chunks.json` and populates ChromaDB.

#### Key Design: 100% Local, Zero API Cost

We use **`all-MiniLM-L6-v2`** from the `sentence-transformers` library. This model:
- Runs on CPU (no GPU required)
- Produces 384-dimensional embeddings
- Is already cached locally in the HuggingFace model cache (`~/.cache/huggingface/`)
- Has zero network calls after first download (loaded with `local_files_only=True`)

#### Batch Processing

Chunks are embedded in batches of 256 for CPU efficiency. ChromaDB's `upsert()` is used instead of `add()`, which means:
- Re-running `embed.py` is completely safe
- Already-embedded chunks are skipped via ID lookup
- Processing can be interrupted and resumed

#### Collection Configuration

```python
collection = client_chroma.get_or_create_collection(
    name="mpmc_rag",
    metadata={"hnsw:space": "cosine"},  # cosine similarity for semantic search
)
```

Cosine similarity is preferred over L2 distance for text embeddings because it's invariant to the magnitude of the vector — only direction matters for semantic meaning.

#### Stored Metadata Per Vector

Each vector stored in ChromaDB carries:
```json
{
  "chunk_id":    <sequential integer>,
  "parent_id":   "<uuid of parent node>",
  "source_pdf":  "MODULE-3.pdf",
  "parser_type": "standard | agentic",
  "header":      "/ or Markdown header path",
  "char_count":  <integer>
}
```

The `parent_id` is the critical link that `query.py`'s AutoMerging step uses to look up parent nodes from the docstore.

---

### Stage 4 — RAG Query Engine (`query.py`)

The query engine wires all the components together into a single `ask()` function and exposes both a one-shot CLI mode and an interactive chat mode.

#### The Full `ask()` Pipeline

```
ask(query, top_k=5):

  1. embed_query(query)
     → SentenceTransformer.encode([query])
     → Returns a 384-dim float vector

  2. vector_search(q_vec, top_k)
     → ChromaDB collection.query(query_embeddings=[q_vec], n_results=top_k)
     → Returns top-K leaf chunks with cosine similarity scores

  3. auto_merge(hits, docstore)
     → For each unique parent_id among the hits:
         total_children = how many leaf nodes does this parent have (from docstore)
         matched_fraction = len(hits_with_this_parent) / total_children
         if matched_fraction >= 0.5:
             MERGE: replace those leaf hits with the full parent node text
             (512 or 1024 tokens of context instead of 256)
     → Sorted by score (merged nodes inherit the best child score)

  4. build_prompt(query, context_chunks)
     → Formats a grounded prompt for Gemini:
         "You are an MPMC teaching assistant. Answer using ONLY the context."

  5. generate_answer(prompt)
     → Gemini Flash 2.5 with temperature=0.2
     → max_output_tokens=1024
     → Low temperature = factual, deterministic, not hallucination-prone

  6. logger.log_query(...)
     → Records full audit trail to rag_logs/
```

#### AutoMerging — Concrete Example

Suppose the query is *"8051 timer control register"* and ChromaDB returns 5 leaf chunks:
- Chunks A, B, C all have `parent_id = "xyz"` (a 512-token intermediate node about "8051 Timers")
- Chunk D has `parent_id = "abc"` (a different section)
- Chunk E has no parent

Parent `"xyz"` has 4 total children. 3 out of 4 matched → 75% ≥ 50% threshold.  
→ **AutoMerging triggers**: A, B, C are replaced by their parent (the full 512-token "8051 Timers" context).  
→ The LLM receives the full timer section instead of three disconnected 256-token fragments.

#### Prompt Design

```
You are an expert teaching assistant for Microprocessors and Microcontrollers (MPMC).
Answer the student's question using ONLY the provided context. Be precise and technical.
If the answer is not in the context, say "I don't have enough information on this topic."

CONTEXT:
[Source 1: MODULE-3.pdf | standard]
(chunk text)

[Source 2: MODULE-3.pdf | agentic]
(diagram description)

STUDENT QUESTION: <query>

ANSWER:
```

The strict *"use ONLY the context"* instruction and low temperature together prevent hallucination.

#### CLI Modes

| Mode | Command |
|---|---|
| Interactive chat | `python query.py` |
| One-shot query | `python query.py --query "8051 timer modes"` |
| Verbose (show chunks) | `python query.py --verbose` |
| More context | `python query.py --top-k 8` |
| No LLM, just context | `python query.py --prompt-only` |

---

### Stage 5 — Audit Logging (`rag_logger.py`)

Every single query is fully logged in two formats:

**`rag_logs/rag_audit.jsonl`** — Machine-readable (one JSON object per line). Suitable for post-hoc analysis, plotting retrieval quality metrics, or debugging.

**`rag_logs/rag_audit.log`** — Human-readable, pretty-printed. Shows the full story of each query including:
- Which chunks were retrieved (with cosine scores)
- Which chunks were merged vs kept vs discarded
- The exact context sent to the LLM
- Per-step latency (embed / search / merge / LLM / total ms)
- The final generated answer

#### Log Entry Structure

```json
{
  "session_id": "a3f1bc20",
  "timestamp": "2026-08-14T15:32:11.452Z",
  "query": "Explain 8051 timer modes",
  "models": { "embed": "all-MiniLM-L6-v2", "llm": "gemini-2.5-flash" },
  "retrieval": {
    "n_leaf_hits": 5,
    "n_context_blocks": 3,
    "n_merged": 1,
    "leaf_chunks": [
      { "rank": 1, "score": 0.8721, "status": "merged_into_parent", ... },
      ...
    ]
  },
  "context_sent_to_llm": [...],
  "answer": "The 8051 has two timers (Timer 0 and Timer 1)...",
  "timings_ms": { "embed_ms": 12, "search_ms": 4, "merge_ms": 1, "llm_ms": 2340, "total_ms": 2357 }
}
```

A chunk's `status` can be:
- `kept` — included in context as-is
- `merged_into_parent` — replaced by a larger parent node
- `discarded` — retrieved but parent merge made it redundant

---

## 5. Key Design Decisions

### Why LlamaParse over PyMuPDF for text extraction?

PyMuPDF is used for page *classification* (free, local), but for *extraction*, raw PDF text is noisy — especially in technical books with complex layouts, multi-column text, and interleaved figures. LlamaParse understands the document structure and outputs clean Markdown with proper table syntax.

### Why `all-MiniLM-L6-v2` and not OpenAI/Gemini embeddings?

Three reasons:
1. **Rate limits** — Embedding thousands of chunks through an API would hit quota walls immediately.
2. **Cost** — Local embeddings have zero marginal cost after the model is downloaded.
3. **Repeatability** — Local models are deterministic; API embedding models can be updated silently, changing your vector space.

`all-MiniLM-L6-v2` is a well-benchmarked 22M-parameter model that performs strongly on semantic similarity tasks. For technical/STEM text retrieval, it's more than adequate.

### Why ChromaDB over FAISS or Pinecone?

- **ChromaDB is persistent by default** — no manual save/load logic needed.
- It stores documents and metadata alongside the vectors, so we don't need a separate metadata store.
- It's fully local (unlike Pinecone).
- For our dataset size (a few thousand chunks), ChromaDB's HNSW index performs excellently.

### Why Gemini Flash 2.5 for the LLM?

- Fast response time (~2-3 seconds)
- Google's free tier is generous for development
- Works well with grounded/context-only prompts
- The `temperature=0.2` setting keeps it factual

### Why a 3-level hierarchy (1024/512/256) over flat chunking?

Flat 256-token chunking gives good precision but the LLM gets tiny, decontextualized fragments. Flat 1024-token chunking gives good context but poor retrieval precision. The 3-level hierarchy gives us **both simultaneously** through the AutoMerging mechanism.

---

## 6. Data & Artifacts

### Source PDFs

| File | Size | Content |
|---|---|---|
| `MPMC_text_book.pdf` | ~12 MB | Full MPMC textbook |
| `MODULE-1.pdf` | ~1.5 MB | Module 1 only |
| `MODULE-3.pdf` | ~4 MB | Module 3 only |
| `MODULE-4-.pdf` | ~830 KB | Module 4 only |

### Generated Artifacts (gitignored)

| Artifact | Generated by | Description |
|---|---|---|
| `cache/` | `ingest.py` | LlamaParse API response cache (JSON files) |
| `output.md` | `ingest.py` | Combined Markdown from all PDFs (~1 MB) |
| `chunks.json` | `chunk.py` | Leaf node export (~1.6 MB, ~6000 chunks) |
| `storage/` | `chunk.py` | LlamaIndex docstore with full node tree |
| `chroma_db/` | `embed.py` | ChromaDB vector store (persistent) |
| `rag_logs/` | `query.py` | Query audit logs (.jsonl + .log) |

---

## 7. Environment & Setup

### Prerequisites

- Python 3.10+
- A virtual environment (strongly recommended)
- API keys for LlamaCloud and Google Gemini

### Installation

```bash
# Clone the repo
git clone https://github.com/KushagraDixit05/MPMC_RAG_Chatbot.git
cd MPMC_RAG_Chatbot

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate   # Linux/macOS
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Configure API keys
cp .env.example .env
# Edit .env and fill in your keys
```

### Environment Variables (`.env`)

```dotenv
LLAMA_CLOUD_API_KEY=<your LlamaCloud key>   # from https://cloud.llamaindex.ai
GEMINI_API_KEY=<your Gemini key>            # from https://aistudio.google.com/app/apikey
```

### Python Dependencies

| Package | Version | Purpose |
|---|---|---|
| `llama-parse` | 0.6.4 | Multimodal PDF parsing via LlamaParse API |
| `nest_asyncio` | 1.6.0 | Async compatibility fix for LlamaParse in sync scripts |
| `python-dotenv` | 1.0.1 | `.env` file loading |
| `PyMuPDF` | ≥1.24.0 | Local PDF page classification (text extraction + rendering) |
| `google-genai` | ≥0.1.0 | Gemini Flash LLM client |
| `chromadb` | ≥0.5.0 | Local persistent vector store |
| `sentence-transformers` | ≥3.0.0 | Local embedding model (all-MiniLM-L6-v2) |

*(LlamaIndex core dependencies — `llama-index-core`, `llama-index-node-parser-*` — are pulled in transitively by `llama-parse`.)*

---

## 8. Usage Reference

### Full Pipeline (first time)

```bash
# Step 1: Classify and parse PDFs → output.md
python ingest.py

# Step 2: Build 3-level chunk hierarchy → storage/ + chunks.json
python chunk.py

# Step 3: Embed leaf chunks → chroma_db/
python embed.py

# Step 4: Ask questions!
python query.py
```

### Individual Script Options

#### `classify_pages.py`
```bash
python classify_pages.py                          # all PDFs
python classify_pages.py --pdf MODULE-3.pdf       # single PDF
python classify_pages.py --verbose                # per-page detail
python classify_pages.py --output-json out.json   # save results
```

#### `ingest.py`
```bash
python ingest.py                        # all PDFs in folder
python ingest.py --pdf MODULE-1.pdf    # single PDF
python ingest.py --dry-run             # classify only, 0 credits used
python ingest.py --clear-cache        # delete cache, force re-parse
```

#### `chunk.py`
```bash
python chunk.py               # run full chunking pipeline
python chunk.py --stats-only  # just print statistics, don't save
```

#### `embed.py`
```bash
python embed.py          # embed all unembedded chunks
python embed.py --check  # embed + run a test query afterwards
```

#### `query.py`
```bash
python query.py                              # interactive chat loop
python query.py --query "8051 timer modes"   # one-shot query
python query.py --top-k 8 --verbose          # more chunks, show details
python query.py --prompt-only                # output raw context prompt (skip LLM)
```

---

## 9. Challenges & How We Solved Them

### Challenge 1: LlamaParse API Rate Limits & Credits

**Problem:** LlamaParse has a credit quota. Running the ingestion pipeline twice would double the cost.

**Solution:** The credit cache system in `ingest.py`. After every successful API call, the result is saved to `cache/`. Every subsequent run checks the cache first. This made it safe to iterate on chunking and embedding without ever re-parsing.

### Challenge 2: Technical Diagrams Lost in Plain Text Extraction

**Problem:** The MPMC textbook is full of block diagrams, timing diagrams, and circuit schematics. PyMuPDF's plain text extraction just skips these entirely or extracts garbage.

**Solution:** The `classify_pages.py` page classifier identifies diagram-heavy pages, and `ingest.py` routes them to LlamaParse's agentic (vision) parser. The agentic parser's system prompt instructs it to describe each diagram in structured natural language — block components, signal names, connection arrows — making them searchable and retrievable.

### Challenge 3: `nest_asyncio` Conflict with LlamaParse

**Problem:** LlamaParse uses `asyncio` internally. Running it from a synchronous Python script raised an `event loop already running` error in some environments.

**Solution:** `nest_asyncio.apply()` at the top of `ingest.py` patches the event loop to allow nested calls, which is the standard workaround for this issue.

### Challenge 4: Chunk Context Too Narrow for LLM

**Problem:** Initial testing with flat 256-token chunks showed the LLM often gave incomplete answers because each chunk only contained a fragment of the explanation.

**Solution:** The AutoMerging retrieval strategy was implemented. Instead of always returning small chunks, the system detects when multiple small chunks from the same parent section are relevant, and upgrades to the full parent context. This dramatically improved answer quality for multi-step explanations (like "explain how Timer 0 Mode 1 works").

### Challenge 5: Docstore Format Parsing

**Problem:** LlamaIndex's `storage/docstore.json` has a nested format (`docstore/data → {id → {__data__ → {...}}}`). Reading parent-child relationships required understanding this internal schema.

**Solution:** The `load_docstore()` function in `query.py` manually parses this nested structure and extracts the `relationships["1"]` field (which is LlamaIndex's internal code for `PARENT`) to reconstruct the parent-child map needed for AutoMerging.

### Challenge 6: Resumable Embedding

**Problem:** Embedding thousands of chunks takes several minutes. If it crashes halfway, we'd have to start over.

**Solution:** `embed.py` uses ChromaDB's `upsert()` instead of `add()`, and at startup queries for all existing IDs with `collection.get(include=[])`. Chunks already in the store are skipped. This makes embedding fully resumable from any interruption point.

---

## 10. What We Learned

- **RAG pipeline design is modular by nature.** Each stage (parse → chunk → embed → retrieve → generate) is decoupled. This made it easy to iterate on one stage without touching the others.

- **Local embeddings are underrated.** `all-MiniLM-L6-v2` is small (22M params), fast on CPU, and retrieval quality was excellent for technical MPMC content — no API dependency needed for the hot path.

- **Page classification is worth the engineering effort.** The hybrid native/scanned classifier added complexity, but it made the ingestion pipeline truly automatic. Without it, we'd have to manually specify which pages had diagrams.

- **Caching is critical for pipelines with paid APIs.** The credit cache was one of the first things we built, and it paid off immediately by making it safe to experiment with chunking and querying without burning credits.

- **AutoMerging is a meaningful improvement over flat chunking** for technical Q&A where answers span multiple sentences/subsections. The retrieval precision of small chunks + the context richness of large chunks is a genuinely useful combination.

- **Full audit logging from day one** makes debugging retrieval failures much easier. When an answer is wrong, the log immediately shows whether the issue was in retrieval (wrong chunks), merging (wrong merge decision), or generation (LLM misinterpreted good context).

---

*Documentation last updated: August 2026*
