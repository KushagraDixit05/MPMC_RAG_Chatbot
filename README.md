# 🤖 MPMC RAG Chatbot

A **Retrieval-Augmented Generation (RAG)** chatbot for the *Microprocessors and Microcontrollers (MPMC)* subject, built with a local-first approach to stay within API rate limits and reduce costs.

---

## 🏗️ Architecture

```
PDF files
   │
   ▼
ingest.py          ← LlamaParse: dual-parser (standard + agentic/multimodal)
   │ cache/        ← API results cached — never billed twice
   ▼
chunk.py           ← 3-level hierarchy: 1024 → 512 → 256 tokens
   │ storage/      ← LlamaIndex docstore (all parent + child nodes)
   │ chunks.json   ← Leaf-node export for embedding
   ▼
embed.py           ← Local sentence-transformers (all-MiniLM-L6-v2), no API
   │ chroma_db/    ← Persistent ChromaDB vector store (cosine similarity)
   ▼
query.py           ← AutoMerging Retrieval + Gemini Flash LLM answer
   │ rag_logs/     ← Full audit log (JSONL + human-readable)
   ▼
Answer + Sources
```

---

## ✨ Key Features

| Feature | Detail |
|---|---|
| **Dual Parser** | Standard (text-heavy pages) + Agentic/Multimodal (diagrams, schematics) via LlamaParse |
| **Page Classifier** | Local CV-based classifier routes pages to the correct parser automatically |
| **Credit Cache** | `cache/` prevents re-billing on repeated runs — resumable ingestion |
| **Local Embeddings** | `all-MiniLM-L6-v2` via sentence-transformers — 100% offline, no API limits |
| **AutoMerging Retrieval** | If >50% of a parent's children match → returns the full parent (512/1024 tok) for richer context |
| **Audit Logger** | Every query session is logged with timings, merged chunks, and LLM answer |

---

## 🚀 Pipeline Usage

### 0. Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in your API keys
```

### 1. Ingest PDFs → Markdown

```bash
python ingest.py                       # all PDFs in folder
python ingest.py --pdf MODULE-1.pdf    # single PDF
python ingest.py --dry-run             # classify only, no API calls
```

### 2. Hierarchical Chunking

```bash
python chunk.py
python chunk.py --stats-only
```

### 3. Embed Locally → ChromaDB

```bash
python embed.py
python embed.py --check    # sanity-check with a test query
```

### 4. Query the RAG Engine

```bash
python query.py                          # interactive chat mode
python query.py --query "8051 timers"    # one-shot query
python query.py --top-k 6 --verbose      # verbose output
python query.py --prompt-only            # skip LLM, get raw context prompt
```

---

## 📁 Project Structure

```
MPMC_RAG/
├── classify_pages.py   # Hybrid page classifier (native + scanned PDFs)
├── ingest.py           # LlamaParse ingestion pipeline (with caching)
├── chunk.py            # 3-level hierarchical chunker
├── embed.py            # Local batch embedder → ChromaDB
├── query.py            # RAG query engine with AutoMerging retrieval
├── rag_logger.py       # Audit logger for every query session
├── list_models.py      # Utility: list available Gemini models
├── requirements.txt    # Python dependencies
├── .env.example        # API key template (copy to .env)
└── .gitignore
```

> **Note:** `output.md`, `chunks.json`, `chroma_db/`, `storage/`, `cache/`, and `rag_logs/` are generated at runtime and excluded from version control.

---

## 🔑 Environment Variables

| Variable | Description |
|---|---|
| `LLAMA_CLOUD_API_KEY` | LlamaCloud key for PDF parsing via LlamaParse |
| `GEMINI_API_KEY` | Google Gemini key for LLM answer generation |

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `llama-parse` | Multimodal PDF parser (LlamaParse API) |
| `PyMuPDF` | Local PDF page classification |
| `sentence-transformers` | Local embedding (all-MiniLM-L6-v2) |
| `chromadb` | Local vector store |
| `google-genai` | Gemini Flash LLM client |
| `python-dotenv` | `.env` loading |
| `nest_asyncio` | Async fix for LlamaParse in sync scripts |

---

## 📝 License

MIT
