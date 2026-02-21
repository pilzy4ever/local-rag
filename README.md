# Pilzys Headspace — Multi-Model RAG with LM Studio

A fully local Retrieval-Augmented Generation system that uses **multiple LLMs simultaneously** via [LM Studio](https://lmstudio.ai).

Inspired by: [RAG - Use multiple local LLM at once with LMStudio](https://www.youtube.com/watch?v=OIhf0wbT-FU)

## How It Works

The system uses two models in a single pipeline — the core idea from the video:

1. **Embedding Model** (e.g., `nomic-embed-text`) — converts your documents and queries into vector representations
2. **Chat Model** (e.g., `qwen3-coder-30b`) — generates answers from the retrieved context

```
Documents → Chunk → Embed (Model 1) → Store in ChromaDB
                                            ↓
Question → Embed (Model 1) → Retrieve Top-K → Generate Answer (Model 2)
```

## Prerequisites

- **LM Studio** running with the local server enabled (default port 1234)
- **Python 3.10+**
- An **embedding model** loaded in LM Studio (e.g., `text-embedding-nomic-embed-text-v1.5`)
- A **chat model** loaded in LM Studio (e.g., `qwen/qwen3-coder-30b`)

### Download an Embedding Model

In LM Studio, search for and download one of these embedding models:
- `nomic-ai/nomic-embed-text-v1.5-GGUF` (recommended, small & fast)
- `BAAI/bge-small-en-v1.5-gguf`

> **Tip**: Enable "Just-in-Time Model Loading" in LM Studio's Developer tab so models load automatically when requested.

## Setup

```powershell
cd local-rag
pip install -r requirements.txt
```

## Configuration

Edit `config.yaml` to match your setup:

```yaml
models:
  embedding: "text-embedding-nomic-embed-text-v1.5"  # your embedding model
  chat: "qwen/qwen3-coder-30b"                       # your chat model
```

## Usage

### Ingest Documents

```powershell
# Ingest a directory of documents
python cli.py ingest ./my-documents

# Ingest a single file
python cli.py ingest report.pdf

# Ingest without recursing into subdirectories
python cli.py ingest ./docs --no-recursive
```

Supported formats: `.txt`, `.md`, `.pdf`, `.csv`, `.log`, `.rst`

### Ask Questions

```powershell
# Single question
python cli.py query "What are the main findings in the report?"

# Without source attribution
python cli.py query "Summarize the key points" --no-sources
```

### Interactive Chat

```powershell
python cli.py chat
```

### Check Status

```powershell
python cli.py status
```

Shows: loaded models, document count, connection info.

### Clear Knowledge Base

```powershell
python cli.py clear        # with confirmation
python cli.py clear -y     # skip confirmation
```

## Using Different Models

The power of this system is using **different models for different tasks**. Edit `config.yaml`:

```yaml
models:
  # Fast, small model for embeddings
  embedding: "text-embedding-nomic-embed-text-v1.5"

  # Large, capable model for generation
  chat: "meta/llama-3.3-70b"
```

You can swap models without re-ingesting documents (as long as you keep the same embedding model).

## Project Structure

```
local-rag/
├── cli.py           # Command-line interface
├── rag.py           # Core RAG engine
├── config.yaml      # Configuration
├── requirements.txt # Python dependencies
├── chroma_db/       # Persistent vector store (created on first run)
└── README.md
```

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Connection refused | Start LM Studio's local server (Developer tab → Start Server) |
| Model not found | Download the model in LM Studio, or enable JIT loading |
| Empty answers | Ingest documents first with `python cli.py ingest` |
| Bad embeddings | Make sure you're using a dedicated embedding model, not an LLM |
