"""
Multi-Model Local RAG Engine for LM Studio

Uses multiple local LLMs simultaneously:
  - Embedding model: converts documents & queries into vectors
  - Chat model: generates answers from retrieved context

Based on: https://www.youtube.com/watch?v=OIhf0wbT-FU
"""

from __future__ import annotations

import os
import hashlib
from pathlib import Path
from typing import Optional

import yaml
import chromadb
from openai import OpenAI


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    config_file = Path(config_path)
    if not config_file.exists():
        # Try relative to this script's directory
        config_file = Path(__file__).parent / config_path
    with open(config_file, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class LMStudioRAG:
    """
    RAG system powered by multiple local LLMs via LM Studio.

    Architecture (mirrors the video's approach):
      1. Documents → chunk → embed (embedding model) → store in ChromaDB
      2. Query → embed (embedding model) → retrieve top-k chunks → generate (chat model)
    """

    def __init__(self, config_path: str = "config.yaml"):
        self.config = load_config(config_path)

        # OpenAI client pointed at LM Studio's local server
        self.client = OpenAI(
            base_url=self.config["lmstudio"]["base_url"],
            api_key=self.config["lmstudio"]["api_key"],
        )

        # Model identifiers — the key idea from the video:
        # different models for different tasks, all served by LM Studio
        self.embedding_model = self.config["models"]["embedding"]
        self.chat_model = self.config["models"]["chat"]

        # Chunking config
        chunk_cfg = self.config["chunking"]
        self.chunk_size = chunk_cfg["chunk_size"]
        self.chunk_overlap = chunk_cfg["chunk_overlap"]

        # Retrieval config
        ret_cfg = self.config["retrieval"]
        self.top_k = ret_cfg["top_k"]
        self.collection_name = ret_cfg["collection_name"]

        # Generation config
        gen_cfg = self.config["generation"]
        self.temperature = gen_cfg["temperature"]
        self.max_tokens = gen_cfg["max_tokens"]
        self.system_prompt = gen_cfg["system_prompt"].strip()

        # Initialize ChromaDB with persistent storage
        persist_dir = self.config["storage"]["persist_dir"]
        if not os.path.isabs(persist_dir):
            persist_dir = str(Path(__file__).parent / persist_dir)
        self.chroma_client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ── Document Loading ─────────────────────────────────────────────

    def _load_file(self, file_path: Path) -> str:
        """Load text content from a file. Supports .txt, .md, and .pdf."""
        suffix = file_path.suffix.lower()

        if suffix in (".txt", ".md", ".markdown", ".rst", ".csv", ".log"):
            return file_path.read_text(encoding="utf-8", errors="replace")

        elif suffix == ".pdf":
            return self._load_pdf(file_path)

        else:
            # Try reading as plain text
            try:
                return file_path.read_text(encoding="utf-8", errors="replace")
            except Exception:
                print(f"  [skip] Cannot read: {file_path}")
                return ""

    def _load_pdf(self, file_path: Path) -> str:
        """Extract text from PDF using PyMuPDF."""
        try:
            import fitz  # PyMuPDF
        except ImportError:
            print("  [warn] pymupdf not installed. Run: pip install pymupdf")
            return ""

        text_parts = []
        with fitz.open(str(file_path)) as doc:
            for page in doc:
                text_parts.append(page.get_text())
        return "\n".join(text_parts)

    # ── Chunking ─────────────────────────────────────────────────────

    def _chunk_text(self, text: str) -> list[str]:
        """
        Split text into overlapping chunks.
        Uses approximate character-based chunking (chars ≈ tokens * 4).
        """
        char_size = self.chunk_size * 4
        char_overlap = self.chunk_overlap * 4
        step = max(char_size - char_overlap, 1)

        chunks = []
        for start in range(0, len(text), step):
            chunk = text[start : start + char_size].strip()
            if chunk:
                chunks.append(chunk)
            if start + char_size >= len(text):
                break
        return chunks

    # ── Embedding ────────────────────────────────────────────────────

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings using LM Studio's embedding model.
        This is the first model in the multi-model pipeline.
        """
        # Process in batches to avoid overwhelming the server
        batch_size = 32
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            # Clean newlines as recommended by OpenAI/LM Studio docs
            batch = [t.replace("\n", " ") for t in batch]

            response = self.client.embeddings.create(
                input=batch,
                model=self.embedding_model,
            )
            all_embeddings.extend([item.embedding for item in response.data])

        return all_embeddings

    # ── Ingestion ────────────────────────────────────────────────────

    def ingest(self, path: str, recursive: bool = True) -> dict:
        """
        Ingest documents from a file or directory into the vector store.

        Returns dict with ingestion stats.
        """
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {path}")

        files = []
        if target.is_file():
            files = [target]
        elif target.is_dir():
            if recursive:
                files = [f for f in target.rglob("*") if f.is_file()]
            else:
                files = [f for f in target.iterdir() if f.is_file()]

        stats = {"files_processed": 0, "chunks_added": 0, "files_skipped": 0}

        for file_path in files:
            print(f"  Processing: {file_path.name}")
            text = self._load_file(file_path)
            if not text.strip():
                stats["files_skipped"] += 1
                continue

            chunks = self._chunk_text(text)
            if not chunks:
                stats["files_skipped"] += 1
                continue

            # Generate unique IDs based on content hash
            ids = []
            for i, chunk in enumerate(chunks):
                content_hash = hashlib.md5(
                    f"{file_path}:{i}:{chunk[:100]}".encode()
                ).hexdigest()
                ids.append(content_hash)

            # Embed all chunks using the EMBEDDING model
            print(f"    Embedding {len(chunks)} chunks via [{self.embedding_model}]...")
            embeddings = self._embed(chunks)

            # Store in ChromaDB
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=chunks,
                metadatas=[
                    {
                        "source": str(file_path),
                        "filename": file_path.name,
                        "chunk_index": i,
                    }
                    for i in range(len(chunks))
                ],
            )

            stats["files_processed"] += 1
            stats["chunks_added"] += len(chunks)
            print(f"    Added {len(chunks)} chunks from {file_path.name}")

        return stats

    # ── Retrieval ────────────────────────────────────────────────────

    def _retrieve(self, query: str) -> list[dict]:
        """
        Retrieve the most relevant chunks for a query.
        Embeds the query using the EMBEDDING model, then searches ChromaDB.
        """
        query_embedding = self._embed([query])[0]

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=self.top_k,
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        if results["documents"] and results["documents"][0]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                chunks.append(
                    {
                        "text": doc,
                        "source": meta.get("filename", "unknown"),
                        "distance": dist,
                    }
                )
        return chunks

    # ── Generation ───────────────────────────────────────────────────

    def query(self, question: str, show_sources: bool = True) -> str:
        """
        Full RAG pipeline:
          1. Embed question (embedding model)
          2. Retrieve relevant chunks from ChromaDB
          3. Generate answer (chat model)

        This demonstrates the multi-model approach from the video —
        two different models working together in one pipeline.
        """
        if self.collection.count() == 0:
            return "No documents ingested yet. Use 'ingest' to add documents first."

        # Step 1 & 2: Retrieve relevant context
        print(f"  Retrieving context via [{self.embedding_model}]...")
        chunks = self._retrieve(question)

        if not chunks:
            return "No relevant context found for your question."

        # Build context string from retrieved chunks
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(
                f"[Source: {chunk['source']}]\n{chunk['text']}"
            )
        context = "\n\n---\n\n".join(context_parts)

        # Step 3: Generate answer using the CHAT model
        user_message = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Answer based on the context above:"
        )

        print(f"  Generating answer via [{self.chat_model}]...")
        response = self.client.chat.completions.create(
            model=self.chat_model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        answer = response.choices[0].message.content

        if show_sources:
            sources = set(c["source"] for c in chunks)
            answer += f"\n\n📄 Sources: {', '.join(sources)}"

        return answer

    # ── Status ───────────────────────────────────────────────────────

    def status(self) -> dict:
        """Get status of the RAG system and LM Studio models."""
        info = {
            "collection": self.collection_name,
            "documents_stored": self.collection.count(),
            "embedding_model": self.embedding_model,
            "chat_model": self.chat_model,
            "lmstudio_url": self.config["lmstudio"]["base_url"],
        }

        # Try to list loaded models from LM Studio
        try:
            models = self.client.models.list()
            info["available_models"] = [m.id for m in models.data]
        except Exception as e:
            info["available_models"] = f"Error connecting: {e}"

        return info

    def clear(self) -> None:
        """Clear all documents from the vector store."""
        self.chroma_client.delete_collection(self.collection_name)
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        print(f"Cleared collection '{self.collection_name}'.")
