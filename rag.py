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


class ModelRouter:
    """
    Analyzes queries to route them to the best available expert model.
    """
    def __init__(self, client: OpenAI, config: dict):
        self.client = client
        self.config = config
        self.router_model = config["routing"].get("router_model", "qwen2.5-7b-instruct")
        self.experts = config["models"].get("experts", {})
        self.default_model = config["routing"].get("default_model", "qwen2.5-7b-instruct")

    def route(self, query: str) -> str:
        """
        Determine the intent of the query and return the model ID to use.
        """
        if not self.experts:
            return self.default_model

        query_lower = query.lower()
        
        # 1. Vision Check
        if any(kw in query_lower for kw in ["image", "pdf", "screenshot", "vision", "see", "look at", "scan"]):
            return self.experts.get("vision", self.default_model)
            
        # 2. Architecture / Design Check
        if any(kw in query_lower for kw in ["architecture", "react", "typescript", "backend", "design", "structure"]):
            return self.experts.get("architecture", self.default_model)

        # 3. Heavy Coding / CAD Check
        if any(kw in query_lower for kw in ["algorithm", "cad", "complex", "performance", "math", "parsing"]):
            return self.experts.get("coding_heavy", self.default_model)

        # 4. Use LLM Router for fine-grained selection
        try:
            categories = list(self.experts.keys())
            # Qwen Coder Next is smart; ask it to analyze and route
            prompt = (
                f"You are the Root Dispatcher. Analyze the user's request and branch it to the most capable expert model.\n"
                f"Available Experts:\n"
                f"- vision: For screenshots, images, PDFs, visual analysis.\n"
                f"- architecture: For high-level system design, backend structure, React/TS patterns.\n"
                f"- coding_heavy: For complex algorithms, math, CAD parsing, optimization.\n"
                f"- reasoning: For logical workflows, step-by-step deduction.\n"
                f"- fast_iteration: For simple changes, refactoring, summarization.\n"
                f"- deep_reasoning: For multi-module integration, system planning.\n"
                f"- utility: For formatting, schema generation, cleanup.\n\n"
                f"User Query: \"{query}\"\n\n"
                f"Instructions: Return ONLY the category name (e.g., 'vision' or 'coding_heavy')."
            )
            response = self.client.chat.completions.create(
                model=self.router_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,
                temperature=0.0
            )
            category = response.choices[0].message.content.strip().lower()
            
            # Clean up response (sometimes models add punctuation)
            import re
            clean_category = re.sub(r'[^a-z_]', '', category)
            
            for key in self.experts:
                if key == clean_category or key in category:
                    return self.experts[key]
            
            return self.default_model
        except Exception as e:
            print(f"  [Router Error] Fallback: {e}")
            return self.default_model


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
        
        # Initialize Router if enabled
        self.router = None
        if self.config.get("routing", {}).get("enabled", False):
            self.router = ModelRouter(self.client, self.config)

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

    def _retrieve(self, query: str, source_filter: Optional[str] = None) -> list[dict]:
        """
        Retrieve the most relevant chunks for a query.
        Embeds the query using the EMBEDDING model, then searches ChromaDB.
        If source_filter is provided, only chunks from that source directory are returned.
        """
        query_embedding = self._embed([query])[0]

        query_kwargs = dict(
            query_embeddings=[query_embedding],
            n_results=self.top_k,
            include=["documents", "metadatas", "distances"],
        )

        if source_filter:
            # Filter chunks whose 'source' metadata starts with the given directory path
            normalised = source_filter.replace("\\", "/")
            query_kwargs["where"] = {"source": {"$contains": normalised}}

        results = self.collection.query(**query_kwargs)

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

    def query(self, question: str, show_sources: bool = True, model_override: str = None, source_filter: str = None) -> dict:
        """
        Full RAG pipeline:
          1. Router determines best model (if enabled)
          2. Embed question (embedding model)
          3. Retrieve relevant chunks from ChromaDB
          4. Generate answer (routed expert model)
        
        Returns a dict with 'answer', 'sources', and 'model_used'.
        """
        if self.collection.count() == 0:
            return {"answer": "No documents ingested yet. Use 'ingest' to add documents first.", "sources": [], "model_used": "none"}

        # Step 0: Route to the best model
        selected_model = model_override
        if not selected_model:
            if self.router:
                print(f"  Routing query via [{self.router.router_model}]...")
                selected_model = self.router.route(question)
                print(f"  → Routed to: {selected_model}")
            else:
                selected_model = self.chat_model

        # Step 1 & 2: Retrieve relevant context
        if source_filter:
            print(f"  Retrieving context via [{self.embedding_model}] (filtered to: {source_filter})...")
        else:
            print(f"  Retrieving context via [{self.embedding_model}]...")
        chunks = self._retrieve(question, source_filter=source_filter)

        if not chunks:
            return {"answer": "No relevant context found for your question.", "sources": [], "model_used": selected_model}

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

        print(f"  Generating answer via [{selected_model}]...")
        try:
            response = self.client.chat.completions.create(
                model=selected_model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_message},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            answer = response.choices[0].message.content
        except Exception as e:
            answer = f"Error generating answer with model '{selected_model}': {e}"

        sources = list(set(c["source"] for c in chunks))
        
        if show_sources:
            answer += f"\n\n📄 Sources: {', '.join(sources)}"

        return {
            "answer": answer,
            "sources": sources,
            "model_used": selected_model
        }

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

    def generate_and_test_skill(self, requirement: str) -> dict:
        """
        Uses Qwen Coder Next to:
        1. Design a skill (System Prompt, Expert Selection)
        2. Generate a 'Learning' test case
        3. Execute the test to verify model compatibility
        """
        print(f"  [Skill Builder] Analyzing requirement: {requirement}")
        
        # 1. Design Phase
        design_prompt = (
            f"You are the Skill Architect. Create a specialized RAG skill for this requirement: \"{requirement}\"\n\n"
            f"Available Experts: {', '.join(self.router.experts.keys())}\n\n"
            "Return a JSON object exactly like this:\n"
            "{\n"
            "  \"name\": \"Short Skill Name\",\n"
            "  \"description\": \"Detailed description\",\n"
            "  \"system_prompt\": \"The full expert system prompt\",\n"
            "  \"preferred_model\": \"expert_category_name\",\n"
            "  \"test_query\": \"A sample question to test this skill\"\n"
            "}"
        )
        
        try:
            response = self.client.chat.completions.create(
                model=self.router.router_model,
                messages=[{"role": "user", "content": design_prompt}],
                temperature=0.2
            )
            import json
            import re as _re
            raw = response.choices[0].message.content
            # Extract JSON from response (model may wrap it in markdown fences)
            json_match = _re.search(r'\{[\s\S]*\}', raw)
            if not json_match:
                return {"error": "Model did not return valid JSON in skill design."}
            skill_design = json.loads(json_match.group())
            
            # 2. Learning/Test Phase
            test_query = skill_design.get("test_query", "Test")
            print(f"  [Skill Builder] Learning/Testing skill with query: {test_query}")
            
            # Temporary override for test
            orig_prompt = self.system_prompt
            self.system_prompt = skill_design["system_prompt"]
            expert_model = self.router.experts.get(skill_design["preferred_model"], self.chat_model)
            
            test_result = self.query(test_query, model_override=expert_model)
            self.system_prompt = orig_prompt # Restore
            
            skill_design["test_result"] = test_result["answer"]

            # Verify the test produced a real answer, not an error response.
            # Only fail on actual system/API errors, not on the word "Error"
            # appearing in educational content (e.g. "Error handling").
            answer = test_result["answer"]
            error_indicators = [
                "Error generating answer with model",
                "Error connecting",
                "No documents ingested yet",
                "No relevant context found",
            ]
            failed_reason = None
            for indicator in error_indicators:
                if indicator in answer:
                    failed_reason = indicator
                    break

            skill_design["verified"] = failed_reason is None
            if failed_reason:
                skill_design["error"] = f"Test query failed: {failed_reason}"
            
            return skill_design
            
        except Exception as e:
            print(f"  [Skill Builder] Error: {e}")
            return {"error": str(e)}
