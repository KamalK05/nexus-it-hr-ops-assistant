"""ChromaDB cosine + BM25 hybrid retrieval over local company policy and runbook documents."""

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from rank_bm25 import BM25Okapi

from src.config.config import settings
from src.logging.logger import get_logger

logger = get_logger("it_ops.kb_ingestion", settings.log_dir, settings.log_level)

COLLECTION_NAME = "company_policies_kb"


class DeterministicHashEmbeddings(Embeddings):
    """Deterministic local vector embedding fallback when ``OPENAI_API_KEY`` is unset."""

    def __init__(self, dim: int = 128):
        """Deterministic Hash Embeddings Constructor.

        Role: Deterministic Hash Embeddings Constructor
        Workflow:
            - Initializes the vector dimension (`128`) for local offline hash embeddings when `OPENAI_API_KEY` is unavailable.
        """
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        """Feature-Hashing Vectorizer.

        Role: Feature-Hashing Vectorizer
        Workflow:
            - Projects alphanumeric tokens into an L2-normalized dense vector via SHA-256 signed hashing so ChromaDB cosine similarity works even without external API keys.
        """
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dim
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Batch Document Embedding Adapter.

        Role: Batch Document Embedding Adapter
        Workflow:
            - Implements LangChain's `Embeddings.embed_documents` interface over `_embed`.
        """
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        """Query Embedding Adapter.

        Role: Query Embedding Adapter
        Workflow:
            - Implements LangChain's `Embeddings.embed_query` interface over `_embed`.
        """
        return self._embed(text)


def get_embedding_function() -> Embeddings:
    """Returns OpenAI embeddings if configured, else deterministic local hash embeddings.

    Role: Embedding Provider Selector
    Workflow:
        - Uses `OpenAIEmbeddings` (`text-embedding-3-small`) when configured, automatically falling back to `DeterministicHashEmbeddings` for offline/test resilience.
    """
    if settings.openai_api_key and settings.openai_api_key != "your_openai_api_key_here":
        return OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            api_key=settings.openai_api_key,
        )
    logger.warning("Using DeterministicHashEmbeddings fallback because OPENAI_API_KEY is unset.")
    return DeterministicHashEmbeddings()


def build_local_doc_path(file_path: Path, section: str = "") -> str:
    """Returns the local filesystem path for a knowledge base document (no external URLs).

    Role: Local Knowledge Base Anchor Path Builder
    Workflow:
        - Builds verifiable local file paths with section anchors (`.../vpn_network_troubleshooting.md#quick-fixes`) so citations never hallucinate external URLs.
    """
    resolved = str(file_path.resolve())
    if section:
        anchor = re.sub(r"[^a-z0-9]+", "-", section.lower()).strip("-")
        return f"{resolved}#{anchor}" if anchor else resolved
    return resolved


def _chunk_markdown_document(file_path: Path) -> list[Document]:
    """Splits a Markdown file into section-level chunks annotated with local file path metadata.

    Role: Markdown Header-Aware Chunker
    Workflow:
        - Splits each policy/runbook Markdown file at `## ` section boundaries and attaches `source_file`, `local_path`, `topic`, `section`, and `chunk_id` metadata.
    """
    raw_text = file_path.read_text(encoding="utf-8").strip()
    doc_topic = file_path.stem.replace("_", " ").title()
    sections = re.split(r"(?=^##\s+)", raw_text, flags=re.MULTILINE)
    chunks: list[Document] = []

    for idx, section in enumerate(sections):
        cleaned = section.strip()
        if not cleaned:
            continue
        first_line = cleaned.splitlines()[0].lstrip("#").strip()
        local_path = build_local_doc_path(file_path, first_line)
        chunks.append(
            Document(
                page_content=cleaned,
                metadata={
                    "source_file": file_path.name,
                    "local_path": local_path,
                    "topic": doc_topic,
                    "section": first_line[:120],
                    "chunk_index": idx,
                    "chunk_id": f"{file_path.stem}::chunk_{idx}",
                },
            )
        )
    return chunks


def load_kb_documents(docs_dir: Path = settings.kb_docs_dir) -> list[Document]:
    """Loads and chunks all ``*.md`` files from ``docs_dir``.

    Role: Knowledge Base Directory Loader
    Workflow:
        - Iterates over all `*.md` files in `data/kb_docs/` and aggregates their section-level LangChain `Document` chunks.
    """
    if not docs_dir.exists():
        logger.warning("KB docs directory does not exist", extra={"error": str(docs_dir)})
        return []
    docs: list[Document] = []
    for md_file in sorted(docs_dir.glob("*.md")):
        docs.extend(_chunk_markdown_document(md_file))
    return docs


MANIFEST_FILENAME = ".kb_manifest.json"


def _compute_docs_hash(docs_dir: Path) -> str:
    """Computes a deterministic SHA-256 hash across all sorted *.md filenames and raw contents."""
    if not docs_dir.exists():
        return ""
    hasher = hashlib.sha256()
    for md_file in sorted(docs_dir.glob("*.md")):
        hasher.update(md_file.name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(md_file.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def ingest_knowledge_base(
    docs_dir: Path = settings.kb_docs_dir,
    chroma_path: Path = settings.chroma_path,
    force_rebuild: bool = False,
    embedding_fn: Embeddings | None = None,
) -> dict[str, Any]:
    """Indexes Markdown policy chunks into persistent ChromaDB with cosine distance.

    Role: Idempotent ChromaDB Vector Indexer (Hash-Checked)
    Workflow:
        - Computes a SHA-256 manifest hash over all `*.md` files in `data/kb_docs/`.
        - Rebuilds the persistent `company_policies_kb` collection whenever files are
          added, removed, or edited in-place, or when `force_rebuild=True`.
    """
    chroma_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_path))
    embeddings = embedding_fn or get_embedding_function()

    current_hash = _compute_docs_hash(docs_dir)
    manifest_path = chroma_path / MANIFEST_FILENAME
    previous_hash = ""
    if manifest_path.exists():
        try:
            previous_hash = json.loads(manifest_path.read_text(encoding="utf-8")).get("docs_hash", "")
        except Exception:
            previous_hash = ""

    documents = load_kb_documents(docs_dir)
    if not documents:
        return {"status": "empty_source", "chunks_indexed": 0}

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    existing_count = collection.count()

    hash_changed = current_hash != previous_hash
    needs_rebuild = force_rebuild or hash_changed or existing_count != len(documents)

    if not needs_rebuild:
        return {"status": "already_ingested", "chunks_indexed": existing_count}

    # Drop and recreate collection so stale chunks from deleted/shortened files are removed
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    vectorstore = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )
    ids = [doc.metadata["chunk_id"] for doc in documents]
    vectorstore.add_documents(documents=documents, ids=ids)

    manifest_path.write_text(
        json.dumps(
            {
                "docs_hash": current_hash,
                "chunks_indexed": len(documents),
                "source_files": sorted(f.name for f in docs_dir.glob("*.md")),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    reason = "force_rebuild" if force_rebuild else ("hash_changed" if hash_changed else "count_mismatch")
    logger.info(
        f"Ingested {len(documents)} policy chunks into ChromaDB (cosine space, reason={reason})",
        extra={"tool": "kb_ingestion"},
    )
    return {"status": "ingested", "chunks_indexed": len(documents), "reason": reason}


def _tokenize(text: str) -> list[str]:
    """Tokenizes text into lowercase alphanumeric terms for BM25.

    Role: Lexical Tokenizer for BM25
    Workflow:
        - Extracts lowercase alphanumeric terms so exact acronyms (`VPN`, `MFA`, `SSO`, `PTO`) match reliably in BM25 lexical scoring.
    """
    return re.findall(r"[a-z0-9]+", text.lower())


_BM25_CACHE: dict[str, tuple[tuple[tuple[str, float], ...], list[Document], BM25Okapi]] = {}


def _get_cached_bm25(docs_dir: Path) -> tuple[list[Document], BM25Okapi | None]:
    """Returns cached ``(documents, BM25Okapi)`` invalidated automatically when Markdown files change.

    Role: Mtime-Invalidated BM25 Index Cache
    Workflow:
        - Caches the tokenized corpus and `BM25Okapi` index in memory, automatically rebuilding only when Markdown files in `data/kb_docs/` are added or modified.
    """
    if not docs_dir.exists():
        return [], None
    md_files = sorted(docs_dir.glob("*.md"))
    signature = tuple((f.name, f.stat().st_mtime) for f in md_files)
    cache_key = str(docs_dir.resolve())
    cached = _BM25_CACHE.get(cache_key)
    if cached and cached[0] == signature:
        return cached[1], cached[2]
    all_docs = load_kb_documents(docs_dir)
    if not all_docs:
        return [], None
    tokenized_corpus = [_tokenize(d.page_content) for d in all_docs]
    bm25 = BM25Okapi(tokenized_corpus)
    _BM25_CACHE[cache_key] = (signature, all_docs, bm25)
    return all_docs, bm25


def hybrid_kb_search(
    query: str,
    top_k: int = 4,
    alpha: float = 0.6,
    docs_dir: Path = settings.kb_docs_dir,
    chroma_path: Path = settings.chroma_path,
    embedding_fn: Embeddings | None = None,
) -> list[dict[str, Any]]:
    """Combines ChromaDB cosine similarity and BM25 lexical scoring with local file paths.

    Role: Hybrid Semantic (Cosine) + Lexical (BM25) Retriever
    Workflow:
        - Fuses normalized ChromaDB cosine similarity (`alpha = 0.6`) with normalized BM25 keyword scores (`1 - alpha = 0.4`) to rank top-k policy and runbook sections.
    """
    ingest_knowledge_base(docs_dir=docs_dir, chroma_path=chroma_path, force_rebuild=False, embedding_fn=embedding_fn)

    all_docs, bm25 = _get_cached_bm25(docs_dir)
    if not all_docs or bm25 is None:
        return []
    raw_bm25_scores = bm25.get_scores(_tokenize(query))
    max_bm25 = max(raw_bm25_scores) if len(raw_bm25_scores) > 0 else 0.0

    bm25_map: dict[str, float] = {}
    doc_map: dict[str, Document] = {}
    for doc, score in zip(all_docs, raw_bm25_scores):
        cid = doc.metadata["chunk_id"]
        doc_map[cid] = doc
        bm25_map[cid] = (float(score) / float(max_bm25)) if max_bm25 > 0 else 0.0

    client = chromadb.PersistentClient(path=str(chroma_path))
    embeddings = embedding_fn or get_embedding_function()
    vectorstore = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )
    k_fetch = min(max(top_k * 2, 6), len(all_docs))
    vec_results = vectorstore.similarity_search_with_score(query, k=k_fetch)

    cosine_map: dict[str, float] = {}
    for doc, distance in vec_results:
        cid = doc.metadata.get("chunk_id") or f"{doc.metadata.get('source_file')}::chunk_{doc.metadata.get('chunk_index', 0)}"
        cosine_sim = max(0.0, min(1.0, 1.0 - float(distance)))
        cosine_map[cid] = cosine_sim
        if cid not in doc_map:
            doc_map[cid] = doc

    candidate_ids = set(bm25_map.keys()) | set(cosine_map.keys())
    ranked: list[dict[str, Any]] = []
    for cid in candidate_ids:
        c_score = cosine_map.get(cid, 0.0)
        b_score = bm25_map.get(cid, 0.0)
        hybrid_score = round(alpha * c_score + (1.0 - alpha) * b_score, 4)
        if hybrid_score <= 0.0:
            continue
        doc = doc_map[cid]
        source_file = doc.metadata.get("source_file", "")
        section = doc.metadata.get("section", "")
        local_path = doc.metadata.get("local_path") or build_local_doc_path(docs_dir / source_file, section)
        ranked.append(
            {
                "chunk_id": cid,
                "topic": doc.metadata.get("topic", "General"),
                "section": section,
                "source_file": source_file,
                "local_path": local_path,
                "hybrid_score": hybrid_score,
                "cosine_similarity": round(c_score, 4),
                "bm25_score": round(b_score, 4),
                "content": doc.page_content,
            }
        )

    ranked.sort(key=lambda item: item["hybrid_score"], reverse=True)
    return ranked[:top_k]
