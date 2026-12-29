"""Session-scoped indexing and hybrid document retrieval."""
from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import datetime
from math import isfinite
from pathlib import Path
from threading import Lock
from time import monotonic

from cachetools import TTLCache
from fastapi import HTTPException
from structlog import get_logger

from app.config.config import Settings
from app.utils.custom_logger import LOGGER_NAME
from app.ai_module.document_ingestion import (
    Embedder,
    HuggingFaceCreditsUnavailable,
    LOCAL_EMBEDDING_MODEL,
    LocalHuggingFaceEmbeddings,
    ParsedDocument,
    chunk_pages,
    parse_bytes,
)
from app.ai_module.lexical_index import (
    LexicalIndex,
    expand_query_text,
    reciprocal_rank_fusion,
)
from app.ai_module.reranking import create_reranker
from app.services.session_storage import IndexedDocument, SessionManifest, SessionStorage

logger = get_logger(LOGGER_NAME)
LOCAL_EMBEDDING_PROFILE = f"huggingface-local-fastembed:{LOCAL_EMBEDDING_MODEL}"

class IndexService:
    """Owns knowledge-base indexes, source preview, and ranked retrieval."""
    def __init__(self, warehouse: SessionStorage, embedder: Embedder, settings: Settings):
        """Initializes IndexService and stores its dependencies, settings, and runtime state."""
        self.warehouse = warehouse
        self.embedder = embedder
        self.local_embedder = LocalHuggingFaceEmbeddings()
        self.settings = settings
        self._chroma = None
        self._client_lock = Lock()
        self._search_cache = TTLCache(maxsize=128, ttl=300)
        self._search_cache_lock = Lock()
        self.reranker = create_reranker(settings)
        self._retry_reranker_at = 0.0

    def _check_index(self, manifest: SessionManifest) -> str:
        """Checks stored index backend and embedding profile against current settings."""
        provider = self.settings.embedding_provider
        if provider in ("fastembed", "huggingface"):
            profile = LOCAL_EMBEDDING_PROFILE
        else:
            profile = f"google:{self.settings.google_embedding_model}"
        if manifest["documents"] and manifest.get("vector_backend") != "chroma":
            raise HTTPException(409, "This session uses an old index. Load the documents in a new session.")
        stored_profile = manifest.get("embedding_profile")
        if stored_profile not in (None, profile):
            raise HTTPException(409, "Embedding model changed. Load the documents in a new session.")
        return profile

    def _embedder_for(self, profile: str) -> Embedder:
        """Selects the embedder required by the index profile."""
        if profile == LOCAL_EMBEDDING_PROFILE:
            return self.embedder
        return self.embedder

    def _save_parsed_document(
        self, manifest: SessionManifest, document: ParsedDocument, digest: str, chunks: list[dict]
    ) -> None:
        """Saves parsed document."""
        session_folder = self.warehouse.path(manifest["session_id"]) / "parsed"
        name = self._parsed_filename(document.filename, digest)
        self.warehouse.write_json(session_folder / name, {
            "session_id": manifest["session_id"],
            "filename": document.filename,
            "sha256": digest,
            "chunk_size_chars": self.settings.chunk_size,
            "chunk_overlap_chars": self.settings.chunk_overlap,
            "page_count": len(document.pages),
            "chunk_count": len(chunks),
            "pages": [asdict(page) for page in document.pages],
            "chunks": chunks,
        })

    @staticmethod
    def _parsed_filename(filename: str, digest: str) -> str:
        return f"{Path(filename).stem[:48]}_{digest[:16]}.json"

    def _indexed_chunks(self, manifest: SessionManifest, document: IndexedDocument) -> list[dict]:
        """Read original chunks for backfill, with Chroma as a source for older indexes."""
        sid, digest = manifest["session_id"], document["sha256"]
        name = self._parsed_filename(document["name"], digest)
        for directory in (self.warehouse.path(sid) / "parsed", self._legacy_parsed_folder(manifest)):
            path = directory / name
            if directory.is_symlink() or path.is_symlink():
                continue
            try:
                stored = self.warehouse.read_json(path, fallback={})
            except (OSError, ValueError):
                continue
            if not isinstance(stored, dict) or stored.get("session_id") != sid or stored.get("sha256") != digest:
                continue
            chunks = stored.get("chunks")
            if isinstance(chunks, list) and len(chunks) == document["chunks"] and all(
                isinstance(chunk, dict) and isinstance(chunk.get("text"), str)
                and isinstance(chunk.get("page"), int) and isinstance(chunk.get("chunk_id"), str)
                and chunk["chunk_id"].startswith(f"{digest}:") for chunk in chunks
            ):
                return chunks

        from chromadb.errors import NotFoundError

        try:
            collection = self._client().get_collection(self._collection_name(sid), embedding_function=None)
            result = collection.get(
                where={"sha256": digest}, limit=document["chunks"], include=["documents", "metadatas"],
            )
        except NotFoundError:
            return []
        return [
            {"chunk_id": chunk_id, "page": metadata["page"], "text": text}
            for chunk_id, metadata, text in zip(result["ids"], result["metadatas"], result["documents"])
        ]

    def _sync_lexical(self, manifest: SessionManifest) -> LexicalIndex:
        index = LexicalIndex(self.warehouse.path(manifest["session_id"]))
        try:
            index.sync(manifest["documents"], lambda document: self._indexed_chunks(manifest, document))
        except (sqlite3.Error, OSError, ValueError) as error:
            logger.error(
                "lexical_index_sync_failed", message="Could not synchronize keyword search for this knowledge base.",
                error_type=type(error).__name__,
            )
            raise HTTPException(503, "The keyword search index is unavailable. Please try again.") from error
        return index

    def _client(self):
        """Creates and caches the persistent Chroma client."""
        with self._client_lock:
            if self._chroma is None:
                import chromadb

                self._chroma = chromadb.PersistentClient(path=str(self.settings.storage_root / "chroma"))
        return self._chroma

    @staticmethod
    def _collection_name(sid: str) -> str:
        """Builds the Chroma collection name for one session."""
        return f"session-{sid}"

    def has_saved_index(self, sid: str, manifest: SessionManifest) -> bool:
        """Checks that each registered document has its expected Chroma vectors."""
        from chromadb.errors import NotFoundError

        if not manifest["documents"]:
            return False
        with self.warehouse.index_locks.hold(sid):
            try:
                if self.warehouse.owned(sid, manifest["owner"]) != manifest:
                    return False
                self._check_index(manifest)
                collection = self._client().get_collection(self._collection_name(sid), embedding_function=None)
                for document in manifest["documents"]:
                    ids = collection.get(
                        where={"sha256": document["sha256"]}, limit=document["chunks"], include=[],
                    )["ids"]
                    if len(ids) != document["chunks"]:
                        return False
                return True
            except (HTTPException, NotFoundError):
                return False

    def delete_session(self, sid: str, owner: str) -> None:
        """Deletes session."""
        with self.warehouse.index_locks.hold(sid):
            from chromadb.errors import NotFoundError

            manifest = self.warehouse.owned(sid, owner)
            self._invalidate_search_cache(sid, owner)
            try:
                self._client().delete_collection(self._collection_name(sid))
            except NotFoundError:
                pass
            self._delete_legacy_parsed(manifest)
            self.warehouse.delete(sid, owner)

    def delete_document(self, sid: str, owner: str, document_hash: str) -> None:
        """Removes one document's vectors and stored files, then updates its manifest."""
        with self.warehouse.index_locks.hold(sid):
            from chromadb.errors import NotFoundError

            manifest = self.warehouse.owned(sid, owner)
            document = next(
                (item for item in manifest["documents"] if item["sha256"] == document_hash),
                None,
            )
            if document is None:
                raise HTTPException(status_code=404, detail="Document not found")

            self._invalidate_search_cache(sid, owner)
            remaining = [item for item in manifest["documents"] if item["sha256"] != document_hash]
            self._sync_lexical({**manifest, "documents": remaining})
            try:
                collection = self._client().get_collection(
                    self._collection_name(sid), embedding_function=None,
                )
                collection.delete(where={"sha256": document_hash})
            except NotFoundError:
                pass

            source = self.warehouse.path(sid) / (
                f"{document_hash}{Path(document['name']).suffix.lower()}"
            )
            parsed = self.warehouse.path(sid) / "parsed" / self._parsed_filename(document["name"], document_hash)
            for path in (source, parsed):
                if path.is_symlink():
                    raise HTTPException(status_code=500, detail="Stored document path is invalid.")
                path.unlink(missing_ok=True)

            manifest["documents"] = remaining
            manifest.pop("dataset_key", None)
            if not manifest["documents"]:
                try:
                    self._client().delete_collection(self._collection_name(sid))
                except NotFoundError:
                    pass
                manifest.pop("vector_backend", None)
                manifest.pop("embedding_profile", None)
            self.warehouse.save_manifest(manifest)

    def document_page(self, sid: str, owner: str, document_hash: str, page_number: int) -> dict:
        """Returns extracted source-page text after ownership and integrity checks."""
        manifest = self.warehouse.owned(sid, owner)
        document = next(
            (item for item in manifest["documents"] if item["sha256"] == document_hash),
            None,
        )
        if document is None:
            raise HTTPException(status_code=404, detail="Document not found")

        session_folder = self.warehouse.path(sid)
        if session_folder.is_symlink():
            raise HTTPException(status_code=500, detail="Stored document path is invalid.")
        suffix = Path(document["name"]).suffix.lower()
        cache_name = self._parsed_filename(document["name"], document_hash)
        pages = self._cached_source_pages(sid, document_hash, session_folder / "parsed" / cache_name)
        if pages is None:
            legacy = self._legacy_parsed_folder(manifest)
            pages = self._cached_source_pages(sid, document_hash, legacy / cache_name)
        if pages is None:
            source = session_folder / f"{document_hash}{suffix}"
            if source.is_symlink() or not source.is_file():
                raise HTTPException(404, "Source preview is not available")
            settings = self.settings
            if manifest.get("dataset_key"):
                settings = replace(
                    settings,
                    max_upload_mb=settings.max_dataset_file_mb,
                    max_pages=settings.max_dataset_pages,
                    max_extracted_chars=settings.max_dataset_extracted_chars,
                )
            with source.open("rb") as file:
                content = file.read(settings.max_upload_mb * 1024 * 1024 + 1)
            if hashlib.sha256(content).hexdigest() != document_hash:
                raise HTTPException(404, "Source preview is not available")
            pages = [asdict(page) for page in parse_bytes(document["name"], content, settings).pages]
        page = next((item for item in pages if item["number"] == page_number), None)
        if page is None:
            raise HTTPException(status_code=404, detail="Source page not found")
        return {
            "document": document["name"],
            "page": page_number,
            "text": page["text"],
        }

    def _cached_source_pages(self, sid: str, digest: str, parsed: Path) -> list[dict] | None:
        if parsed.parent.is_symlink() or parsed.is_symlink():
            return None
        try:
            stored = self.warehouse.read_json(parsed, fallback={})
        except (OSError, ValueError):
            return None
        if not isinstance(stored, dict) or stored.get("session_id") != sid or stored.get("sha256") != digest:
            return None
        pages = stored.get("pages")
        if isinstance(pages, list) and pages and all(
            isinstance(page, dict) and isinstance(page.get("number"), int) and isinstance(page.get("text"), str)
            for page in pages
        ):
            return pages
        return None

    def _legacy_parsed_folder(self, manifest: SessionManifest) -> Path:
        timestamp = datetime.fromisoformat(manifest["created_at"]).astimezone()
        return self.settings.output_dir / timestamp.strftime("%Y-%m-%d_%H-%M-%S_%f")

    def _delete_legacy_parsed(self, manifest: SessionManifest) -> None:
        """Deletes legacy parsed."""
        folder = self._legacy_parsed_folder(manifest)
        if not folder.is_dir() or folder.is_symlink():
            return
        for path in folder.glob("*.json"):
            if path.is_symlink():
                continue
            try:
                record = self.warehouse.read_json(path, fallback={})
            except ValueError:
                continue
            if isinstance(record, dict) and record.get("session_id") == manifest["session_id"]:
                path.unlink(missing_ok=True)
        if not any(folder.iterdir()):
            folder.rmdir()

    def add(self, sid: str, owner: str, documents: list[ParsedDocument], *, dataset_key: str | None = None) -> dict:
        """Embeds chunks, stores vectors and source files, and updates session metadata."""
        with self.warehouse.index_locks.hold(sid):
            manifest = self.warehouse.owned(sid, owner)
            folder = self.warehouse.path(sid)
            embedding_profile = self._check_index(manifest)
            existing_hashes = {d["sha256"] for d in manifest["documents"]}
            new_documents: list[IndexedDocument] = []
            new_chunks: list[dict] = []
            parsed_files: list[tuple[ParsedDocument, str, list[dict]]] = []
            for document in documents:
                digest = hashlib.sha256(document.content).hexdigest()
                if digest in existing_hashes:
                    continue
                existing_hashes.add(digest)
                chunks = chunk_pages(document, self.settings.chunk_size, self.settings.chunk_overlap)
                for offset, chunk in enumerate(chunks):
                    # Stable identity includes content digest AND page/chunk offset.
                    chunk["chunk_id"] = f"{digest}:{chunk['page']}:{offset}"
                new_chunks.extend(chunks)
                new_documents.append({"name": document.filename, "sha256": digest, "pages": len(document.pages), "chunks": len(chunks)})
                parsed_files.append((document, digest, chunks))
            if not new_documents:
                if dataset_key is not None and manifest.get("dataset_key") != dataset_key:
                    manifest["dataset_key"] = dataset_key
                    self.warehouse.save_manifest(manifest)
                logger.info(
                    "document_index_no_changes", message="All submitted documents were already indexed.",
                    skipped_duplicates=len(documents),
                )
                return {"added_documents": 0, "added_chunks": 0, "skipped_duplicates": len(documents)}

            texts = [chunk["text"] for chunk in new_chunks]
            logger.info(
                "document_embedding_started", message="Generating embeddings for the new document chunks.",
                documents=len(new_documents), chunks=len(texts), embedding_profile=embedding_profile,
            )
            try:
                vectors = self._embedder_for(embedding_profile).embed_documents(texts)
            except HuggingFaceCreditsUnavailable:
                if manifest["documents"]:
                    raise
                embedding_profile = LOCAL_EMBEDDING_PROFILE
                logger.info(
                    "using_local_huggingface_embeddings",
                    message="The hosted credits are unavailable. Generating embeddings locally with a Hugging Face model.",
                    embedding_profile=embedding_profile,
                    chunks=len(texts),
                )
                vectors = self.local_embedder.embed_documents(texts)
            if len(vectors) != len(new_chunks):
                raise HTTPException(502, "The embedding provider returned a different number of vectors than requested.")
            logger.info(
                "document_index_write_started", message="Embeddings are ready. Saving documents and vectors to the search index.",
                documents=len(new_documents), vectors=len(vectors),
            )
            self._invalidate_search_cache(sid, owner)
            self._write_vectors(sid, new_chunks, vectors, reset=not manifest["documents"])
            for document, digest, chunks in parsed_files:
                filename = f"{digest}{Path(document.filename).suffix.lower()}"
                self.warehouse.write_bytes(folder / filename, document.content)
                self._save_parsed_document(manifest, document, digest, chunks)

            # Publish only after both indexes and the source files are ready.
            manifest["vector_backend"] = "chroma"
            manifest["embedding_profile"] = embedding_profile
            manifest["documents"].extend(new_documents)
            if dataset_key is not None:
                manifest["dataset_key"] = dataset_key
            self._sync_lexical(manifest)
            self.warehouse.save_manifest(manifest)
            logger.info(
                "document_index_ready", message="The new documents are indexed and ready to search.",
                added_documents=len(new_documents), added_chunks=len(new_chunks),
                skipped_duplicates=len(documents) - len(new_documents),
            )
            return {"added_documents": len(new_documents), "added_chunks": len(new_chunks), "skipped_duplicates": len(documents) - len(new_documents)}

    def _write_vectors(self, sid: str, chunks: list[dict], vectors: list[list[float]], *, reset: bool) -> None:
        """Writes vectors."""
        from chromadb.errors import NotFoundError

        client = self._client()
        name = self._collection_name(sid)
        if reset:
            # An interrupted first ingestion can leave vectors for an unpublished embedding profile.
            try:
                client.delete_collection(name)
            except NotFoundError:
                pass
        collection = client.get_or_create_collection(
            name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}},
        )
        batch_size = client.get_max_batch_size()
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            collection.upsert(
                ids=[chunk["chunk_id"] for chunk in batch],
                embeddings=vectors[start:start + len(batch)],
                documents=[chunk["text"] for chunk in batch],
                metadatas=[
                    {"document": chunk["document"], "page": chunk["page"],
                     "sha256": chunk["chunk_id"].split(":", 1)[0]}
                    for chunk in batch
                ],
            )

    def search(
        self, sid: str, owner: str, question: str, k: int | None = None,
        status_callback: Callable[[str], None] | None = None,
    ) -> list[dict]:
        """Locks the session index and returns the best matching document passages."""
        with self.warehouse.index_locks.hold(sid):
            k = k if k is not None else self.settings.retrieval_context_size
            if status_callback is None:
                return self.search_locked(sid, owner, question, k=k)
            return self.search_locked(
                sid, owner, question, k=k, status_callback=status_callback,
            )

    def _invalidate_search_cache(self, sid: str, owner: str) -> None:
        """Drop cached chunks before changing the index under its session lock."""
        with self._search_cache_lock:
            keys = [key for key in self._search_cache if key[:2] == (owner, sid)]
            for key in keys:
                self._search_cache.pop(key, None)

    def search_locked(
        self, sid: str, owner: str, question: str, k: int,
        status_callback: Callable[[str], None] | None = None,
    ) -> list[dict]:
        """Search while the caller holds this knowledge base's index lock."""
        manifest = self.warehouse.owned(sid, owner)
        profile = self._check_index(manifest)
        if not manifest["documents"]:
            return []
        key = (
            owner, sid, profile, hashlib.sha256(question.encode("utf-8")).digest(), k,
            tuple((document["sha256"], document["name"]) for document in manifest["documents"]),
        )
        with self._search_cache_lock:
            cached = self._search_cache.get(key)
        if cached is not None:
            logger.info(
                "retrieval_cache_hit", message="Reused matching document chunks without embedding or searching again.",
                top_k=k, matching_chunks=len(cached),
            )
            return [hit.copy() for hit in cached]

        logger.info(
            "retrieval_cache_miss", message="Searching this knowledge base for semantic matches and exact terms.",
            top_k=k,
        )
        if status_callback is not None:
            status_callback("retrieving")
        dense = self._search_chroma(sid, manifest, question, self._embedder_for(profile))
        lexical_index = self._sync_lexical(manifest)
        lexical = lexical_index.search(question, self.settings.retrieval_lexical_candidates)
        candidates = reciprocal_rank_fusion(dense, lexical)
        ranked, rerank_status = self._rerank(
            expand_query_text(question),
            candidates,
            status_callback,
        )
        hits = [{**hit, "score": round(hit["score"], 6)} for hit in ranked[:k]]
        logger.info(
            "hybrid_retrieval_completed", message="Combined semantic and keyword matches and selected context for the answer.",
            dense_matches=len(dense), keyword_matches=len(lexical), unique_candidates=len(candidates),
            context_chunks=len(hits), reranker=self.settings.retrieval_reranker, rerank_status=rerank_status,
        )
        if rerank_status != "fallback":
            with self._search_cache_lock:
                self._search_cache[key] = tuple(hit.copy() for hit in hits)
        return hits

    def _rerank(
        self, question: str, candidates: list[dict],
        status_callback: Callable[[str], None] | None = None,
    ) -> tuple[list[dict], str]:
        if self.reranker is None or not candidates:
            return candidates, "skipped"
        if monotonic() < self._retry_reranker_at:
            return candidates, "fallback"
        try:
            if status_callback is not None:
                status_callback("reranking")
            scores = self.reranker.score(question, [hit["text"] for hit in candidates])
            if len(scores) != len(candidates) or any(not 0 <= score <= 1 for score in scores):
                raise ValueError("The reranker returned invalid relevance scores")
        except Exception as error:
            self._retry_reranker_at = monotonic() + 60
            logger.warning(
                "reranker_unavailable", message="The reranker is unavailable. Using the combined search ranking.",
                reranker=self.settings.retrieval_reranker, error_type=type(error).__name__,
            )
            return candidates, "fallback"
        ranked = [
            {**hit, "score": score} for hit, score in zip(candidates, scores)
            if score >= self.settings.retrieval_reranker_min_score
        ]
        return sorted(ranked, key=lambda hit: hit["score"], reverse=True), "completed"

    def _search_chroma(
        self, sid: str, manifest: SessionManifest, question: str, embedder: Embedder
    ) -> list[dict]:
        """Retrieve semantic candidates in descending cosine similarity order."""
        from chromadb.errors import NotFoundError

        hashes = [document["sha256"] for document in manifest["documents"]]
        try:
            collection = self._client().get_collection(
                self._collection_name(sid), embedding_function=None
            )
            result = collection.query(
                query_embeddings=[
                    embedder.embed_query(expand_query_text(question))
                ],
                n_results=self.settings.retrieval_dense_candidates,
                where={"sha256": {"$in": hashes}},
                include=["documents", "metadatas", "distances"],
            )
        except NotFoundError:
            raise HTTPException(
                409, "The document index is missing. Use Load Dataset or Upload Documents to rebuild it.",
            ) from None
        hits = [
            {"chunk_id": chunk_id, "sha256": metadata.get("sha256", chunk_id.split(":", 1)[0]),
             "document": metadata["document"], "page": metadata["page"],
             "text": document, "score": 1.0 - distance}
            for chunk_id, metadata, document, distance in zip(
                result["ids"][0], result["metadatas"][0],
                result["documents"][0], result["distances"][0],
            )
        ]
        return [hit for hit in hits if isfinite(hit["score"]) and hit["score"] >= self.settings.retrieval_min_similarity]
