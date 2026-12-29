from hashlib import sha256
from datetime import datetime
from unittest.mock import patch

import chromadb
import pytest
from chromadb.api.models.Collection import Collection
from fastapi import HTTPException

from app.ai_module.document_ingestion import (
    LocalHuggingFaceEmbeddings,
    Page,
    ParsedDocument,
    make_embedder,
)
from app.ai_module.reranking import CohereReranker
from app.ai_module.schemas import AskRequest
from app.config.config import Settings
from app.services.document_workflows import PortalService


class TestEmbeddings:
    __test__ = False

    def __init__(self, size=2):
        self.size = size

    def embed_query(self, text):
        return [1.0] * self.size

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


def test_fastembed_local_embeddings_ingest_and_retrieve(tmp_path, monkeypatch):
    class FakeVector:
        def tolist(self):
            return [1.0] * 768

    class FakeModel:
        def passage_embed(self, texts, batch_size):
            return iter(FakeVector() for _ in texts)

        def query_embed(self, text):
            return iter([FakeVector()])

    monkeypatch.setattr("fastembed.TextEmbedding", lambda **kwargs: FakeModel())
    settings = Settings(
        storage_dir=tmp_path / "storage",
        output_dir=tmp_path / "output",
        embedding_provider="fastembed",
        retrieval_reranker="none",
    )
    portal = PortalService(settings)
    assert isinstance(portal.embedder, LocalHuggingFaceEmbeddings)

    document_vectors = portal.embedder.embed_documents(["The renewal period is twelve months."])
    query_vector = portal.embedder.embed_query("What is the renewal period?")
    assert len(document_vectors[0]) == 768
    assert len(query_vector) == 768

    chroma = chromadb.EphemeralClient(chromadb.Settings(anonymized_telemetry=False))
    monkeypatch.setattr(portal.index, "_client", lambda: chroma)
    sid = portal.create_session("owner")["session_id"]
    doc = ParsedDocument(
        "policy.txt",
        b"The renewal period is twelve months.",
        [Page(1, "The renewal period is twelve months.")],
    )

    assert portal.ingest(sid, "owner", [doc])["added_chunks"] == 1
    hits = portal.index.search(sid, "owner", "What is the renewal period?", k=1)

    assert hits[0]["document"] == "policy.txt"
    assert hits[0]["text"] == "The renewal period is twelve months."


def test_huggingface_uses_local_embedder_without_hosted_api():
    settings = Settings(
        embedding_provider="huggingface",
    )

    with patch("huggingface_hub.InferenceClient") as inference_client:
        embedder = make_embedder(settings)

    assert isinstance(embedder, LocalHuggingFaceEmbeddings)
    inference_client.assert_not_called()


def test_local_embedder_uses_passage_and_query_embeddings(monkeypatch):
    class FakeVector:
        def __init__(self, value):
            self.value = value

        def tolist(self):
            return [self.value] * 768

    class FakeModel:
        def passage_embed(self, texts, batch_size):
            assert texts == ["document one", "document two"]
            assert batch_size == 32
            return iter([FakeVector(1.0), FakeVector(2.0)])

        def query_embed(self, text):
            assert text == "query"
            return iter([FakeVector(3.0)])

    loaded_models = []

    def load_model(**kwargs):
        loaded_models.append(kwargs)
        return FakeModel()

    monkeypatch.setattr("fastembed.TextEmbedding", load_model)
    embedder = LocalHuggingFaceEmbeddings()

    document_vectors = embedder.embed_documents(["document one", "document two"])
    query_vector = embedder.embed_query("query")

    assert document_vectors == [[1.0] * 768, [2.0] * 768]
    assert query_vector == [3.0] * 768
    assert len(document_vectors[0]) == 768
    assert len(query_vector) == 768
    assert loaded_models == [{"model_name": "BAAI/bge-base-en-v1.5", "threads": 4}]


def test_huggingface_provider_uses_existing_local_profile(index):
    portal, store, sid, _ = index
    portal.index.settings = Settings(
        storage_dir=portal.index.settings.storage_dir,
        output_dir=portal.index.settings.output_dir,
        embedding_provider="huggingface",
        retrieval_reranker="none",
    )
    manifest = store.owned(sid, "owner")
    manifest["embedding_profile"] = "huggingface-local-fastembed:BAAI/bge-base-en-v1.5"
    store.save_manifest(manifest)

    assert portal.index._check_index(manifest) == "huggingface-local-fastembed:BAAI/bge-base-en-v1.5"


def test_old_384_dimension_profile_requires_a_new_session(index):
    portal, store, sid, _ = index
    manifest = store.owned(sid, "owner")
    manifest["embedding_profile"] = "huggingface-local-fastembed:BAAI/bge-small-en-v1.5"
    store.save_manifest(manifest)
    doc = ParsedDocument("policy.txt", b"Policy", [Page(1, "Policy")])

    with pytest.raises(HTTPException, match="Embedding model changed"):
        portal.ingest(sid, "owner", [doc])


@pytest.fixture
def index(tmp_path, monkeypatch):
    settings = Settings(storage_dir=tmp_path / "storage", output_dir=tmp_path / "output", retrieval_reranker="none")
    portal = PortalService(settings)
    store = portal.warehouse
    sid = portal.create_session("owner")["session_id"]
    chroma = chromadb.EphemeralClient(chromadb.Settings(anonymized_telemetry=False))
    monkeypatch.setattr(portal.index, "_client", lambda: chroma)
    monkeypatch.setattr(chroma, "get_max_batch_size", lambda: 1)
    monkeypatch.setattr(portal.index, "embedder", TestEmbeddings())
    try:
        yield portal, store, sid, chroma
    finally:
        if store.path(sid).exists():
            portal.index.delete_session(sid, "owner")


def test_failed_first_ingestion_does_not_publish_and_can_rebuild_with_new_embeddings(index):
    portal, store, sid, _ = index
    doc = ParsedDocument("two_pages.txt", b"First and second pages", [Page(1, "First page"), Page(2, "Second page")])
    upsert = Collection.upsert

    def fail_second_page(collection, **kwargs):
        if kwargs["metadatas"][0]["page"] == 2:
            raise RuntimeError("Interrupted batch")
        return upsert(collection, **kwargs)

    with patch.object(Collection, "upsert", fail_second_page):
        with pytest.raises(RuntimeError, match="Interrupted batch"):
            portal.index.add(sid, "owner", [doc], dataset_key="dataset-a")
    assert store.owned(sid, "owner")["documents"] == []
    assert "dataset_key" not in store.owned(sid, "owner")
    assert not list(store.path(sid).glob("*.txt"))

    portal.index.embedder = TestEmbeddings(size=3)
    assert portal.index.add(sid, "owner", [doc], dataset_key="dataset-a")["added_chunks"] == 2
    manifest = store.owned(sid, "owner")
    assert manifest["dataset_key"] == "dataset-a"
    assert len(manifest["documents"]) == 1
    assert portal.index.has_saved_index(sid, manifest)
    assert len(portal.index.search(sid, "owner", "query")) == 2


def test_partial_update_leaves_existing_index_searchable_and_retry_safe(index):
    portal, store, sid, chroma = index
    original = ParsedDocument("old.txt", b"Existing document", [Page(1, "Existing document")])
    upload = ParsedDocument("new.txt", b"New document", [Page(1, "New page"), Page(2, "Another new page")])
    portal.ingest(sid, "owner", [original])
    manifest = store.owned(sid, "owner")
    upsert = Collection.upsert

    def fail_second_page(collection, **kwargs):
        if kwargs["metadatas"][0]["page"] == 2:
            raise RuntimeError("Interrupted update")
        return upsert(collection, **kwargs)

    with patch.object(Collection, "upsert", fail_second_page):
        with pytest.raises(RuntimeError, match="Interrupted update"):
            portal.ingest(sid, "owner", [upload])
    assert store.owned(sid, "owner") == manifest
    assert [hit["document"] for hit in portal.index.search(sid, "owner", "query")] == ["old.txt"]
    assert portal.ingest(sid, "owner", [upload])["added_chunks"] == 2
    assert portal.ingest(sid, "owner", [upload])["skipped_duplicates"] == 1

    manifest = store.owned(sid, "owner")
    assert portal.index.has_saved_index(sid, manifest)
    collection = chroma.get_collection(portal.index._collection_name(sid), embedding_function=None)
    collection.delete(where={"sha256": manifest["documents"][0]["sha256"]})
    assert not portal.index.has_saved_index(sid, manifest)


def test_dataset_load_publishes_a_reusable_index_for_the_owner(index, monkeypatch):
    portal, store, sid, _ = index
    doc = ParsedDocument("dataset.txt", b"Dataset document", [Page(1, "Dataset document")])
    snapshot = ("dataset-a", {(doc.filename, sha256(doc.content).hexdigest())})
    monkeypatch.setattr(portal.document_ingestion, "dataset_snapshot", lambda: snapshot)
    monkeypatch.setattr(portal.document_ingestion, "load_dataset", lambda: ([doc], [], 1))

    assert portal.ingest_dataset(sid, "owner")["added_documents"] == 1
    assert store.owned(sid, "owner")["dataset_key"] == "dataset-a"
    assert portal.saved_dataset_session("owner")["session_id"] == sid
    assert portal.saved_dataset_session("another-user") is None


def test_session_deletion_removes_current_and_owned_legacy_parsed_copies(index):
    portal, store, sid, _ = index
    doc = ParsedDocument("report.txt", b"Document content", [Page(1, "Document content")])
    portal.ingest(sid, "owner", [doc])
    folder = store.path(sid) / "parsed"
    parsed, = folder.glob("*.json")
    assert store.read_json(parsed)["session_id"] == sid

    timestamp = datetime.fromisoformat(store.owned(sid, "owner")["created_at"]).astimezone()
    legacy = portal.settings.output_dir / timestamp.strftime("%Y-%m-%d_%H-%M-%S_%f")
    store.write_json(legacy / "previous.json", {"session_id": sid})
    store.write_json(legacy / "unrelated.json", {"session_id": "someone else"})
    portal.index.delete_session(sid, "owner")
    assert not parsed.exists()
    assert not (legacy / "previous.json").exists()
    assert (legacy / "unrelated.json").exists()


def test_individual_document_deletion_removes_only_its_index_and_files(index):
    portal, store, sid, chroma = index
    first = ParsedDocument("first.txt", b"First document", [Page(1, "First document")])
    second = ParsedDocument("second.txt", b"Second document", [Page(1, "Second document")])
    portal.ingest(sid, "owner", [first, second])
    manifest = store.owned(sid, "owner")
    first_record = next(item for item in manifest["documents"] if item["name"] == "first.txt")
    source_path = store.path(sid) / f"{first_record['sha256']}.txt"
    parsed_path = (
        store.path(sid) / "parsed" /
        f"first_{first_record['sha256'][:16]}.json"
    )
    assert source_path.exists() and parsed_path.exists()

    portal.index.delete_document(sid, "owner", first_record["sha256"])

    remaining = store.owned(sid, "owner")["documents"]
    assert [item["name"] for item in remaining] == ["second.txt"]
    assert not source_path.exists() and not parsed_path.exists()
    collection = chroma.get_collection(portal.index._collection_name(sid), embedding_function=None)
    assert collection.get(where={"sha256": first_record["sha256"]})["ids"] == []
    assert collection.get(where={"sha256": remaining[0]["sha256"]})["ids"]
    with patch.object(portal.index, "_search_chroma", return_value=[]):
        assert portal.index.search(sid, "owner", "first") == []
        assert [hit["document"] for hit in portal.index.search(sid, "owner", "second")] == ["second.txt"]


def test_hybrid_retrieval_fuses_independent_rankings_before_reranking(index):
    portal, _, sid, _ = index
    passages = ["Background material", "Circular ABC-123 deadline", "Circular ABC-123", "Unrelated passage"]
    doc = ParsedDocument("report.txt", b"Document content", [
        Page(number, text) for number, text in enumerate(passages, start=1)
    ])
    portal.ingest(sid, "owner", [doc])
    digest = sha256(doc.content).hexdigest()
    result = {
        "ids": [[f"{digest}:{page}:{page - 1}" for page in range(1, 5)]],
        "documents": [passages],
        "metadatas": [[{"document": "report.txt", "page": page, "sha256": digest} for page in range(1, 5)]],
        "distances": [[0.22, 0.26, 0.90, 0.95]],
    }
    class Reranker:
        def score(self, question, candidates):
            assert question == "ABC-123 deadline"
            assert candidates == [passages[1], passages[0], passages[2]]
            return [0.7, 0.01, 0.9]

    portal.index.reranker = Reranker()
    with patch.object(Collection, "query", return_value=result) as query:
        hits = portal.index.search(sid, "owner", "ABC-123 deadline", k=3)
    assert [hit["page"] for hit in hits] == [3, 2]
    assert [hit["sha256"] for hit in hits] == [digest, digest]
    assert query.call_args.kwargs["n_results"] == 20


@pytest.mark.parametrize(
    ("document_text", "question"),
    [
        (
            "MFA is mandatory for privileged accounts.",
            "How is two-factor login enforced for system admins?",
        ),
        (
            "A single sign-on profile is required for internal tools.",
            "Does SSO apply here?",
        ),
        (
            "The explanation of benefits summarizes covered services.",
            "What does EOB explain?",
        ),
        (
            "Customer due diligence is required before onboarding.",
            "What does KYC verify for a new client?",
        ),
    ],
)
def test_keyword_retrieval_matches_expanded_terms(
    index, document_text, question
):
    portal, _, sid, _ = index
    document = ParsedDocument(
        "reference.txt",
        document_text.encode(),
        [Page(1, document_text)],
    )
    portal.ingest(sid, "owner", [document])

    with patch.object(portal.index, "_search_chroma", return_value=[]):
        hits = portal.index.search(sid, "owner", question, k=1)

    assert [hit["text"] for hit in hits] == [document_text]


def test_dense_query_expansion_uses_one_embedding_call(index):
    portal, _, sid, _ = index
    document_text = "The explanation of benefits summarizes covered services."
    parsed = ParsedDocument(
        "benefits.txt",
        document_text.encode(),
        [Page(1, document_text)],
    )
    portal.ingest(
        sid,
        "owner",
        [parsed],
    )

    class RecordingEmbedder:
        def __init__(self):
            self.queries = []

        def embed_query(self, text):
            self.queries.append(text)
            return [1.0, 1.0]

    embedder = RecordingEmbedder()
    portal.index.embedder = embedder
    question = "What does EOB explain?"

    portal.index.search(sid, "owner", question, k=1)

    assert len(embedder.queries) == 1
    assert embedder.queries[0].startswith(question)
    assert "explanation of benefits" in embedder.queries[0].casefold()


def test_reranker_receives_expanded_terms_without_an_extra_rerank(index):
    portal, _, sid, _ = index
    document_text = "The explanation of benefits summarizes covered services."
    parsed = ParsedDocument(
        "benefits.txt",
        document_text.encode(),
        [Page(1, document_text)],
    )
    portal.ingest(sid, "owner", [parsed])

    class RecordingReranker:
        def __init__(self):
            self.calls = []

        def score(self, question, passages):
            self.calls.append((question, passages))
            return [0.9] * len(passages)

    reranker = RecordingReranker()
    portal.index.reranker = reranker
    with patch.object(portal.index, "_search_chroma", return_value=[]):
        hits = portal.index.search(sid, "owner", "What does EOB explain?", k=1)

    assert len(reranker.calls) == 1
    assert "explanation of benefits" in reranker.calls[0][0].casefold()
    assert hits[0]["text"] == document_text


def test_keyword_expansion_does_not_match_unrelated_context(index):
    portal, _, sid, _ = index
    document_text = "Benefits training is scheduled next month."
    parsed = ParsedDocument(
        "calendar.txt",
        document_text.encode(),
        [Page(1, document_text)],
    )
    portal.ingest(
        sid,
        "owner",
        [parsed],
    )

    with patch.object(portal.index, "_search_chroma", return_value=[]):
        hits = portal.index.search(sid, "owner", "What does EOB explain?", k=1)

    assert hits == []


def test_dense_retrieval_keeps_the_minimum_similarity_filter(index):
    portal, store, sid, _ = index
    document = ParsedDocument(
        "security.txt",
        b"Encrypted devices",
        [Page(1, "Encrypted devices.")],
    )
    portal.ingest(sid, "owner", [document])
    digest = sha256(document.content).hexdigest()
    result = {
        "ids": [[f"{digest}:1:0"]],
        "documents": [["Encrypted devices."]],
        "metadatas": [[{
            "document": document.filename,
            "page": 1,
            "sha256": digest,
        }]],
        "distances": [[0.8]],
    }

    with patch.object(Collection, "query", return_value=result):
        hits = portal.index._search_chroma(
            sid,
            store.owned(sid, "owner"),
            "unrelated query",
            portal.index.embedder,
        )

    assert portal.settings.retrieval_min_similarity == 0.35
    assert hits == []


@pytest.mark.parametrize("remove_parsed", [False, True])
def test_keyword_index_backfills_existing_sessions(index, remove_parsed):
    portal, store, sid, _ = index
    doc = ParsedDocument("report.txt", b"Document content", [Page(1, "Circular FIN-2025-37")])
    portal.ingest(sid, "owner", [doc])
    folder = store.path(sid)
    lexical = folder / "lexical.sqlite3"
    lexical.unlink()
    if remove_parsed:
        for path in (folder / "parsed").glob("*.json"):
            path.unlink()

    with patch.object(portal.index, "_search_chroma", return_value=[]):
        hits = portal.index.search(sid, "owner", "FIN-2025-37")
    assert lexical.exists()
    assert [hit["document"] for hit in hits] == ["report.txt"]


def test_keyword_index_recovers_after_manifest_publish_failure(index):
    portal, store, sid, _ = index
    old = ParsedDocument("old.txt", b"Existing", [Page(1, "Existing")])
    new = ParsedDocument("new.txt", b"New", [Page(1, "FIN-2025-37")])
    portal.ingest(sid, "owner", [old])
    with patch.object(store, "save_manifest", side_effect=OSError("Write interrupted")):
        with pytest.raises(OSError, match="Write interrupted"):
            portal.ingest(sid, "owner", [new])

    with patch.object(portal.index, "_search_chroma", return_value=[]):
        assert portal.index.search(sid, "owner", "FIN-2025-37") == []
        portal.ingest(sid, "owner", [new])
        assert [hit["document"] for hit in portal.index.search(sid, "owner", "FIN-2025-37")] == ["new.txt"]


def test_reranker_failure_uses_fusion_and_retries_without_caching_fallback(index):
    portal, _, sid, _ = index
    service = portal.index
    portal.ingest(sid, "owner", [ParsedDocument("policy.txt", b"Policy", [Page(1, "Policy")])])
    with patch.object(service, "reranker") as reranker:
        reranker.score.side_effect = [RuntimeError("Reranker unavailable"), [0.01]]
        assert service.search(sid, "owner", "Policy")[0]["document"] == "policy.txt"
        assert service.search(sid, "owner", "Policy")
        assert reranker.score.call_count == 1
        service._retry_reranker_at = 0
        assert service.search(sid, "owner", "Policy") == []
        assert reranker.score.call_count == 2


def test_cohere_reranker_restores_the_candidate_order():
    with patch("app.ai_module.reranking.httpx.post") as post:
        post.return_value.json.return_value = {"results": [
            {"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.4},
        ]}
        scores = CohereReranker("test-model", "test-key", 10).score("question", ["first", "second"])
        post.return_value.raise_for_status.assert_called_once()
    assert scores == [0.4, 0.9]


def test_retrieval_cache_reuses_hits_and_invalidates_on_knowledge_base_changes(index):
    portal, _, sid, _ = index
    service = portal.index
    first = ParsedDocument("first.txt", b"First policy", [Page(1, "First policy")])
    second = ParsedDocument("second.txt", b"Second policy", [Page(1, "Second policy")])
    other_id = portal.create_session("another-owner")["session_id"]
    try:
        service.add(sid, "owner", [first])
        service.add(other_id, "another-owner", [second])
        with patch.object(service, "_search_chroma", wraps=service._search_chroma) as search:
            initial = service.search(sid, "owner", "Policy")
            assert initial[0]["document"] == "first.txt"
            initial[0]["document"] = "changed by caller"
            assert service.search(sid, "owner", "Policy")[0]["document"] == "first.txt"
            assert search.call_count == 1

            with (
                patch.object(portal.document_chat, "general_reply", return_value=None),
                patch.object(portal.document_chat, "answer", side_effect=[("First reply", []), ("Second reply", [])]),
            ):
                first_reply = portal.chat(sid, "owner", AskRequest(question="Policy", conversation_id="a" * 32))
                second_reply = portal.chat(sid, "owner", AskRequest(question="Policy", conversation_id="b" * 32))
            assert (first_reply.answer, second_reply.answer) == ("First reply", "Second reply")
            assert search.call_count == 1

            with pytest.raises(HTTPException) as forbidden:
                service.search(sid, "another-owner", "Policy")
            assert forbidden.value.status_code == 404
            assert search.call_count == 1
            assert service.search(other_id, "another-owner", "Policy")[0]["document"] == "second.txt"
            assert search.call_count == 2

            service.add(sid, "owner", [second])
            assert {hit["document"] for hit in service.search(sid, "owner", "Policy")} == {"first.txt", "second.txt"}
            assert search.call_count == 3
            service.delete_document(sid, "owner", sha256(second.content).hexdigest())
            assert [hit["document"] for hit in service.search(sid, "owner", "Policy")] == ["first.txt"]
            assert search.call_count == 4
            assert service.search(other_id, "another-owner", "Policy")[0]["document"] == "second.txt"
            assert search.call_count == 4
    finally:
        service.delete_session(other_id, "another-owner")
