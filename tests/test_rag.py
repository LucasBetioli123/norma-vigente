import base64

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag_azure.chain import NOT_FOUND, build_chain
from rag_azure.compare import run_retrieval
from rag_azure.corpus import Chunk, gold_match, has_key_facts, load_chunks, load_questions, retrieval_metrics
from rag_azure.index_azure import build_index, to_search_doc
from rag_azure.retrievers import AzureAISearchRetriever, LocalBM25Retriever, date_filter, encode_key


@pytest.fixture(scope="module")
def chunks():
    return load_chunks()


@pytest.fixture(scope="module")
def questions():
    return load_questions()


def test_data_loads(chunks, questions):
    assert len(chunks) == 452
    assert sum(1 for q in questions if q.gold) == 29


def test_gold_match_rules():
    assert gold_match("conama_491_2018:art4:p2", ["conama_491_2018:art4"])
    assert gold_match("conama_491_2018:art4#2", ["conama_491_2018:art4"])
    assert gold_match("conama_003_1990:art3", ["conama_003_1990"])
    assert not gold_match("conama_491_2018:art40", ["conama_491_2018:art4"])


def test_metrics_perfect_and_empty(questions):
    perfect = {q.id: q.gold for q in questions if q.gold}
    m = retrieval_metrics(perfect, questions)
    assert m["hit@1"] == 1.0 and m["MRR"] == 1.0 and m["recall@10"] == 1.0
    assert retrieval_metrics({}, questions)["hit@10"] == 0.0


def test_vigencia_filter(chunks):
    revogada = next(c for c in chunks if c.doc_id == "conama_003_1990")
    assert revogada.valid_on("2015-07-01")
    assert not revogada.valid_on("2020-01-01")


def test_local_bm25_quality_floor(chunks, questions):
    row = run_retrieval("BM25 local", LocalBM25Retriever(chunks=chunks), questions)
    # o BM25 do AirIQ-SP chega a hit@5 = 0.93; aqui o piso é um pouco menor
    assert row["hit@5"] >= 0.8, row


def test_key_facts():
    assert has_key_facts("O padrão final é 25 µg/m³.", ["25"])
    assert has_key_facts("Prazo de três anos.", [["3 anos", "três anos"]])
    assert not has_key_facts("Prazo de dois anos.", [["3 anos", "três anos"]])


class FakeSearchClient:
    def __init__(self, docs):
        self.docs, self.calls = docs, []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        return iter(self.docs)


DOC = {"chunk_id": "conama_491_2018:art2", "doc_id": "conama_491_2018", "sigla": "CONAMA 491/2018",
       "label": "art. 2º", "text": "padrões intermediários...", "url": None, "@search.score": 3.2}


@pytest.mark.parametrize("mode,has_text,has_vector,semantic", [
    ("text", True, False, False),
    ("vector", False, True, False),
    ("hybrid", True, True, False),
    ("hybrid_semantic", True, True, True),
])
def test_azure_query_per_mode(mode, has_text, has_vector, semantic):
    client = FakeSearchClient([DOC])
    r = AzureAISearchRetriever(client=client, embed=lambda q: [0.1] * 8, mode=mode)
    hits = r.search("padrão intermediário", 5, date="2020-07-01")
    call = client.calls[0]
    assert ("search_text" in call) == has_text
    assert ("vector_queries" in call) == has_vector
    assert (call.get("query_type") == "semantic") == semantic
    assert call["filter"] == date_filter("2020-07-01")
    assert hits[0][0].id == "conama_491_2018:art2" and hits[0][1] == 3.2


def test_index_schema_and_docs(chunks):
    idx = build_index("teste", dim=8)
    names = {f.name for f in idx.fields}
    assert {"key", "chunk_id", "text", "content_vector", "vigencia_inicio"} <= names
    doc = to_search_doc(chunks[0], [0.0] * 8)
    assert base64.urlsafe_b64decode(doc["key"]).decode() == chunks[0].id
    assert doc["vigencia_inicio"].endswith("T00:00:00Z")
    assert encode_key("a:b") == base64.urlsafe_b64encode(b"a:b").decode()


def test_chain_answers_and_refuses(chunks):
    llm = FakeListChatModel(responses=["O PF de MP2,5 em 24 h é 25 µg/m³ [1]."])
    chain = build_chain(LocalBM25Retriever(chunks=chunks, k=3), llm)
    out = chain.invoke("padrão final MP2,5 24 horas CONAMA 491")
    assert len(out["docs"]) == 3 and "[1]" in out["context"] and "25" in out["answer"]

    empty = LocalBM25Retriever(chunks=[Chunk(id="x", doc_id="x", sigla="x", label="x", text="nada relacionado")], k=3)
    assert build_chain(empty, llm).invoke("padrão de MP2,5")["answer"] == NOT_FOUND
