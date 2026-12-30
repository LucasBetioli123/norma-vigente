import base64
import json
import threading
import urllib.error
import urllib.request
from datetime import date

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag_azure.chain import NOT_FOUND, ask, build_chain
from rag_azure.compare import run_answers, run_retrieval
from rag_azure.corpus import Chunk, Question, gold_match, has_key_facts, load_chunks, load_questions, retrieval_metrics
from rag_azure.index_azure import build_index, to_search_doc
from rag_azure.retrievers import AzureAISearchRetriever, LocalBM25Retriever, date_filter, encode_key, to_document
from rag_azure.web import make_server, timeline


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
    assert has_key_facts("Independentemente da existência de culpa.", ["existencia de culpa"])
    assert not has_key_facts("A Resolução 506/2024 define 25 µg/m³.", ["50"])  # o 50 de 506
    assert not has_key_facts("São 2,50 unidades.", ["50"])


def test_prompt_tells_the_model_what_is_in_force(chunks):
    """Sem a vigência na fonte, o modelo dizia que a CONAMA 03/1990, revogada em 2018, ainda valia."""
    prompts = []

    class Spy(FakeListChatModel):
        def _call(self, messages, *args, **kwargs):
            prompts.append(messages[-1].content)
            return super()._call(messages, *args, **kwargs)

    ask(LocalBM25Retriever(chunks=chunks), Spy(responses=["Não [1]."]), "A Resolução CONAMA 03/1990 ainda está em vigor?", None)
    assert "(em vigor de 22/08/1990 a 20/11/2018)" in prompts[0]
    assert f"Data de referência: {date.today():%d/%m/%Y}" in prompts[0]
    ask(LocalBM25Retriever(chunks=chunks), Spy(responses=["Sim [1]."]), "padrão de qualidade do ar", "2015-07-01")
    assert "Data de referência: 01/07/2015" in prompts[1]


def test_partly_revoked_norm_on_the_timeline(chunks):
    norms = {n["sigla"]: n for n in timeline(chunks)}
    assert norms["Resolução CONAMA 491/2018"] == {
        "sigla": "Resolução CONAMA 491/2018", "inicio": "2018-11-21", "parcial": "2024-07-08", "fim": None}
    assert norms["Resolução CONAMA 03/1990"]["parcial"] is None and norms["Resolução CONAMA 03/1990"]["fim"] == "2018-11-20"


class FakeSearchClient:
    def __init__(self, docs):
        self.docs, self.calls = docs, []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        return iter(self.docs)


DOC = {"chunk_id": "conama_491_2018:art2", "doc_id": "conama_491_2018", "sigla": "CONAMA 491/2018",
       "label": "art. 2º", "text": "padrões intermediários...", "url": None, "vigencia_inicio": "2018-11-21T00:00:00Z", "@search.score": 3.2}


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
    assert to_document(*hits[0]).metadata["vigencia"] == "em vigor desde 21/11/2018"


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


def test_web_only_uses_norms_in_force(chunks):
    llm = FakeListChatModel(responses=["Resposta [1]."])
    server = make_server(chunks, LocalBM25Retriever(chunks=chunks), llm, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"

    def post(body):
        return json.load(urllib.request.urlopen(urllib.request.Request(f"{url}/perguntar", data=json.dumps(body).encode())))

    try:
        assert "Norma Vigente" in urllib.request.urlopen(url).read().decode()
        assert len(json.load(urllib.request.urlopen(f"{url}/normas"))) == len({c.doc_id for c in chunks})
        by_id = {c.id: c for c in chunks}
        for day in ("2015-01-01", "2020-07-01"):
            out = post({"pergunta": "padrão de qualidade do ar", "data": day})
            assert out["answer"] == "Resposta [1]." and out["sources"]
            assert all(by_id[s["id"]].valid_on(day) for s in out["sources"])
        for bad in ({}, {"pergunta": " "}, {"pergunta": "x", "data": "ontem"}, []):
            with pytest.raises(urllib.error.HTTPError, match="400"):
                post(bad)
    finally:
        server.shutdown()


def test_answer_eval_uses_the_question_date(chunks):
    """Uma pergunta de 2015 não pode ser corrigida com a resposta de uma norma de 2018."""
    by_text = {c.text: c for c in chunks}
    seen = []

    class Spy(LocalBM25Retriever):
        def search(self, query, k, date=None):
            hits = super().search(query, k, date)
            seen.append(all(by_text[c.text].valid_on("2015-07-01") for c, _ in hits))
            return hits

    question = Question(id="q", tipo="direta", pergunta="padrão de qualidade do ar", fatos_chave=["sim"], data="2015-07-01")
    rows = run_answers("teste", Spy(chunks=chunks), FakeListChatModel(responses=["Sim [1]."]), [question])
    assert seen == [True] and [r["acertou"] for r in rows] == [1]


def test_answer_that_also_refuses_is_wrong(chunks):
    """O qwen3:4b dava o valor certo e fechava com a frase de recusa: quem lê não sabe em que acreditar."""
    question = Question(id="q", tipo="fato", pergunta="padrão final de MP2,5", fatos_chave=["25"])
    llm = FakeListChatModel(responses=[f"São 25 µg/m³ [1]. {NOT_FOUND}"])
    assert run_answers("teste", LocalBM25Retriever(chunks=chunks), llm, [question])[0]["acertou"] == 0
