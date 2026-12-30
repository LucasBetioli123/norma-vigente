"""Recuperadores com a mesma interface: o BM25 local (referência) e o Azure AI Search
em três modos (texto, vetorial e híbrido, com reranker semântico opcional).

Os dois também funcionam como `BaseRetriever` do LangChain, para entrar direto na chain."""
from __future__ import annotations

import base64
import os
import re
import unicodedata
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict
from rank_bm25 import BM25Okapi

from .corpus import Chunk

STOP = set("""a o as os de da do das dos e em no na nos nas um uma uns umas por para pelo pela com sem que
qual quais se ao aos à às é ou como seu sua seus suas segundo""".split())

MODES = ("text", "vector", "hybrid", "hybrid_semantic")


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return [t for t in re.findall(r"[a-z0-9]+", text) if t not in STOP]


def to_document(chunk: Chunk, score: float) -> Document:
    return Document(page_content=chunk.text,
                    metadata={"id": chunk.id, "title": chunk.title, "vigencia": chunk.vigencia, "url": chunk.url, "score": score})


class SearchMixin(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    k: int = 5

    def search(self, query: str, k: int, date: str | None = None) -> list[tuple[Chunk, float]]:
        raise NotImplementedError

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return [to_document(c, s) for c, s in self.search(query, self.k)]


class LocalBM25Retriever(SearchMixin):
    """Referência local, sem nuvem."""
    chunks: list[Chunk]
    bm25: Any = None

    def model_post_init(self, __context: Any) -> None:
        self.bm25 = BM25Okapi([tokenize(f"{c.sigla} {c.label} {c.text}") for c in self.chunks])

    def search(self, query, k, date=None):
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self.chunks, scores), key=lambda x: x[1], reverse=True)
        return [(c, float(s)) for c, s in ranked if c.valid_on(date) and s > 0][:k]


def encode_key(chunk_id: str) -> str:
    """Chaves do Azure AI Search só aceitam letras, números, '_', '-' e '='."""
    return base64.urlsafe_b64encode(chunk_id.encode()).decode()


def date_filter(date: str | None) -> str | None:
    if not date:
        return None
    ts = f"{date}T00:00:00Z"
    return f"vigencia_inicio le {ts} and (vigencia_fim eq null or vigencia_fim ge {ts})"


class AzureAISearchRetriever(SearchMixin):
    """Busca no Azure AI Search. `client` é um SearchClient; `embed` transforma texto em vetor
    (AzureOpenAIEmbeddings.embed_query)."""
    client: Any
    embed: Any = None
    mode: str = "hybrid"
    semantic_config: str = "default"

    def search(self, query, k, date=None):
        if self.mode not in MODES:
            raise ValueError(f"modo inválido: {self.mode}")
        kwargs: dict[str, Any] = {"top": k, "filter": date_filter(date),
                                  "select": ["chunk_id", "doc_id", "sigla", "label", "text", "url",
                                             "vigencia_inicio", "vigencia_fim"]}
        if self.mode != "vector":
            kwargs["search_text"] = query
        if self.mode != "text":
            from azure.search.documents.models import VectorizedQuery

            kwargs["vector_queries"] = [VectorizedQuery(vector=self.embed(query), k_nearest_neighbors=max(k, 20),
                                                        fields="content_vector")]
        if self.mode == "hybrid_semantic":
            kwargs |= {"query_type": "semantic", "semantic_configuration_name": self.semantic_config}
        out = []
        for doc in self.client.search(**kwargs):
            score = doc.get("@search.reranker_score") or doc.get("@search.score") or 0.0
            out.append((Chunk(id=doc["chunk_id"], doc_id=doc["doc_id"], sigla=doc["sigla"], label=doc["label"],
                              text=doc["text"], url=doc.get("url"),
                              vigencia_inicio=(doc.get("vigencia_inicio") or "")[:10] or None,
                              vigencia_fim=(doc.get("vigencia_fim") or "")[:10] or None), float(score)))
        return out


def azure_retriever_from_env(mode: str = "hybrid", k: int = 5) -> AzureAISearchRetriever:
    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents import SearchClient

    client = SearchClient(os.environ["AZURE_SEARCH_ENDPOINT"], os.getenv("AZURE_SEARCH_INDEX", "normas-ambientais"),
                          AzureKeyCredential(os.environ["AZURE_SEARCH_KEY"]))
    embed = None if mode == "text" else azure_embeddings().embed_query
    return AzureAISearchRetriever(client=client, embed=embed, mode=mode, k=k)


def azure_embeddings():
    from langchain_openai import AzureOpenAIEmbeddings

    return AzureOpenAIEmbeddings(azure_deployment=os.getenv("AZURE_OPENAI_EMBED_DEPLOYMENT", "text-embedding-3-small"),
                                 api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"))
