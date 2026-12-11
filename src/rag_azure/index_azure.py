"""Cria o índice no Azure AI Search e envia os trechos com embeddings do Azure OpenAI.

    python -m rag_azure.index_azure            # cria (ou atualiza) o índice e envia tudo
    python -m rag_azure.index_azure --recreate # apaga e recria
"""
from __future__ import annotations

import argparse
import os

from .corpus import Chunk, load_chunks
from .retrievers import encode_key

VECTOR_DIM = int(os.getenv("EMBED_DIM", "1536"))  # text-embedding-3-small


def build_index(name: str, dim: int = VECTOR_DIM):
    from azure.search.documents.indexes.models import (HnswAlgorithmConfiguration, SearchableField, SearchField,
                                                       SearchFieldDataType, SearchIndex, SemanticConfiguration,
                                                       SemanticField, SemanticPrioritizedFields, SemanticSearch,
                                                       SimpleField, VectorSearch, VectorSearchProfile)

    S = SearchFieldDataType
    fields = [
        SimpleField(name="key", type=S.String, key=True),
        SimpleField(name="chunk_id", type=S.String, filterable=True),
        SimpleField(name="doc_id", type=S.String, filterable=True, facetable=True),
        SearchableField(name="sigla", type=S.String, filterable=True),
        SearchableField(name="label", type=S.String),
        SearchableField(name="text", type=S.String, analyzer_name="pt-Br.microsoft"),
        SimpleField(name="url", type=S.String),
        SimpleField(name="vigencia_inicio", type=S.DateTimeOffset, filterable=True),
        SimpleField(name="vigencia_fim", type=S.DateTimeOffset, filterable=True),
        SearchField(name="content_vector", type=S.Collection(S.Single), searchable=True,
                    vector_search_dimensions=dim, vector_search_profile_name="hnsw-profile"),
    ]
    return SearchIndex(
        name=name,
        fields=fields,
        vector_search=VectorSearch(algorithms=[HnswAlgorithmConfiguration(name="hnsw")],
                                   profiles=[VectorSearchProfile(name="hnsw-profile",
                                                                 algorithm_configuration_name="hnsw")]),
        semantic_search=SemanticSearch(configurations=[SemanticConfiguration(
            name="default",
            prioritized_fields=SemanticPrioritizedFields(title_field=SemanticField(field_name="label"),
                                                         content_fields=[SemanticField(field_name="text")]))]),
    )


def to_search_doc(chunk: Chunk, vector: list[float]) -> dict:
    ts = lambda d: f"{d}T00:00:00Z" if d else None  # noqa: E731
    return {
        "key": encode_key(chunk.id), "chunk_id": chunk.id, "doc_id": chunk.doc_id, "sigla": chunk.sigla,
        "label": chunk.label, "text": chunk.text, "url": chunk.url,
        "vigencia_inicio": ts(chunk.vigencia_inicio), "vigencia_fim": ts(chunk.vigencia_fim),
        "content_vector": vector,
    }


def main() -> None:
    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient

    from .retrievers import azure_embeddings

    parser = argparse.ArgumentParser()
    parser.add_argument("--recreate", action="store_true")
    args = parser.parse_args()

    endpoint, key = os.environ["AZURE_SEARCH_ENDPOINT"], AzureKeyCredential(os.environ["AZURE_SEARCH_KEY"])
    name = os.getenv("AZURE_SEARCH_INDEX", "normas-ambientais")
    admin = SearchIndexClient(endpoint, key)
    if args.recreate and name in admin.list_index_names():
        admin.delete_index(name)
    admin.create_or_update_index(build_index(name))

    chunks = load_chunks()
    embedder = azure_embeddings()
    client = SearchClient(endpoint, name, key)
    batch = 64
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        vectors = embedder.embed_documents([f"{c.title}\n{c.text}" for c in part])
        client.merge_or_upload_documents([to_search_doc(c, v) for c, v in zip(part, vectors)])
        print(f"{i + len(part)}/{len(chunks)} trechos enviados")


if __name__ == "__main__":
    main()
