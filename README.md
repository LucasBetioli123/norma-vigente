# RAG de normas ambientais no Azure

Reimplementação do módulo de RAG do [AirIQ-SP](https://github.com/LucasBetioli123/AirIQ-SP) em serviços gerenciados
do Azure: **Azure AI Search** para indexação e busca (texto, vetorial, híbrida e com reranker semântico) e
**Azure OpenAI** para embeddings e geração, tudo orquestrado em **LangChain**.

A pergunta que o projeto responde: *vale a pena trocar o pipeline local por serviços gerenciados?* Por isso o
corpus (452 trechos de 7 normas federais) e as 29 perguntas com gabarito são exatamente os mesmos do AirIQ-SP, e
as métricas são calculadas do mesmo jeito.

```mermaid
flowchart LR
    C["452 trechos<br/>(artigo / inciso)"] --> E["Azure OpenAI<br/>text-embedding-3-small"]
    E --> I[("Azure AI Search<br/>BM25 pt-BR + HNSW")]
    Q([pergunta]) --> R["Retriever LangChain<br/>texto | vetor | híbrido | + semântico"]
    I --> R
    R --> P["fontes numeradas"] --> L["Azure OpenAI<br/>gpt-4o-mini"] --> A([resposta citada])
```

## O que tem aqui

| Arquivo | O que faz |
|---|---|
| `infra/main.bicep` | Cria o Azure AI Search e o Azure OpenAI com os dois deployments. |
| `src/rag_azure/index_azure.py` | Cria o índice (analisador `pt-Br.microsoft`, campo vetorial HNSW, configuração semântica, campos de vigência filtráveis) e envia os trechos com embeddings. |
| `src/rag_azure/retrievers.py` | Um `BaseRetriever` do LangChain para o Azure AI Search em 4 modos, e o BM25 local como referência. Os dois aceitam data: com data, só entram normas vigentes naquele dia. |
| `src/rag_azure/chain.py` | Chain LCEL: recupera, numera as fontes, gera resposta citada ou recusa. |
| `src/rag_azure/compare.py` | Roda todas as configurações nas mesmas perguntas e salva `reports/*.csv`. |

## Rodando

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                          # 12 testes, sem Azure (o SearchClient é simulado)
python -m rag_azure.compare        # referência local: BM25
```

No Azure:

```bash
az group create -n rg-rag-normas -l eastus2
az deployment group create -g rg-rag-normas -f infra/main.bicep
cp .env.example .env               # preencha endpoints e chaves (saídas do deployment + portal)
python -m rag_azure.index_azure --recreate
python -m rag_azure.compare --azure --answers
```

Custo: o Azure AI Search no plano *basic* cobra por hora enquanto existir. Apague o grupo de recursos ao terminar
(`az group delete -n rg-rag-normas`).

## Resultados

Recuperação nas 29 perguntas com gabarito (hit@5 = a resposta está entre os 5 primeiros trechos):

| Configuração | recall@5 | hit@5 | MRR |
|---|---|---|---|
| BM25 local (este repositório) | 0,845 | 0,897 | 0,777 |
| AirIQ-SP: BM25 | 0,917 | 0,933 | 0,797 |
| AirIQ-SP: híbrido RRF (BM25 + granite-278m) | 0,983 | 1,000 | 0,864 |
| Azure AI Search: texto / vetorial / híbrido / híbrido + semântico | rode `compare --azure` | | |

As linhas do Azure entram aqui depois da primeira execução (`reports/retrieval_comparison.csv`).
