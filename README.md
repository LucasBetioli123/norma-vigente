# Norma Vigente

[![ci](https://github.com/LucasBetioli123/norma-vigente/actions/workflows/ci.yml/badge.svg)](https://github.com/LucasBetioli123/norma-vigente/actions/workflows/ci.yml)

**Pergunte o que a lei dizia em uma data.** Norma ambiental muda: a meta final para partículas finas (MP2,5, média de
24 horas) era 25 µg/m³ em 2020 e hoje é 15. Este RAG só responde com as normas que valiam no dia escolhido, cita o
artigo de cada afirmação e recusa quando não acha.

**[Abrir a demonstração](https://lucasbetioli123.github.io/norma-vigente/)** e mudar a data, sem instalar nada. A busca BM25 roda no próprio navegador; as respostas
foram gravadas do modelo local e conferidas.

| Hoje: **15 µg/m³** | Em 15/06/2020: **25 µg/m³** |
|---|---|
| [![A pergunta feita para 30/12/2026: responde 15 µg/m³ e cita a Resolução CONAMA 506/2024](docs/tela.png)](https://lucasbetioli123.github.io/norma-vigente/) | [![A mesma pergunta para 15/06/2020: responde 25 µg/m³ e cita a Resolução CONAMA 491/2018](docs/tela-2020.png)](https://lucasbetioli123.github.io/norma-vigente/) |

As telas são do programa rodando com um modelo de 4 bilhões de parâmetros na própria máquina.

O corpus tem 452 trechos de 7 normas federais sobre qualidade do ar, o mesmo do
[AirIQ-SP](https://github.com/LucasBetioli123/AirIQ-SP). A busca e o modelo são trocáveis: roda inteiro na sua máquina
(BM25 e um LLM local) ou no **Azure** (AI Search com busca em texto, vetorial, híbrida e reranker semântico, mais Azure
OpenAI). As duas versões usam a mesma chain **LangChain** e as mesmas perguntas de avaliação.

```mermaid
flowchart LR
    C["452 trechos<br/>(artigo / inciso)"] --> E["Azure OpenAI<br/>text-embedding-3-small"]
    E --> I[("Azure AI Search<br/>BM25 pt-BR + HNSW")]
    Q([pergunta]) --> R["Retriever LangChain<br/>texto | vetor | híbrido | + semântico"]
    I --> R
    R --> P["fontes numeradas"] --> L["Azure OpenAI<br/>gpt-5.4-mini"] --> A([resposta citada])
```

## O que tem aqui

| Arquivo | O que faz |
|---|---|
| `infra/main.bicep` | Cria o Azure AI Search e o Azure OpenAI com os dois deployments. |
| `src/rag_azure/index_azure.py` | Cria o índice (analisador `pt-Br.microsoft`, campo vetorial HNSW, configuração semântica, campos de vigência filtráveis) e envia os trechos com embeddings. |
| `src/rag_azure/retrievers.py` | Um `BaseRetriever` do LangChain para o Azure AI Search em 4 modos, e o BM25 local como referência. Os dois aceitam data: com data, só entram normas vigentes naquele dia. |
| `src/rag_azure/chain.py` | Chain LCEL: recupera, numera as fontes, informa ao modelo a vigência de cada uma e a data da pergunta, gera resposta citada ou recusa. |
| `src/rag_azure/web.py` | A tela: pergunta, data e resposta com os artigos citados. |
| `src/rag_azure/compare.py` | Roda todas as configurações nas mesmas perguntas e salva `reports/*.csv`. |

## Rodando

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                          # 17 testes, sem Azure (o SearchClient é simulado)
python -m rag_azure.compare        # mede a busca local (BM25)

ollama pull qwen3:4b-instruct      # ou outra API compatível com OpenAI, pelas variáveis do .env.example
python -m rag_azure.web            # a tela acima, em http://localhost:8020
```

No Azure (escrito e testado com o cliente simulado; **ainda não rodei numa assinatura de verdade**):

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

### Respostas

`qwen3:4b-instruct` local com BM25, sem Azure: **32 de 40 certas**.

| Tipo de pergunta | Certas |
|---|---|
| Fato em um artigo | 13 de 17 |
| Vários artigos juntos | 3 de 6 |
| Qual norma valia quando | 4 de 5 |
| Coluna certa da tabela, na data certa | 6 de 6 |
| Sem resposta na base (tem de recusar) | 6 de 6 |

Uma resposta só conta como certa se traz os fatos do gabarito e não diz, junto, que não achou. Li as 40: o corretor
aceitou uma errada (q24) e reprovou uma certa por causa da redação (q10). Todas estão em
[`reports/answers_comparison.csv`](reports/answers_comparison.csv).

- **O que ainda erra:** perguntado qual padrão está *em vigor hoje*, o modelo responde a meta final (15) em vez da etapa
  atual (50, desde 2025). Perguntas que juntam vários artigos também falham mais.
- **A data vale para a norma inteira, não para cada artigo.** Lei alterada entra com o texto compilado de hoje: em 1985 a
  busca traz o art. 15 da Lei 6.938/1981 já com a redação de 1989. Para corrigir, cada trecho precisa da vigência da
  própria redação.
- **O que a avaliação ensinou:** as seis perguntas de tabela entraram depois que o modelo respondeu 60, um padrão
  intermediário, no lugar do final. Explicar no prompt o que são as colunas PI e PF levou de 1 para 6 acertos. Como elas
  serviram para esse ajuste, sem elas a conta é 26 de 34.

Para repetir (cerca de 1 hora em um PC comum): `python -m rag_azure.compare --answers`.

### Busca

Recuperação nas 29 perguntas com gabarito (hit@5 = a resposta está entre os 5 primeiros trechos):

| Configuração | recall@5 | hit@5 | MRR |
|---|---|---|---|
| BM25 local (este repositório) | 0,845 | 0,897 | 0,777 |
| AirIQ-SP: BM25 | 0,917 | 0,933 | 0,797 |
| AirIQ-SP: híbrido RRF (BM25 + granite-278m) | 0,983 | 1,000 | 0,864 |

As linhas do AirIQ-SP foram medidas com 30 perguntas; a deste repositório, com 29. Trate a diferença como aproximada.
O Azure ainda não tem número: `python -m rag_azure.compare --azure` gera as linhas dele em
`reports/retrieval_comparison.csv`.
