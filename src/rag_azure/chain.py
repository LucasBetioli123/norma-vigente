"""Chain de RAG em LangChain (LCEL): recupera, monta fontes numeradas e gera resposta citada.
Funciona com Azure OpenAI ou com qualquer modelo compatível com OpenAI, para comparar os dois."""
from __future__ import annotations

import os

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

NOT_FOUND = "Não encontrei essa informação nas normas da base."

SYSTEM = """Você responde perguntas sobre legislação ambiental brasileira de qualidade do ar.
Use SOMENTE as fontes numeradas. Cite a fonte de cada afirmação no formato [n].
Se as fontes não trazem a resposta, responda exatamente: {not_found}
Seja direto: até 5 frases."""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "Fontes:\n{context}\n\nPergunta: {question}"),
]).partial(not_found=NOT_FOUND)


def format_sources(docs: list[Document]) -> str:
    return "\n\n".join(f"[{i}] {d.metadata.get('title', '')}\n{d.page_content}" for i, d in enumerate(docs, 1))


def build_chain(retriever, llm):
    """Entrada: a pergunta (str). Saída: {"question", "docs", "answer"}."""
    answer = PROMPT | llm | StrOutputParser()

    def answer_or_refuse(x: dict) -> str:
        return answer.invoke(x) if x["docs"] else NOT_FOUND

    return (
        {"question": RunnablePassthrough(), "docs": retriever}
        | RunnablePassthrough.assign(context=lambda x: format_sources(x["docs"]))
        | RunnablePassthrough.assign(answer=RunnableLambda(answer_or_refuse))
    ).with_config(run_name="rag-normas")


def azure_llm():
    from langchain_openai import AzureChatOpenAI

    return AzureChatOpenAI(azure_deployment=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o-mini"),
                           api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"), temperature=0)


def local_llm():
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=os.getenv("LLM_MODEL", "qwen3:4b"),
                      base_url=os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1"),
                      api_key=os.getenv("OPENAI_API_KEY", "ollama"), temperature=0)
