"""Chain de RAG em LangChain (LCEL): recupera, monta fontes numeradas e gera resposta citada.
Funciona com Azure OpenAI ou com qualquer modelo compatível com OpenAI, para comparar os dois."""
from __future__ import annotations

import os
from datetime import date

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from .retrievers import to_document

NOT_FOUND = "Não encontrei essa informação nas normas da base."

SYSTEM = """Você responde perguntas sobre legislação ambiental brasileira de qualidade do ar.
Use SOMENTE as fontes numeradas. Cite a fonte de cada afirmação no formato [n].
Cada fonte traz o período em que esteve em vigor. Compare com a data de referência antes de dizer o que vale.
Se a pergunta cita uma norma que já não vale, responda o que ela dizia e avise até quando valeu.
Só quando as fontes não trazem a resposta, escreva apenas esta frase, sem mais nada: {not_found}
Nas tabelas de padrões, PI são os padrões intermediários e PF é o padrão final: use a coluna que a pergunta pede.
Seja direto: até 5 frases."""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "Fontes:\n{context}\n\nData de referência: {day}\nPergunta: {question}"),
]).partial(not_found=NOT_FOUND)


def format_sources(docs: list[Document]) -> str:
    return "\n\n".join(f"[{i}] {d.metadata.get('title', '')} ({d.metadata.get('vigencia') or 'vigência não informada'})\n{d.page_content}"
                       for i, d in enumerate(docs, 1))


def build_chain(retriever, llm, day: str | None = None):
    """Entrada: a pergunta (str). Saída: {"question", "docs", "answer"}. Sem `day`, a referência é hoje."""
    reference = date.fromisoformat(day) if day else date.today()
    answer = PROMPT.partial(day=f"{reference:%d/%m/%Y}") | llm | StrOutputParser()

    def answer_or_refuse(x: dict) -> str:
        return answer.invoke(x) if x["docs"] else NOT_FOUND

    return (
        {"question": RunnablePassthrough(), "docs": retriever}
        | RunnablePassthrough.assign(context=lambda x: format_sources(x["docs"]))
        | RunnablePassthrough.assign(answer=RunnableLambda(answer_or_refuse))
    ).with_config(run_name="rag-normas")


def ask(retriever, llm, question: str, day: str | None) -> dict:
    """Responde só com normas em vigor em `day` (AAAA-MM-DD)."""
    chain = build_chain(lambda q: [to_document(c, s) for c, s in retriever.search(q, retriever.k, date=day)], llm, day)
    out = chain.invoke(question)
    return {"answer": out["answer"], "sources": [{**d.metadata, "text": d.page_content} for d in out["docs"]]}


def azure_llm():
    from langchain_openai import AzureChatOpenAI

    # sem temperature: os modelos GPT-5 com raciocínio recusam valor diferente do padrão
    return AzureChatOpenAI(azure_deployment=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-5.4-mini"),
                           api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"))


def local_llm():
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=os.getenv("LLM_MODEL", "qwen3:4b-instruct"),
                      base_url=os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1"),
                      api_key=os.getenv("OPENAI_API_KEY", "ollama"), temperature=0)
