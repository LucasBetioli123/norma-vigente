"""Grava as respostas do modelo local para a demonstração no navegador.
Cada pergunta é feita em todas as épocas em que o conjunto de normas em vigor muda.
Precisa do Ollama no ar: python demo/gravar.py"""
import json
from pathlib import Path

from rag_azure.chain import ask, local_llm
from rag_azure.corpus import load_chunks
from rag_azure.retrievers import LocalBM25Retriever

SAIDA = Path(__file__).with_name("respostas.json")
PERGUNTAS = [
    "Qual é o padrão final para MP2,5 na média de 24 horas?",
    "O poluidor é obrigado a reparar o dano ambiental mesmo sem culpa?",
    "Qual o padrão primário de partículas totais em suspensão na média de 24 horas?",
    "Qual o limite de ruído permitido em área residencial no período noturno?",
]
# um dia dentro de cada época; as datas de corte vêm da vigência dos trechos
DIAS = ["1985-06-15", "1990-01-15", "1990-07-15", "1995-06-15", "2010-06-15", "2018-11-20", "2020-06-15", "2025-06-15", "2026-12-30"]

chunks = load_chunks()
busca, llm = LocalBM25Retriever(chunks=chunks), local_llm()
gravadas, feitas = [], set()
for pergunta in PERGUNTAS:
    for dia in DIAS:
        ids = tuple(c.id for c, _ in busca.search(pergunta, busca.k, date=dia))
        if (pergunta, ids) in feitas:
            continue  # mesmas fontes, mesma resposta
        feitas.add((pergunta, ids))
        r = ask(busca, llm, pergunta, dia)
        gravadas.append({"pergunta": pergunta, "dia": dia, "fontes": list(ids), "resposta": r["answer"]})
        print(dia, pergunta[:50], "->", r["answer"], flush=True)
        SAIDA.write_text(json.dumps(gravadas, ensure_ascii=False, indent=1), encoding="utf-8")
