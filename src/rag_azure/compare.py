"""Compara recuperação (e, opcionalmente, respostas) entre o BM25 local e o Azure AI Search,
com as mesmas 29 perguntas avaliadas do AirIQ-SP.

    python -m rag_azure.compare                  # só local (não precisa de Azure)
    python -m rag_azure.compare --azure          # + Azure: texto, vetorial, híbrido, híbrido + semântico
    python -m rag_azure.compare --azure --answers
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from .corpus import DATA, has_key_facts, load_chunks, load_questions, retrieval_metrics
from .retrievers import LocalBM25Retriever

REPORTS = Path(__file__).resolve().parents[2] / "reports"


def run_retrieval(name: str, retriever, questions, k: int = 10) -> dict:
    results, t0 = {}, time.perf_counter()
    for q in questions:
        results[q.id] = [c.id for c, _ in retriever.search(q.pergunta, k, date=q.data)]
    latency = (time.perf_counter() - t0) * 1000 / len(questions)
    return {"config": name, **retrieval_metrics(results, questions), "latencia_ms": round(latency, 1)}


def run_answers(name: str, retriever, llm, questions) -> list[dict]:
    from .chain import ask

    questions = [q for q in questions if q.tipo != "ferramenta"]  # essas dependem do modelo de PM2.5 do AirIQ
    rows = []
    for q in questions:
        answer = ask(retriever, llm, q.pergunta, q.data)["answer"]
        refused = "não encontrei" in answer.lower()
        ok = refused if q.tipo == "sem_resposta" else has_key_facts(answer, q.fatos_chave) and not refused
        rows.append({"config": name, "id": q.id, "tipo": q.tipo, "acertou": int(ok), "resposta": answer})
    return rows


def save(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--azure", action="store_true")
    parser.add_argument("--answers", action="store_true")
    args = parser.parse_args()

    chunks, questions = load_chunks(), load_questions()
    configs = {"BM25 local": LocalBM25Retriever(chunks=chunks)}
    if args.azure:
        from .retrievers import azure_retriever_from_env
        for mode in ("text", "vector", "hybrid", "hybrid_semantic"):
            configs[f"Azure AI Search ({mode})"] = azure_retriever_from_env(mode)

    rows = [run_retrieval(name, r, questions) for name, r in configs.items()]
    save(rows, REPORTS / "retrieval_comparison.csv")
    for r in rows:
        print(f"{r['config']:32s} recall@5={r['recall@5']:.3f} hit@5={r['hit@5']:.3f} MRR={r['MRR']:.3f} "
              f"{r['latencia_ms']} ms")
    print(f"\nreferência do pipeline local do AirIQ-SP: {DATA / 'airiq_baseline_retrieval.csv'}")

    if args.answers:
        from .chain import azure_llm, local_llm
        answer_rows = run_answers("LLM local + BM25", configs["BM25 local"], local_llm(), questions)
        if args.azure:
            answer_rows += run_answers("Azure OpenAI + AI Search híbrido",
                                       configs["Azure AI Search (hybrid_semantic)"], azure_llm(), questions)
        save(answer_rows, REPORTS / "answers_comparison.csv")
        for name in dict.fromkeys(r["config"] for r in answer_rows):
            oks = [r["acertou"] for r in answer_rows if r["config"] == name]
            print(f"{name}: {sum(oks)} de {len(oks)} respostas certas")


if __name__ == "__main__":
    main()
