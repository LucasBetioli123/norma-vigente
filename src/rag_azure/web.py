"""Tela local: python -m rag_azure.web [--azure], depois abra http://localhost:8020"""
from __future__ import annotations

import json
import sys
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .chain import ask, azure_llm, local_llm
from .corpus import load_chunks
from .retrievers import LocalBM25Retriever, azure_retriever_from_env

PAGE = Path(__file__).with_name("index.html")


def timeline(chunks) -> list[dict]:
    """Uma linha por norma. `parcial`: até quando ela valeu inteira, se só uma parte continuou em vigor depois."""
    ends: dict[str, set] = {}
    for c in chunks:
        ends.setdefault(c.doc_id, set()).add(c.vigencia_fim)
    out = {}
    for c in chunks:
        first, *rest = sorted(ends[c.doc_id], key=lambda d: d or "9999")
        out[c.doc_id] = {"sigla": c.sigla, "inicio": c.vigencia_inicio,
                         "parcial": first if rest else None, "fim": rest[-1] if rest else first}
    return list(out.values())


def make_server(chunks, retriever, llm, port: int = 8020) -> ThreadingHTTPServer:
    norms = timeline(chunks)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def reply_json(self, status: int, data) -> None:
            self.reply(status, json.dumps(data, ensure_ascii=False).encode())

        def do_GET(self):
            if self.path == "/":
                self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/normas":
                self.reply_json(200, norms)
            else:
                self.reply_json(404, {"erro": "não encontrado"})

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(size)) if 0 < size < 10_000 else {}
                question, day = body["pergunta"].strip(), body.get("data") or None
                if day:
                    date.fromisoformat(day)
            except (ValueError, KeyError, TypeError, AttributeError):
                question = ""
            if self.path != "/perguntar" or not question:
                return self.reply_json(400, {"erro": "Escreva uma pergunta e confira a data."})
            try:
                self.reply_json(200, ask(retriever, llm, question, day))
            except Exception as exc:  # em geral, o servidor do modelo está fora do ar
                self.reply_json(502, {"erro": f"O modelo não respondeu ({type(exc).__name__})."})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    chunks = load_chunks()
    azure = "--azure" in sys.argv
    retriever = azure_retriever_from_env("hybrid_semantic") if azure else LocalBM25Retriever(chunks=chunks)
    server = make_server(chunks, retriever, azure_llm() if azure else local_llm())
    print("http://localhost:8020")
    server.serve_forever()


if __name__ == "__main__":
    main()
