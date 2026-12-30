"""Corpus de normas ambientais (o mesmo do AirIQ-SP), perguntas de avaliação e métricas."""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DATA = Path(__file__).resolve().parents[2] / "data"


@dataclass
class Chunk:
    id: str
    doc_id: str
    sigla: str
    label: str
    text: str
    vigencia_inicio: str | None = None
    vigencia_fim: str | None = None
    url: str | None = None

    def valid_on(self, date: str | None) -> bool:
        """Sem data, vale tudo. Com data (AAAA-MM-DD), só o que estava em vigor naquele dia."""
        if not date:
            return True
        if self.vigencia_inicio and date < self.vigencia_inicio:
            return False
        return not (self.vigencia_fim and date > self.vigencia_fim)

    @property
    def vigencia(self) -> str:
        def br(d: str) -> str:
            return "/".join(reversed(d.split("-")))

        if not self.vigencia_inicio:
            return ""
        if self.vigencia_fim:
            return f"em vigor de {br(self.vigencia_inicio)} a {br(self.vigencia_fim)}"
        return f"em vigor desde {br(self.vigencia_inicio)}"

    @property
    def title(self) -> str:
        return f"{self.sigla}, {self.label}"


@dataclass
class Question:
    id: str
    tipo: str
    pergunta: str
    gold: list[str] = field(default_factory=list)
    fatos_chave: list = field(default_factory=list)
    data: str | None = None


def load_chunks(path: Path = DATA / "rag_chunks.jsonl") -> list[Chunk]:
    keys = Chunk.__dataclass_fields__.keys()
    with open(path, encoding="utf-8") as f:
        return [Chunk(**{k: v for k, v in json.loads(line).items() if k in keys}) for line in f if line.strip()]


def load_questions(path: Path = DATA / "rag_questions.yaml") -> list[Question]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))["perguntas"]
    keys = Question.__dataclass_fields__.keys()
    return [Question(**{k: (v or [] if k in ("gold", "fatos_chave") else v) for k, v in q.items() if k in keys})
            for q in raw]


def gold_match(chunk_id: str, gold: list[str]) -> bool:
    """'doc:art4' também casa com as partes 'doc:art4:p2'; 'doc' sozinho casa com qualquer trecho do documento."""
    base = chunk_id.split("#")[0]  # trechos longos são divididos em "id#1", "id#2"...
    return any(base == g or base.startswith(g + ":") for g in gold)


def retrieval_metrics(results: dict[str, list[str]], questions: list[Question], ks=(1, 3, 5, 10)) -> dict:
    """results: id da pergunta -> ids dos trechos na ordem retornada."""
    qs = [q for q in questions if q.gold]
    recall = {k: 0.0 for k in ks}
    hit = {k: 0.0 for k in ks}
    mrr = 0.0
    for q in qs:
        ids = results.get(q.id, [])
        first = next((i for i, c in enumerate(ids) if gold_match(c, q.gold)), None)
        if first is not None:
            mrr += 1 / (first + 1)
        for k in ks:
            found = {g for g in q.gold if any(gold_match(c, [g]) for c in ids[:k])}
            recall[k] += len(found) / len(q.gold)
            hit[k] += float(bool(found))
    n = len(qs)
    out = {f"recall@{k}": round(recall[k] / n, 4) for k in ks}
    out |= {f"hit@{k}": round(hit[k] / n, 4) for k in ks}
    out |= {"MRR": round(mrr / n, 4), "n": n}
    return out


def has_key_facts(answer: str, fatos: list) -> bool:
    """Cada item de fatos_chave é um texto ou uma lista de alternativas; todos precisam aparecer."""
    def plain(s) -> str:  # sem maiúsculas nem acentos: o gabarito traz "existencia"
        return unicodedata.normalize("NFKD", str(s).lower()).encode("ascii", "ignore").decode()

    def found(alt) -> bool:  # número inteiro: o 50 de "506/2024" não conta
        return re.search(rf"(?<!\d)(?<!\d[.,]){re.escape(plain(alt))}(?!\d)(?![.,]\d)", text) is not None

    text = plain(answer)
    groups = [f if isinstance(f, list) else [f] for f in fatos]
    return all(any(found(alt) for alt in g) for g in groups)
