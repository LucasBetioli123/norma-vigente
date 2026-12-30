const test = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { criarBusca, linhaDoTempo, responderCom, lerLinhas } = require("./demo.js");

const trechos = lerLinhas(readFileSync(join(__dirname, "../data/rag_chunks.jsonl"), "utf8"));
const gravadas = JSON.parse(readFileSync(join(__dirname, "respostas.json"), "utf8"));
const buscar = criarBusca(trechos), PADRAO = "Qual é o padrão final para MP2,5 na média de 24 horas?";

test("a busca em JavaScript acha os mesmos trechos, na mesma ordem, que a em Python", () => {
  assert.ok(gravadas.length > 15);
  for (const g of gravadas) assert.deepEqual(buscar(g.pergunta, g.dia).map(t => t.id), g.fontes, `${g.dia} ${g.pergunta}`);
});

test("a resposta muda com a norma em vigor no dia", () => {
  const responder = responderCom(buscar, gravadas);
  assert.match(responder({ pergunta: PADRAO, data: "2024-07-08" }).answer, /25 µg/);
  assert.match(responder({ pergunta: PADRAO, data: "2024-07-09" }).answer, /15 µg/);
  const nova = responder({ pergunta: "Quem fiscaliza o cumprimento da lei?", data: "2020-01-01" });
  assert.match(nova.answer, /não roda nesta página/);
  assert.equal(nova.sources.length, 5);
});

test("linha do tempo: a 491 valeu inteira até 08/07/2024 e segue em parte", () => {
  const normas = linhaDoTempo(trechos);
  assert.equal(normas.length, 7);
  assert.deepEqual(normas.find(n => n.sigla.includes("491")), { sigla: "Resolução CONAMA 491/2018", inicio: "2018-11-21", parcial: "2024-07-08", fim: null });
});
