// Deixa a tela funcionar no GitHub Pages, sem servidor. A busca roda de verdade no navegador: o mesmo BM25
// de retrievers.py (rank_bm25) sobre os mesmos trechos. As respostas do modelo foram gravadas por gravar.py.
const VAZIAS = new Set(("a o as os de da do das dos e em no na nos nas um uma uns umas por para pelo pela com sem que " +
  "qual quais se ao aos à às é ou como seu sua seus suas segundo").split(" "));
const separar = texto => (texto.toLowerCase().normalize("NFKD").replace(/[^\x00-\x7f]/g, "").match(/[a-z0-9]+/g) ?? []).filter(t => !VAZIAS.has(t));
const diaBr = d => d.split("-").reverse().join("/");

function criarBusca(trechos, K1 = 1.5, B = 0.75, EPSILON = 0.25) {
  const docs = trechos.map(t => {
    const termos = separar(`${t.sigla} ${t.label} ${t.text}`), vezes = new Map();
    for (const x of termos) vezes.set(x, (vezes.get(x) ?? 0) + 1);
    return { vezes, tamanho: termos.length };
  });
  const media = docs.reduce((s, d) => s + d.tamanho, 0) / docs.length, em = new Map(), peso = new Map();
  for (const d of docs) for (const x of d.vezes.keys()) em.set(x, (em.get(x) ?? 0) + 1);
  let soma = 0;
  for (const [x, n] of em) { const idf = Math.log(docs.length - n + 0.5) - Math.log(n + 0.5); peso.set(x, idf); soma += idf; }
  for (const [x, idf] of peso) if (idf < 0) peso.set(x, EPSILON * soma / em.size); // palavra comum demais pesa pouco, nunca negativo

  return (pergunta, dia, k = 5) => {
    const termos = separar(pergunta);
    return trechos
      .map((trecho, i) => ({ trecho, pontos: termos.reduce((s, x) => {
        const f = docs[i].vezes.get(x) ?? 0;
        return s + (peso.get(x) ?? 0) * f * (K1 + 1) / (f + K1 * (1 - B + B * docs[i].tamanho / media));
      }, 0) }))
      .filter(({ trecho: t, pontos }) => pontos > 0 && t.vigencia_inicio <= dia && (!t.vigencia_fim || dia <= t.vigencia_fim))
      .sort((a, b) => b.pontos - a.pontos).slice(0, k).map(x => x.trecho);
  };
}

/** Uma linha por norma, como em web.py. */
function linhaDoTempo(trechos) {
  const porNorma = Map.groupBy(trechos, t => t.doc_id);
  return [...porNorma.values()].map(ts => {
    const [primeiro, ...resto] = [...new Set(ts.map(t => t.vigencia_fim ?? null))].sort((a, b) => (a ?? "9999") < (b ?? "9999") ? -1 : 1);
    return { sigla: ts[0].sigla, inicio: ts[0].vigencia_inicio, parcial: resto.length ? primeiro : null, fim: resto.length ? resto.at(-1) : primeiro };
  });
}

function responderCom(buscar, gravadas) {
  return ({ pergunta, data }) => {
    const achados = buscar(pergunta, data), ids = achados.map(t => t.id).join();
    const gravada = gravadas.find(g => g.pergunta.toLowerCase() === pergunta.trim().toLowerCase() && g.fontes.join() === ids);
    const nota = !achados.length ? "Nenhum trecho em vigor nesse dia fala disso."
      : gravada ? gravada.resposta + (gravada.dia === data ? "" : `\n\n(Resposta gravada para ${diaBr(gravada.dia)}. No dia escolhido, a busca acha os mesmos trechos.)`)
      : "A busca achou os trechos ao lado, todos em vigor nesse dia. Para escrever a resposta é preciso o modelo, que não roda nesta página. As perguntas sugeridas têm resposta gravada.";
    return { answer: nota, sources: achados.map(t => ({ id: t.id, title: `${t.sigla}, ${t.label}`, url: t.url, text: t.text,
      vigencia: t.vigencia_fim ? `em vigor de ${diaBr(t.vigencia_inicio)} a ${diaBr(t.vigencia_fim)}` : `em vigor desde ${diaBr(t.vigencia_inicio)}` })) };
  };
}
const lerLinhas = texto => texto.trim().split("\n").map(l => JSON.parse(l));

if (typeof window === "undefined") module.exports = { criarBusca, linhaDoTempo, responderCom, lerLinhas };
else {
  const pronto = Promise.all([fetch("rag_chunks.jsonl").then(r => r.text()), fetch("respostas.json").then(r => r.json())])
    .then(([linhas, gravadas]) => { const trechos = lerLinhas(linhas); return { trechos, gravadas, responder: responderCom(criarBusca(trechos), gravadas) }; });
  window.fetch = async (url, init) => {
    const { trechos, responder } = await pronto;
    if (url === "/normas") return new Response(JSON.stringify(linhaDoTempo(trechos)));
    await new Promise(r => setTimeout(r, 500));
    return new Response(JSON.stringify(responder(JSON.parse(init.body))));
  };
  addEventListener("DOMContentLoaded", async () => {
    document.body.insertAdjacentHTML("afterbegin",
      `<style>.demo{padding:9px max(3vw,16px);background:#0b2a3a;color:#fff;font-size:15px}.demo a{color:#8fdcff;font-weight:600}
      .sugestoes{display:flex;flex-wrap:wrap;gap:8px;margin:-12px 0 28px}.sugestoes button{border:1px solid #86a9b9;border-radius:8px;background:#fff;min-height:38px;padding:5px 12px;font-size:15px;text-align:left;cursor:pointer}.sugestoes button:hover{background:#e8f4fb}</style>
      <p class="demo">Demonstração no navegador: a busca roda aqui mesmo e as respostas foram gravadas do modelo local.
      <a href="https://github.com/LucasBetioli123/norma-vigente">Ver o código</a></p>`);
    const form = document.querySelector("#pergunta"), sugestoes = document.createElement("div");
    sugestoes.className = "sugestoes";
    form.after(sugestoes);
    for (const texto of new Set((await pronto).gravadas.map(g => g.pergunta))) {
      const b = document.createElement("button");
      b.textContent = texto; b.onclick = () => { form.p.value = texto; form.requestSubmit(); };
      sugestoes.append(b);
    }
    form.requestSubmit(); // já abre com a pergunta padrão respondida
  });
}
