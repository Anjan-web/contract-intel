import { api, ApiError } from "./api.js";
import { Viewer } from "./viewer.js";

const $ = (id) => document.getElementById(id);

// Build DOM from text nodes only: contract text is untrusted.
function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return node;
}

const SUGGESTIONS = [
  "How much notice is needed to terminate?",
  "Who pays whom, and when?",
  "Is there a cap on liability?",
  "What happens if either side breaches the contract?",
];

const state = {
  docs: [],
  currentId: null,
  tab: "terms",
  extraction: null,
  risks: null,
  running: new Set(), // document ids with an analysis in progress
  autoRun: new Set(), // uploaded here: analyse as soon as indexing finishes
  chats: new Map(),
  clearOpen: false,
  confirmDelete: null,
  pollTimer: null,
  docsTimer: null,
  docsDelay: 0,
  pollStarted: 0,
};

const viewer = new Viewer();
viewer.onChange = () => {};

/* ------------------------------------------------------------------ helpers */

const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const current = () => state.docs.find((d) => d.id === state.currentId) || null;

function statusText(doc) {
  if (doc.status === "ready") return "Ready";
  if (doc.status === "failed") return "Could not be read";
  return "Reading the document";
}

function pageLink(page, quote, label) {
  return h("button", {
    class: "linkish", type: "button",
    onclick: () => jump(page, quote),
  }, label || `Page ${page}`);
}

function jump(page, quote) {
  if (document.body.dataset.view !== "document" && window.matchMedia("(max-width: 1000px)").matches) {
    setView("document");
  }
  viewer.goTo(page, quote || null);
}

function setView(view) {
  document.body.dataset.view = view;
  document.querySelectorAll(".view-switch .btn").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.dataset.view === view));
  });
}

function quoteBlock(page, quote) {
  return h("button", {
    class: "quote", type: "button", title: "Show this in the document",
    onclick: () => jump(page, quote),
  }, h("mark", {}, quote));
}

/* ------------------------------------------------------------------ documents */

async function refreshDocs() {
  try {
    state.docs = await api.listDocuments();
  } catch (error) {
    showUploadNote(error.message);
    return;
  }
  renderRail();
  for (const doc of state.docs) {
    if (doc.status === "ready" && state.autoRun.has(doc.id)) {
      state.autoRun.delete(doc.id);
      if (doc.id === state.currentId) startAnalysis();
    }
  }
  // One timer only, backing off, so repeated calls can never stack up into several loops.
  clearTimeout(state.docsTimer);
  if (state.docs.some((d) => d.status === "uploaded" || d.status === "processing")) {
    state.docsDelay = Math.min((state.docsDelay || 1500) * 1.4, 10000);
    state.docsTimer = setTimeout(refreshDocs, state.docsDelay);
  } else {
    state.docsDelay = 0;
  }
  if (state.currentId && !current()) selectDoc(null);
  else renderHead();
}

function showUploadNote(message) {
  const note = $("upload-note");
  note.hidden = !message;
  note.textContent = message || "";
}

function renderRail() {
  const list = $("doc-list");
  list.replaceChildren(...state.docs.map((doc) => {
    const confirming = state.confirmDelete === doc.id;
    return h("li", { class: `doc-item${doc.id === state.currentId ? " current" : ""}` },
      h("button", { class: "doc-open", type: "button", onclick: () => selectDoc(doc.id) },
        h("span", { class: "doc-name", title: doc.filename, text: doc.filename }),
        h("span", { class: "doc-meta" },
          plural(doc.page_count, "page"), " · ",
          h("span", { class: doc.status === "failed" ? "bad" : "" }, statusText(doc))),
      ),
      h("button", {
        class: "doc-del", type: "button",
        "aria-label": confirming ? `Confirm delete ${doc.filename}` : `Delete ${doc.filename}`,
        onclick: () => onDelete(doc),
      }, confirming ? "Confirm" : "Delete"),
    );
  }));
  $("doc-empty").hidden = state.docs.length > 0;
}

async function onDelete(doc) {
  if (state.confirmDelete !== doc.id) {
    state.confirmDelete = doc.id;
    renderRail();
    setTimeout(() => { if (state.confirmDelete === doc.id) { state.confirmDelete = null; renderRail(); } }, 4000);
    return;
  }
  state.confirmDelete = null;
  try {
    await api.remove(doc.id);
  } catch (error) {
    showUploadNote(error.message);
    return;
  }
  state.chats.delete(doc.id);
  if (state.currentId === doc.id) selectDoc(null);
  refreshDocs();
}

async function upload(file) {
  showUploadNote("");
  if (!file) return;
  if (!/\.pdf$/i.test(file.name) && file.type !== "application/pdf") {
    showUploadNote("Only PDF files are supported.");
    return;
  }
  $("drop").disabled = true;
  try {
    const doc = await api.upload(file);
    state.autoRun.add(doc.id);
    await refreshDocs();
    selectDoc(doc.id);
  } catch (error) {
    if (error instanceof ApiError && error.status === 409 && error.detail && error.detail.document_id) {
      showUploadNote("You already uploaded this contract. Opening it.");
      await refreshDocs();
      selectDoc(error.detail.document_id);
    } else {
      showUploadNote(error.message);
    }
  } finally {
    $("drop").disabled = false;
    $("file-input").value = "";
  }
}

/* ------------------------------------------------------------------ samples and demo notice */

// Made-up contracts shipped with the app, each with a trap the checks should catch.
const SAMPLES = [
  { file: "consulting-insurance-trap.pdf", title: "Consulting agreement", note: "Insurance limits that look like a liability cap" },
  { file: "freelancer-one-sided.pdf", title: "Freelancer agreement", note: "Pay-when-paid, non-compete, uncapped indemnity" },
  { file: "saas-subscription.pdf", title: "SaaS subscription", note: "Automatic renewal and one-sided changes" },
];

async function useSample(sample, button) {
  button.disabled = true;
  try {
    const response = await fetch(`samples/${sample.file}`);
    if (!response.ok) throw new Error("Could not load the sample.");
    const blob = await response.blob();
    await upload(new File([blob], sample.file, { type: "application/pdf" }));
  } catch (error) {
    showUploadNote(error.message);
  } finally {
    button.disabled = false;
  }
}

function renderSamples() {
  const list = $("sample-list");
  list.replaceChildren(...SAMPLES.map((sample) => {
    const button = h("button", { class: "sample", type: "button" },
      h("strong", {}, sample.title), h("span", {}, sample.note));
    button.addEventListener("click", () => useSample(sample, button));
    return h("li", {}, button);
  }));
}

async function showDemoNotice() {
  try {
    const config = await api.config();
    if (!config.demo_mode) return;
    const pages = config.max_pages ? `, up to ${config.max_pages} pages` : "";
    const note = $("demo-note");
    note.textContent = `Public demo: please use the samples or non-confidential contracts (PDF up to ${config.max_upload_mb} MB${pages}).`;
    note.hidden = false;
  } catch { /* the notice is optional */ }
}

/* ------------------------------------------------------------------ selection */

function selectDoc(id) {
  stopPolling();
  state.currentId = id;
  state.extraction = null;
  state.risks = null;
  document.body.classList.remove("rail-open");
  if (id) history.replaceState(null, "", `#doc=${id}`);
  else history.replaceState(null, "", location.pathname);
  renderRail();
  renderHead();
  renderAll();
  const doc = current();
  if (!doc) { viewer.close(); return; }
  viewer.load(doc.id, api.fileUrl(doc.id));
  if (doc.status === "ready" && state.autoRun.has(doc.id)) {
    state.autoRun.delete(doc.id);
    startAnalysis();
  } else if (doc.status === "ready") {
    loadFindings();
  }
}

function renderHead() {
  const doc = current();
  $("no-doc").hidden = !!doc;
  $("findings-head").hidden = !doc;
  $("tabs").hidden = !doc;
  if (!doc) {
    for (const id of ["panel-terms", "panel-risks", "panel-ask"]) $(id).hidden = true;
    return;
  }
  $("doc-title").textContent = doc.filename;
  $("doc-title").title = doc.filename;
  $("doc-sub").textContent = plural(doc.page_count, "page");
  const running = state.running.has(doc.id);
  const button = $("run-btn");
  button.disabled = doc.status !== "ready" || running;
  button.textContent = hasResults() ? "Run again" : "Analyse contract";
  button.classList.toggle("primary", !hasResults());
  $("run-status").textContent = runStatus(doc, running);
  showTab(state.tab);
}

function hasResults() {
  const e = state.extraction, r = state.risks;
  return !!((e && e.fields.some((f) => f.status !== "pending")) || (r && r.risks.some((x) => x.status !== "pending")));
}

function progress() {
  const e = state.extraction, r = state.risks;
  const terms = e ? e.fields.filter((f) => f.status !== "pending").length : 0;
  const checks = r ? r.risks.filter((x) => x.status !== "pending").length : 0;
  return { terms, checks, termsTotal: e ? e.fields.length : 0, checksTotal: r ? r.risks.length : 0 };
}

function runStatus(doc, running) {
  if (doc.status === "failed") return doc.error || "This document could not be read.";
  if (doc.status !== "ready") return "Reading the document. This takes a few seconds.";
  if (running) {
    const p = progress();
    return `Reading the contract: ${p.terms} of ${p.termsTotal || 8} terms, ${p.checks} of ${p.checksTotal || 11} checks`;
  }
  if (state.extraction && state.extraction.complete && state.risks && state.risks.complete) return "Analysis complete.";
  if (hasResults()) return "Analysis is incomplete. Run it again to finish.";
  return "Not analysed yet.";
}

function showTab(tab) {
  state.tab = tab;
  const doc = current();
  document.querySelectorAll(".tab").forEach((t) => t.setAttribute("aria-selected", String(t.dataset.tab === tab)));
  $("panel-terms").hidden = !doc || tab !== "terms";
  $("panel-risks").hidden = !doc || tab !== "risks";
  $("panel-ask").hidden = !doc || tab !== "ask";
}

/* ------------------------------------------------------------------ analysis */

async function loadFindings() {
  const doc = current();
  if (!doc) return;
  const id = doc.id;
  try {
    const [extraction, risks] = await Promise.all([api.getExtraction(id), api.getRisks(id)]);
    if (state.currentId !== id) return;
    state.extraction = extraction;
    state.risks = risks;
  } catch (error) {
    if (state.currentId === id) $("run-status").textContent = error.message;
    return;
  }
  const complete = state.extraction.complete && state.risks.complete;
  if (complete) state.running.delete(id);
  const partial = hasResults() && !complete;
  renderHead();
  renderAll();
  const waiting = state.running.has(id) || (partial && Date.now() - state.pollStarted < 15 * 60 * 1000);
  if (waiting) schedulePoll();
  else if (partial) state.running.delete(id);
}

function schedulePoll() {
  if (!state.pollStarted) state.pollStarted = Date.now();
  clearTimeout(state.pollTimer);
  state.pollTimer = setTimeout(loadFindings, 2000);
}

function stopPolling() {
  clearTimeout(state.pollTimer);
  state.pollTimer = null;
  state.pollStarted = 0;
}

async function startAnalysis() {
  const doc = current();
  if (!doc || doc.status !== "ready") return;
  const id = doc.id;
  state.running.add(id);
  state.pollStarted = Date.now();
  state.extraction = null;
  state.risks = null;
  renderHead();
  try {
    await Promise.all([api.startExtraction(id), api.startRisks(id)]);
  } catch (error) {
    state.running.delete(id);
    $("run-status").textContent = error.message;
    renderHead();
    return;
  }
  loadFindings();
}

/* ------------------------------------------------------------------ key terms */

function renderTerms() {
  const panel = $("panel-terms");
  const data = state.extraction;
  if (!data) { panel.replaceChildren(emptyNote()); return; }
  const analysing = state.running.has(state.currentId);
  const rows = data.fields.map((f) => {
    const label = h("div", { class: "row-label", text: f.label });
    if (f.status === "pending") {
      return h("li", { class: "row" }, label,
        analysing ? h("div", { class: "skeleton", "aria-hidden": "true" }) : h("div", { class: "row-value none", text: "Not analysed yet" }));
    }
    if (f.status === "not_found") {
      return h("li", { class: "row" }, label, h("div", { class: "row-value none", text: "Not found in this contract" }));
    }
    if (f.status === "error") {
      return h("li", { class: "row" }, label, h("div", { class: "row-value none", text: "Could not be read. Run again to retry." }));
    }
    return h("li", { class: "row" }, label,
      h("div", { class: "row-value", text: f.value }),
      f.quote ? quoteBlock(f.page_number, f.quote) : null,
      h("div", { class: "row-foot" },
        f.page_number ? pageLink(f.page_number, f.quote) : null,
        f.grounded
          ? h("span", { class: "verified", text: "Verified in the text" })
          : h("span", { class: "unverified", text: "Not verified. Check the page." })));
  });
  panel.replaceChildren(h("ul", { class: "rows" }, rows));
}

function emptyNote() {
  const doc = current();
  const text = doc && doc.status !== "ready"
    ? "The document is being read."
    : "Choose Analyse contract to extract the key terms and check for risks.";
  return h("div", { class: "empty" }, h("p", { text }));
}

/* ------------------------------------------------------------------ risks */

function renderRisks() {
  const panel = $("panel-risks");
  const data = state.risks;
  const badge = $("risk-count");
  badge.textContent = "";
  badge.className = "count";
  if (!data) { panel.replaceChildren(emptyNote()); return; }
  const { high, medium, low } = data.summary;
  const total = high + medium + low;
  if (hasResults() && total > 0) {
    badge.textContent = String(total);
    if (high > 0) badge.classList.add("high");
  }
  const analysing = state.running.has(state.currentId);
  const findings = data.risks.filter((r) => r.status === "flagged" || r.status === "missing");
  const clear = data.risks.filter((r) => r.status === "clear");
  const pending = data.risks.filter((r) => r.status === "pending").length;
  const failed = data.risks.filter((r) => r.status === "error" || r.status === "unverified").length;
  const out = [];

  if (!hasResults() && !analysing) {
    panel.replaceChildren(emptyNote());
    return;
  }

  out.push(h("div", { class: "risk-summary" },
    summaryCell("high", high), summaryCell("medium", medium), summaryCell("low", low)));

  const order = { high: 0, medium: 1, low: 2 };
  findings.sort((a, b) => order[a.severity] - order[b.severity]);
  out.push(h("ul", { class: "rows" }, findings.map((r) =>
    h("li", { class: `row risk-row ${r.severity}` },
      h("div", { class: "risk-head" },
        h("span", { class: "name", text: r.label }),
        h("span", { class: `sev sev-${r.severity}`, text: `${capital(r.severity)} risk` })),
      r.explanation ? h("p", { class: "risk-expl", text: r.explanation }) : null,
      r.quote ? quoteBlock(r.page_number, r.quote) : null,
      h("div", { class: "row-foot" },
        r.status === "missing"
          ? h("span", { class: "quiet", text: "Searched every page. No such clause." })
          : (r.page_number ? pageLink(r.page_number, r.quote) : null),
        r.status === "flagged" ? (r.grounded
          ? h("span", { class: "verified", text: "Verified in the text" })
          : h("span", { class: "unverified", text: "Not verified. Check the page." })) : null)))));

  if (!findings.length && !analysing && pending === 0) {
    out.push(h("div", { class: "empty" }, h("p", { text: "Nothing needed attention." })));
  }

  if (clear.length) {
    const details = h("details", { class: "clear-list", ontoggle: (e) => { state.clearOpen = e.target.open; } },
      h("summary", { text: `No issue found (${clear.length})` }),
      h("ul", {}, clear.map((r) => h("li", {},
        h("span", { text: r.label }),
        r.page_number ? pageLink(r.page_number, r.quote, `Page ${r.page_number}`) : null))));
    if (state.clearOpen) details.open = true;
    out.push(details);
  }
  if (analysing && pending) {
    out.push(h("div", { class: "empty quiet" }, h("p", { text: `${plural(pending, "check")} still running` })));
  }
  if (failed && !analysing) {
    out.push(h("div", { class: "disclaimer", text: `${plural(failed, "check")} could not be confirmed and ${failed === 1 ? "is" : "are"} not shown.` }));
  }
  out.push(h("p", { class: "disclaimer", text: data.disclaimer }));
  panel.replaceChildren(...out);
}

function summaryCell(level, count) {
  return h("div", { class: `sev-${level}` }, h("b", { text: String(count) }), h("span", { text: level }));
}
const capital = (s) => s.charAt(0).toUpperCase() + s.slice(1);

/* ------------------------------------------------------------------ ask */

function chatFor(id) {
  if (!state.chats.has(id)) state.chats.set(id, []);
  return state.chats.get(id);
}

function renderAsk() {
  const panel = $("panel-ask");
  const doc = current();
  if (!doc) { panel.replaceChildren(); return; }
  const turns = chatFor(doc.id);
  const ready = doc.status === "ready";
  const thread = h("div", { class: "thread", id: "thread", role: "log", "aria-live": "polite" });
  if (!turns.length) {
    thread.append(h("div", { class: "chips" },
      h("p", { text: ready ? "Ask anything about this contract, for example:" : "Ask a question once the document is ready." }),
      ready ? SUGGESTIONS.map((s) => h("button", { class: "chip", type: "button", onclick: () => ask(s) }, s)) : null));
  }
  for (const turn of turns) thread.append(renderTurn(turn));

  const textarea = h("textarea", {
    id: "question", rows: "1", maxlength: "1000", placeholder: "Ask about this contract",
    "aria-label": "Your question",
    onkeydown: (event) => {
      if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); submitQuestion(); }
    },
    oninput: (event) => {
      event.target.style.height = "auto";
      event.target.style.height = `${Math.min(event.target.scrollHeight, 120)}px`;
    },
  });
  if (!ready) textarea.disabled = true;
  const busy = turns.some((t) => t.pending);
  const form = h("div", { class: "composer" }, textarea,
    h("button", { class: "btn primary", type: "button", id: "ask-btn", disabled: !ready || busy, onclick: submitQuestion }, "Ask"));
  panel.replaceChildren(thread, form);
  thread.scrollTop = thread.scrollHeight;
}

function renderTurn(turn) {
  const node = h("div", { class: `turn${turn.pending ? " wait" : ""}` }, h("p", { class: "q", text: turn.question }));
  if (turn.pending) {
    node.append(h("p", { class: "a", text: "Reading the contract. This can take up to a minute." }));
    return node;
  }
  if (turn.error) {
    node.append(h("p", { class: "a", text: turn.error }));
    return node;
  }
  const res = turn.result;
  if (res.status === "answered") {
    node.append(h("p", { class: "a", text: res.answer }));
    res.citations.forEach((c) => {
      node.append(h("span", { class: "pagelabel" }, pageLink(c.page_number, c.quote)), quoteBlock(c.page_number, c.quote));
    });
  } else if (res.status === "not_found") {
    node.append(h("p", { class: "a", text: "The contract does not seem to say." }));
    if (res.message) node.append(h("p", { class: "note", text: res.message }));
    if (res.pages_considered && res.pages_considered.length) {
      node.append(h("p", { class: "note" }, "Pages checked: ", res.pages_considered.map((p, i) => [i ? ", " : "", pageLink(p, null, String(p))])));
    }
  } else {
    node.append(h("p", { class: "a", text: "I could not back an answer with the contract's own words, so I am not giving one." }));
    if (res.message) node.append(h("p", { class: "note", text: res.message }));
  }
  return node;
}

function submitQuestion() {
  const box = $("question");
  if (!box) return;
  const value = box.value.trim();
  if (value) ask(value);
}

async function ask(question) {
  const doc = current();
  if (!doc) return;
  const turns = chatFor(doc.id);
  if (turns.some((t) => t.pending)) return;
  const turn = { question, pending: true };
  turns.push(turn);
  renderAsk();
  try {
    turn.result = await api.ask(doc.id, question);
  } catch (error) {
    turn.error = error.status === 502
      ? "The language model is not reachable. Check that Ollama is running."
      : error.message;
  }
  turn.pending = false;
  if (state.currentId === doc.id) renderAsk();
}

/* ------------------------------------------------------------------ wiring */

function renderAll() {
  renderTerms();
  renderRisks();
  renderAsk();
}

$("file-input").addEventListener("change", (e) => upload(e.target.files[0]));
$("drop").addEventListener("click", () => $("file-input").click());
const drop = $("drop");
["dragenter", "dragover"].forEach((name) => drop.addEventListener(name, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((name) => drop.addEventListener(name, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => upload(e.dataTransfer.files[0]));
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());

$("run-btn").addEventListener("click", startAnalysis);
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => showTab(t.dataset.tab)));
document.querySelectorAll(".view-switch .btn").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
$("rail-toggle").addEventListener("click", () => document.body.classList.toggle("rail-open"));

(async function init() {
  renderSamples();
  showDemoNotice();
  await refreshDocs();
  const match = location.hash.match(/doc=([0-9a-f-]{36})/i);
  if (match && state.docs.some((d) => d.id === match[1])) selectDoc(match[1]);
  else if (state.docs.length === 1) selectDoc(state.docs[0].id);
  else renderHead();
})();
