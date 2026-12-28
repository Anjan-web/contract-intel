// PDF viewer with "evidence" highlighting: show a page and mark the exact quoted words.
import * as pdfjs from "./vendor/pdf.min.mjs";

pdfjs.GlobalWorkerOptions.workerSrc = new URL("./vendor/pdf.worker.min.mjs", import.meta.url).href;
const FONT_URL = new URL("./vendor/standard_fonts/", import.meta.url).href;

const $ = (id) => document.getElementById(id);

// Same idea as the server's check: compare words only, ignoring case, spacing and punctuation.
function normChar(ch) {
  return ch.normalize("NFKC").toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
}

export function splitQuote(quote) {
  return quote
    .split(/\s*(?:\.\.\.|\u2026)\s*/)
    .map((part) => part.trim())
    .filter((part) => part.length > 0);
}

export class Viewer {
  constructor() {
    this.pdf = null;
    this.docId = null;
    this.pageNumber = 1;
    this.pending = null; // quote waiting to be highlighted
    this.renderToken = 0;
    this.hops = 0;
    this.task = null;
    this.onChange = () => {};
    this.onMessage = () => {};
    new ResizeObserver(() => this.#refit()).observe($("viewer-scroll"));
    $("prev").addEventListener("click", () => this.goTo(this.pageNumber - 1));
    $("next").addEventListener("click", () => this.goTo(this.pageNumber + 1));
    document.addEventListener("keydown", (event) => {
      if (event.target.closest && event.target.closest("input, textarea")) return;
      if (!this.pdf || !event.altKey) return;
      if (event.key === "ArrowLeft") this.goTo(this.pageNumber - 1);
      if (event.key === "ArrowRight") this.goTo(this.pageNumber + 1);
    });
  }

  get loadedId() { return this.docId; }

  async load(docId, url) {
    if (this.docId === docId && this.pdf) return;
    this.close();
    this.docId = docId;
    $("viewer-empty").hidden = true;
    $("viewer-bar").hidden = false;
    $("viewer-msg").textContent = "Loading the document";
    try {
      const task = pdfjs.getDocument({ url, standardFontDataUrl: FONT_URL });
      this.loadingTask = task;
      const pdf = await task.promise;
      if (this.docId !== docId) return; // user switched away while loading
      this.pdf = pdf;
      this.pageNumber = 1;
      $("viewer-msg").textContent = "";
      await this.#render();
    } catch (error) {
      if (this.docId !== docId) return;
      this.pdf = null;
      $("page-wrap").hidden = true;
      $("viewer-empty").hidden = false;
      $("viewer-empty").textContent = "The original file could not be shown. The findings still work.";
      $("viewer-msg").textContent = "";
      console.error(error);
    }
  }

  close() {
    this.renderToken += 1;
    if (this.task) { try { this.task.cancel(); } catch { /* ignore */ } }
    // Freeing the old file is best effort: it must never stop the next document from opening.
    try { if (this.loadingTask) this.loadingTask.destroy(); } catch { /* ignore */ }
    this.loadingTask = null;
    this.pdf = null;
    this.docId = null;
    this.pending = null;
    $("page-wrap").hidden = true;
    $("viewer-bar").hidden = true;
    $("viewer-empty").hidden = false;
    $("viewer-empty").textContent = "The contract appears here. Select any finding to see the exact words highlighted.";
  }

  async goTo(page, quote = null) {
    if (!this.pdf) return;
    const target = Math.min(Math.max(1, page), this.pdf.numPages);
    this.pending = quote;
    this.hops = 0;
    this.start = target;
    if (target === this.pageNumber && $("page-wrap").dataset.page === String(target)) {
      this.#applyPending();
      return;
    }
    this.pageNumber = target;
    await this.#render();
  }

  async #refit() {
    if (!this.pdf) return;
    const width = $("viewer-scroll").clientWidth;
    if (Math.abs(width - (this.lastWidth || 0)) < 4) return;
    this.pending = this.currentQuote || null;
    this.hops = 2; // after a resize, stay on the page being shown
    this.start = this.pageNumber;
    await this.#render();
  }

  async #render() {
    const pdf = this.pdf;
    if (!pdf) return;
    const token = ++this.renderToken;
    if (this.task) { try { this.task.cancel(); } catch { /* ignore */ } }

    const page = await pdf.getPage(this.pageNumber);
    if (token !== this.renderToken) return;

    const holder = $("viewer-scroll");
    const available = Math.max(280, holder.clientWidth - 32);
    this.lastWidth = holder.clientWidth;
    const base = page.getViewport({ scale: 1 });
    const scale = Math.min(available / base.width, 2.2);
    const viewport = page.getViewport({ scale });
    const ratio = window.devicePixelRatio || 1;

    const canvas = $("canvas");
    canvas.width = Math.floor(viewport.width * ratio);
    canvas.height = Math.floor(viewport.height * ratio);
    canvas.style.width = `${Math.floor(viewport.width)}px`;
    canvas.style.height = `${Math.floor(viewport.height)}px`;
    const wrap = $("page-wrap");
    wrap.hidden = false;
    wrap.dataset.page = String(this.pageNumber);
    $("hl-layer").replaceChildren();

    const context = canvas.getContext("2d");
    const transform = ratio === 1 ? null : [ratio, 0, 0, ratio, 0, 0];
    this.task = page.render({ canvasContext: context, viewport, transform });
    const textLayer = $("text-layer");
    textLayer.replaceChildren();
    textLayer.style.setProperty("--total-scale-factor", String(scale));
    textLayer.style.setProperty("--scale-factor", String(scale));
    textLayer.style.width = canvas.style.width;
    textLayer.style.height = canvas.style.height;
    const layer = new pdfjs.TextLayer({
      textContentSource: page.streamTextContent(),
      container: textLayer,
      viewport,
    });
    try {
      await Promise.all([this.task.promise, layer.render()]);
    } catch (error) {
      if (error && error.name === "RenderingCancelledException") return;
      throw error;
    }
    if (token !== this.renderToken) return;

    $("pageno").textContent = `Page ${this.pageNumber} of ${pdf.numPages}`;
    $("prev").disabled = this.pageNumber <= 1;
    $("next").disabled = this.pageNumber >= pdf.numPages;
    this.onChange(this.pageNumber);
    this.#applyPending();
  }

  #applyPending() {
    const quote = this.pending;
    this.currentQuote = quote;
    this.pending = null;
    $("hl-layer").replaceChildren();
    $("viewer-msg").textContent = "";
    if (!quote) return;
    const rects = this.#findRects(quote);
    if (!rects.length) {
      // A cited chunk starts on the cited page but can run onto the next ones, so look ahead.
      if (this.hops < 2 && this.pageNumber < this.pdf.numPages) {
        this.hops += 1;
        this.pageNumber += 1;
        this.pending = quote;
        this.#render();
        return;
      }
      // Give up: show the page that was cited, and say so.
      if (this.hops > 0 && this.start && this.start !== this.pageNumber) {
        this.pageNumber = this.start;
        this.hops = 0;
        this.#render().then(() => {
          $("viewer-msg").textContent = "Could not mark the exact words on this page.";
        });
        return;
      }
      $("viewer-msg").textContent = "Could not mark the exact words on this page.";
      return;
    }
    const layer = $("hl-layer");
    for (const rect of rects) {
      const div = document.createElement("div");
      div.className = "hl pulse";
      div.style.left = `${rect.left}px`;
      div.style.top = `${rect.top}px`;
      div.style.width = `${rect.width}px`;
      div.style.height = `${rect.height}px`;
      layer.appendChild(div);
    }
    const top = Math.min(...rects.map((r) => r.top));
    const holder = $("viewer-scroll");
    const wrapTop = $("page-wrap").offsetTop;
    holder.scrollTo({ top: Math.max(0, wrapTop + top - holder.clientHeight / 3), behavior: "smooth" });
  }

  // Build one searchable string from the text layer, remembering where each character came from.
  #index() {
    const spans = Array.from($("text-layer").querySelectorAll("span")).filter(
      (span) => span.firstChild && span.firstChild.nodeType === Node.TEXT_NODE && !span.classList.contains("markedContent")
    );
    let text = "";
    const origin = [];
    spans.forEach((span, si) => {
      const value = span.firstChild.nodeValue || "";
      for (let ci = 0; ci < value.length; ci += 1) {
        const piece = normChar(value[ci]);
        for (let k = 0; k < piece.length; k += 1) { text += piece[k]; origin.push([si, ci]); }
      }
    });
    return { spans, text, origin };
  }

  #findRects(quote) {
    const { spans, text, origin } = this.#index();
    const wrapBox = $("page-wrap").getBoundingClientRect();
    const ranges = [];
    let from = 0;
    for (const part of splitQuote(quote)) {
      const needle = Array.from(part).map(normChar).join("");
      if (needle.length < 3) continue;
      let start = text.indexOf(needle, from);
      let end = start + needle.length;
      if (start < 0 && needle.length > 60) {
        // Wording differs slightly (hyphenation, ligatures): anchor on the first and last words.
        const head = text.indexOf(needle.slice(0, 30), from);
        const tail = head < 0 ? -1 : text.indexOf(needle.slice(-30), head);
        if (head >= 0 && tail >= 0 && tail + 30 - head < needle.length * 1.6) {
          start = head;
          end = tail + 30;
        }
      }
      if (start < 0) continue;
      ranges.push([start, end]);
      from = end;
    }
    const rects = [];
    for (const [start, end] of ranges) {
      let si = origin[start][0];
      const last = origin[end - 1][0];
      for (; si <= last; si += 1) {
        const span = spans[si];
        const length = span.firstChild.nodeValue.length;
        const first = si === origin[start][0] ? origin[start][1] : 0;
        const stop = si === last ? origin[end - 1][1] + 1 : length;
        const range = document.createRange();
        range.setStart(span.firstChild, first);
        range.setEnd(span.firstChild, Math.min(stop, length));
        for (const box of range.getClientRects()) {
          if (box.width < 1 || box.height < 1) continue;
          rects.push({
            left: box.left - wrapBox.left,
            top: box.top - wrapBox.top,
            width: box.width,
            height: box.height,
          });
        }
      }
    }
    return rects;
  }
}
