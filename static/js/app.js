/* ==========================================================================
   Text Summarization Using NLP - front-end controller
   Plain ES2020, no build step, no framework.
   ========================================================================== */
(function () {
  "use strict";

  // ---------------------------------------------------------------- helpers
  const $ = (id) => document.getElementById(id);

  const state = {
    tab: "paste",
    length: "medium",
    format: "paragraph",
    engine: "auto",
    file: null,
    result: null,
    busy: false,
  };

  const el = {
    themeToggle: $("themeToggle"),
    engineBadge: $("engineBadge"),
    engineBadgeText: $("engineBadgeText"),
    inputText: $("inputText"),
    inputStats: $("inputStats"),
    sampleButton: $("sampleButton"),
    clearButton: $("clearButton"),
    dropzone: $("dropzone"),
    fileInput: $("fileInput"),
    fileCard: $("fileCard"),
    fileName: $("fileName"),
    fileSize: $("fileSize"),
    removeFile: $("removeFile"),
    lengthGroup: $("lengthGroup"),
    formatGroup: $("formatGroup"),
    engineSelect: $("engineSelect"),
    summarizeButton: $("summarizeButton"),
    hint: $("hint"),
    outputActions: $("outputActions"),
    copyButton: $("copyButton"),
    downloadButton: $("downloadButton"),
    stateEmpty: $("stateEmpty"),
    stateLoading: $("stateLoading"),
    stateError: $("stateError"),
    stateResult: $("stateResult"),
    loadingText: $("loadingText"),
    errorText: $("errorText"),
    retryButton: $("retryButton"),
    summaryBody: $("summaryBody"),
    warnings: $("warnings"),
    keywordsWrap: $("keywordsWrap"),
    keywords: $("keywords"),
    stats: $("stats"),
    toast: $("toast"),
  };

  function escapeHtml(value) {
    const div = document.createElement("div");
    div.textContent = value;
    return div.innerHTML;
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(0) + " KB";
    return (bytes / 1024 / 1024).toFixed(1) + " MB";
  }

  let toastTimer = null;
  function toast(message) {
    el.toast.textContent = message;
    el.toast.hidden = false;
    requestAnimationFrame(() => el.toast.classList.add("is-visible"));
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      el.toast.classList.remove("is-visible");
      setTimeout(() => { el.toast.hidden = true; }, 220);
    }, 2400);
  }

  // ------------------------------------------------------------------ theme
  function initTheme() {
    const saved = localStorage.getItem("ts-theme");
    const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    document.documentElement.dataset.theme = saved || (prefersDark ? "dark" : "light");
  }

  el.themeToggle.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("ts-theme", next);
  });

  // ------------------------------------------------------------------- tabs
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      state.tab = tab.dataset.tab;
      document.querySelectorAll(".tab").forEach((other) => {
        const active = other === tab;
        other.classList.toggle("is-active", active);
        other.setAttribute("aria-selected", String(active));
      });
      const paste = state.tab === "paste";
      $("panelPaste").classList.toggle("is-active", paste);
      $("panelPaste").hidden = !paste;
      $("panelUpload").classList.toggle("is-active", !paste);
      $("panelUpload").hidden = paste;
    });
  });

  // ------------------------------------------------------- segmented groups
  function wireSegmented(group, key) {
    group.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-value]");
      if (!button) return;
      state[key] = button.dataset.value;
      group.querySelectorAll("button").forEach((other) => {
        const active = other === button;
        other.classList.toggle("is-active", active);
        other.setAttribute("aria-checked", String(active));
      });
    });
  }
  wireSegmented(el.lengthGroup, "length");
  wireSegmented(el.formatGroup, "format");

  el.engineSelect.addEventListener("change", () => {
    state.engine = el.engineSelect.value;
  });

  // -------------------------------------------------------------- text area
  function updateInputStats() {
    const text = el.inputText.value;
    const words = text.trim() ? text.trim().split(/\s+/).length : 0;
    el.inputStats.textContent =
      `${words.toLocaleString()} words · ${text.length.toLocaleString()} characters`;
  }

  el.inputText.addEventListener("input", updateInputStats);

  el.clearButton.addEventListener("click", () => {
    el.inputText.value = "";
    updateInputStats();
    el.inputText.focus();
  });

  const SAMPLE_TEXT = [
    "Natural language processing sits at the meeting point of linguistics, computer science and artificial intelligence, and its central concern is giving machines a workable grasp of human language. For most of its history the field relied on hand-written rules: a linguist would encode grammar, a programmer would turn that grammar into code, and the resulting system would work tolerably well on the narrow slice of language its authors had anticipated and poorly on everything else.",
    "The statistical turn of the 1990s changed the premise. Instead of telling a machine what language is, researchers began showing it large quantities of text and letting it infer the regularities itself. Probabilistic models of translation, part-of-speech tagging and parsing consistently outperformed their rule-based predecessors, and the lesson generalised: data plus a learning algorithm beat intuition plus a rule book.",
    "Neural networks deepened that lesson. Word embeddings showed that meaning could be represented as position in a high-dimensional space, where words used in similar contexts end up near one another. Recurrent networks could carry information across a sentence, though they struggled to hold onto it across a paragraph. The transformer architecture, introduced in 2017, removed that bottleneck with an attention mechanism that lets every word attend directly to every other word, no matter how far apart they sit.",
    "Summarisation is one of the clearest tests of whether a system has understood a text rather than merely processed it. Extractive methods sidestep understanding: they score the sentences already present and return the highest-ranked ones, which guarantees factual fidelity but often produces disjointed output. Abstractive methods generate new sentences, which reads far more naturally and can compress several related points into one clause, at the cost of occasionally asserting something the source never said.",
    "Modern practice frequently combines the two. A retrieval or ranking step narrows a long document to its most relevant passages, and a generative model then rewrites that reduced material into fluent prose. The hybrid keeps the factual anchoring of extraction while recovering the readability of generation, and it scales to documents far longer than any single model context window would allow.",
  ].join("\n\n");

  el.sampleButton.addEventListener("click", () => {
    el.inputText.value = SAMPLE_TEXT;
    updateInputStats();
    toast("Sample text loaded");
  });

  // -------------------------------------------------------------- drag/drop
  function acceptFile(file) {
    if (!file) return;
    const allowed = [".txt", ".md", ".pdf", ".docx"];
    const extension = "." + (file.name.split(".").pop() || "").toLowerCase();
    if (!allowed.includes(extension)) {
      toast(`Unsupported file type: ${extension}`);
      return;
    }
    state.file = file;
    el.fileName.textContent = file.name;
    el.fileSize.textContent = formatBytes(file.size);
    el.fileCard.hidden = false;
    el.dropzone.hidden = true;
  }

  el.dropzone.addEventListener("click", () => el.fileInput.click());
  el.dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      el.fileInput.click();
    }
  });
  el.fileInput.addEventListener("change", (event) => acceptFile(event.target.files[0]));

  ["dragenter", "dragover"].forEach((name) =>
    el.dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      el.dropzone.classList.add("is-dragover");
    })
  );
  ["dragleave", "drop"].forEach((name) =>
    el.dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      el.dropzone.classList.remove("is-dragover");
    })
  );
  el.dropzone.addEventListener("drop", (event) => {
    acceptFile(event.dataTransfer.files[0]);
  });

  el.removeFile.addEventListener("click", () => {
    state.file = null;
    el.fileInput.value = "";
    el.fileCard.hidden = true;
    el.dropzone.hidden = false;
  });

  // ------------------------------------------------------------- view state
  function showState(name) {
    el.stateEmpty.hidden = name !== "empty";
    el.stateLoading.hidden = name !== "loading";
    el.stateError.hidden = name !== "error";
    el.stateResult.hidden = name !== "result";
    el.outputActions.hidden = name !== "result";
  }

  const LOADING_MESSAGES = [
    "Reading your text…",
    "Splitting it into sections…",
    "Finding the main points…",
    "Writing the summary…",
    "Polishing the wording…",
  ];
  let loadingTimer = null;

  function startLoadingMessages() {
    let index = 0;
    el.loadingText.textContent = LOADING_MESSAGES[0];
    loadingTimer = setInterval(() => {
      index = Math.min(index + 1, LOADING_MESSAGES.length - 1);
      el.loadingText.textContent = LOADING_MESSAGES[index];
    }, 2600);
  }

  function stopLoadingMessages() {
    clearInterval(loadingTimer);
    loadingTimer = null;
  }

  function setBusy(busy) {
    state.busy = busy;
    el.summarizeButton.disabled = busy;
    el.summarizeButton.classList.toggle("is-busy", busy);
    el.summarizeButton.querySelector(".button-label").textContent =
      busy ? "Summarizing…" : "Summarize";
  }

  // ---------------------------------------------------------------- render
  function renderSummary(summary, format) {
    if (format === "bullets") {
      const items = summary
        .split("\n")
        .map((line) => line.replace(/^[-*]\s*/, "").trim())
        .filter(Boolean);
      el.summaryBody.innerHTML =
        "<ul>" + items.map((item) => `<li>${escapeHtml(item)}</li>`).join("") + "</ul>";
    } else {
      const paragraphs = summary.split(/\n{2,}/).filter((p) => p.trim());
      el.summaryBody.innerHTML = paragraphs
        .map((p) => `<p>${escapeHtml(p.trim())}</p>`)
        .join("");
    }
  }

  function renderStats(data) {
    const s = data.stats;
    const engineLabel = data.engine === "abstractive" ? "Abstractive" : "Extractive";
    const rows = [
      ["Original", s.original_word_count.toLocaleString() + " words"],
      ["Summary", s.summary_word_count.toLocaleString() + " words"],
      ["Reduced by", Math.round(s.compression_ratio * 100) + "%"],
      ["Reading time", s.summary_reading_time_minutes + " min"],
      ["Engine", engineLabel],
      ["Took", s.duration_seconds + "s"],
    ];
    el.stats.innerHTML = rows
      .map(
        ([label, value]) =>
          `<div class="stat"><dt>${escapeHtml(label)}</dt><dd>${escapeHtml(
            String(value)
          )}</dd></div>`
      )
      .join("");
  }

  function renderResult(data) {
    state.result = data;
    renderSummary(data.summary, data.output_format);
    renderStats(data);

    const warnings = data.warnings || [];
    el.warnings.hidden = warnings.length === 0;
    el.warnings.innerHTML = warnings
      .map((text) => `<div class="warning-item">${escapeHtml(text)}</div>`)
      .join("");

    const keywords = data.keywords || [];
    el.keywordsWrap.hidden = keywords.length === 0;
    el.keywords.innerHTML = keywords
      .map((word) => `<span class="chip">${escapeHtml(word)}</span>`)
      .join("");

    showState("result");
  }

  // ------------------------------------------------------------------ fetch
  async function readError(response) {
    try {
      const body = await response.json();
      if (typeof body.detail === "string") return body.detail;
      if (Array.isArray(body.detail) && body.detail.length) {
        return body.detail[0].msg || JSON.stringify(body.detail[0]);
      }
      return JSON.stringify(body);
    } catch {
      return `Request failed with status ${response.status}.`;
    }
  }

  async function summarize() {
    if (state.busy) return;

    const usingFile = state.tab === "upload";
    const text = el.inputText.value.trim();

    if (usingFile && !state.file) {
      toast("Choose a document first");
      return;
    }
    if (!usingFile && !text) {
      toast("Paste some text first");
      return;
    }

    setBusy(true);
    showState("loading");
    startLoadingMessages();

    try {
      let response;
      if (usingFile) {
        const form = new FormData();
        form.append("file", state.file);
        form.append("length", state.length);
        form.append("engine", state.engine);
        form.append("output_format", state.format);
        response = await fetch("/api/summarize/file", { method: "POST", body: form });
      } else {
        response = await fetch("/api/summarize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text,
            length: state.length,
            engine: state.engine,
            output_format: state.format,
          }),
        });
      }

      if (!response.ok) throw new Error(await readError(response));
      renderResult(await response.json());
    } catch (error) {
      el.errorText.textContent = error.message || "Could not reach the server.";
      showState("error");
    } finally {
      stopLoadingMessages();
      setBusy(false);
    }
  }

  el.summarizeButton.addEventListener("click", summarize);
  el.retryButton.addEventListener("click", summarize);

  // Ctrl/Cmd + Enter submits from the textarea.
  el.inputText.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      summarize();
    }
  });

  // ---------------------------------------------------------- copy/download
  el.copyButton.addEventListener("click", async () => {
    if (!state.result) return;
    try {
      await navigator.clipboard.writeText(state.result.summary);
      toast("Summary copied");
    } catch {
      toast("Could not copy to clipboard");
    }
  });

  el.downloadButton.addEventListener("click", () => {
    if (!state.result) return;
    const data = state.result;
    const s = data.stats;
    const lines = [
      "SUMMARY",
      "=======",
      "",
      data.summary,
      "",
      "---",
      `Engine:        ${data.engine}`,
      `Length preset: ${data.length_preset}`,
      `Original:      ${s.original_word_count} words`,
      `Summary:       ${s.summary_word_count} words`,
      `Reduced by:    ${Math.round(s.compression_ratio * 100)}%`,
      `Generated:     ${new Date().toISOString()}`,
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `summary-${Date.now()}.txt`;
    anchor.click();
    URL.revokeObjectURL(url);
    toast("Summary downloaded");
  });

  // ----------------------------------------------------------------- health
  async function checkHealth() {
    try {
      const response = await fetch("/api/health");
      if (!response.ok) throw new Error("unhealthy");
      const health = await response.json();

      if (health.active_engine === "abstractive") {
        el.engineBadge.className = "engine-badge is-ready";
        el.engineBadgeText.textContent = "Abstractive ready";
        el.hint.textContent = health.abstractive_model_loaded
          ? "Model loaded and ready."
          : "The first run loads the model, which can take a minute.";
      } else {
        el.engineBadge.className = "engine-badge is-fallback";
        el.engineBadgeText.textContent = "Extractive mode";
        el.hint.textContent =
          "Running in extractive mode: key sentences are selected, not rewritten. " +
          "Install torch and transformers for abstractive summaries.";
      }
    } catch {
      el.engineBadge.className = "engine-badge is-down";
      el.engineBadgeText.textContent = "Server unreachable";
      el.hint.textContent = "Could not reach the API. Is the server running?";
    }
  }

  // ----------------------------------------------------------- header lift
  // Adds a shadow to the sticky header once the page has scrolled, so the
  // content clearly passes beneath it. Purely visual: nothing else reads
  // this class.
  function initHeaderLift() {
    const header = document.querySelector(".site-header");
    if (!header) return;
    const sync = () => header.classList.toggle("is-scrolled", window.scrollY > 4);
    window.addEventListener("scroll", sync, { passive: true });
    sync();
  }

  // ------------------------------------------------------------------- init
  initTheme();
  initHeaderLift();
  updateInputStats();
  showState("empty");
  checkHealth();
})();
