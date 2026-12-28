// Good Pages labelling page. Every piece of run data goes in with textContent: never innerHTML.
"use strict";

const KEY_INFO = {
  label_pick_fit: { name: "Pick fit", kind: "scale", help: "Do the three picks fit the history (and the Ask), with true, specific reasons?" },
  label_discuss_depth: { name: "Discuss depth", kind: "scale", help: "Engages with the book or the reader's words, specific, good follow-up, natural voice." },
  label_spoiler_safe: { name: "Spoiler safe", kind: "yesno", help: "Nothing past the spoiler limit; in grounded mode no invented plot." },
  label_recap_tone: { name: "Recap tone", kind: "scale", help: "Warm and celebratory without gushing, specific, no clichés, varied openings." },
};
const SCALE_WORDS = { 1: "poor", 2: "weak", 3: "fine", 4: "good", 5: "excellent" };

const state = { runs: [], index: 0, view: null, form: {}, saving: false };
const $ = (id) => document.getElementById(id);

function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") node.className = v;
    else node.setAttribute(k, v);
  }
  for (const child of children) {
    if (child === null || child === undefined || child === false) continue;
    node.append(typeof child === "string" || typeof child === "number" ? document.createTextNode(String(child)) : child);
  }
  return node;
}

function text(value) {
  return value === null || value === undefined ? "" : String(value);
}

function dl(rows) {
  const list = el("dl");
  for (const [label, value] of rows) {
    if (value === null || value === undefined || value === "") continue;
    list.append(el("dt", {}, label), el("dd", {}, text(value)));
  }
  return list;
}

function tag(label, cls) {
  return el("span", { class: "tag " + (cls || "") }, label);
}

async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || response.statusText);
  return body;
}

// --- rendering ---

function renderAsked(view) {
  const box = $("asked");
  box.replaceChildren();
  const a = view.asked || {};
  if (view.kind === "picks") {
    box.append(dl([["Trigger", a.trigger], ["Ask", a.ask]]));
    const h = a.history || {};
    box.append(el("h3", {}, "History the agent read"), el("p", { class: "muted" }, text(h.summary)));
    if ((h.recent || []).length) {
      box.append(el("ul", {}, ...h.recent.map((b) =>
        el("li", {}, text(b.title), b.author ? " by " + b.author : "",
          b.status ? tag(b.status) : null, b.rating ? " " + b.rating : ""))));
    }
  } else if (view.kind === "discuss") {
    box.append(dl([
      ["Book", a.title],
      ["Author", a.author],
      ["Published", a.firstPublishYear],
      ["Spoiler limit", text(a.limit) + "%"],
      ["Mode", a.mode],
    ]));
    if ((a.history || []).length) {
      box.append(el("h3", {}, "Saved discussion (latest)"));
      for (const m of a.history) box.append(el("div", { class: "quote" }, text(m.role) + ": " + text(m.text)));
    }
    box.append(el("h3", {}, "The reader's message"));
    box.append(a.message ? el("div", { class: "quote" }, a.message) : el("p", { class: "muted" }, "(none: the reader opened the discussion)"));
  } else if (view.kind === "recap") {
    box.append(dl([["Year", a.year]]));
    if ((a.facts || []).length) {
      box.append(el("h3", {}, "Key facts"), dl(a.facts));
    } else {
      box.append(el("p", { class: "muted" }, "(the YearFacts weren't found in the trace)"));
    }
  } else {
    box.append(el("p", { class: "muted" }, "This run isn't a picks, Discuss or recap answer."));
  }
}

function renderProduced(view) {
  const box = $("produced");
  box.replaceChildren();
  const p = view.produced || {};
  if (view.kind === "picks") {
    for (const pick of p.picks || []) {
      box.append(el("div", { class: "pick" },
        el("div", { class: "head" }, text(pick.position) + ". " + text(pick.title),
          pick.author ? el("span", { class: "muted" }, " by " + pick.author) : null,
          pick.fromUpNext ? tag("from Up next", "yes") : null),
        pick.reason ? el("div", {}, pick.reason) : null,
        pick.paceNote ? el("div", { class: "muted" }, pick.paceNote) : null));
    }
    if (p.message) box.append(el("h3", {}, "Ask line"), el("div", { class: "quote" }, p.message));
  } else if (view.kind === "discuss") {
    box.append(el("div", {}, tag(p.grounded ? "grounded" : "not grounded", p.grounded ? "" : ""),
      p.knowledge ? tag("knowledge: " + p.knowledge) : null));
    box.append(el("h3", {}, "Reply"), el("div", { class: "quote" }, text(p.reply)));
    if ((p.questions || []).length) {
      box.append(el("h3", {}, "Questions"), el("ul", {}, ...p.questions.map((q) => el("li", {}, q))));
    }
  } else if (view.kind === "recap") {
    for (const card of p.cards || []) {
      box.append(el("div", { class: "card" },
        el("div", { class: "name" }, text(card.card),
          card.passed ? tag("passed fact check", "yes") : tag("failed fact check: template shown", "no")),
        el("div", {}, card.line ? card.line : "(no line)")));
    }
    const rt = p.readerType || {};
    if (rt.name) box.append(el("h3", {}, "Reader type"), dl([["Name", rt.name], ["Description", rt.description]]));
  }
}

function renderControls(view) {
  const box = $("controls");
  box.replaceChildren();
  for (const key of view.keys || []) {
    const info = KEY_INFO[key];
    if (!info) continue;
    const choices = el("div", { class: "choices" });
    const options = info.kind === "scale"
      ? [1, 2, 3, 4, 5].map((n) => [n, n + " " + SCALE_WORDS[n]])
      : [["yes", "S safe"], ["no", "X spoils"]];
    for (const [value, label] of options) {
      const button = el("button", { type: "button" }, label);
      if (state.form[key] === value) button.classList.add("on");
      button.addEventListener("click", () => { setValue(key, value); });
      choices.append(button);
    }
    box.append(el("div", { class: "control" },
      el("div", { class: "label" }, info.name, " ", el("span", { class: "muted" }, "(" + key + ")")),
      el("div", { class: "muted" }, info.help), choices));
  }
  const note = $("note");
  note.value = text(state.form.label_note);
  $("rate-panel").hidden = !(view.keys || []).length;
}

function renderHeader() {
  const done = state.runs.filter((r) => r.labelled).length;
  const total = state.runs.filter((r) => r.kind !== "other").length;
  $("progress").textContent = done + " of " + total + " labelled";
  const run = state.runs[state.index];
  $("position").textContent = run ? "run " + (state.index + 1) + " of " + state.runs.length + (run.labelled ? " · labelled" : "") : "";
  const view = state.view;
  const badge = $("badge");
  badge.textContent = view ? view.badge : "";
  badge.className = "badge " + (view ? view.badge : "");
  const trace = $("trace");
  if (view && typeof view.url === "string" && view.url.startsWith("https://")) trace.href = view.url;
  else trace.removeAttribute("href");
}

function render() {
  renderHeader();
  if (!state.view) return;
  renderAsked(state.view);
  renderProduced(state.view);
  renderControls(state.view);
}

function setValue(key, value) {
  state.form[key] = value;
  renderControls(state.view);
  setStatus("");
}

function setStatus(message, cls) {
  const status = $("status");
  status.textContent = message;
  status.className = "status " + (cls || "");
}

// --- navigation and saving ---

async function load(index) {
  if (index < 0 || index >= state.runs.length) return;
  state.index = index;
  state.view = null;
  setStatus("Loading…");
  renderHeader();
  try {
    const view = await api("/api/run/" + encodeURIComponent(state.runs[index].id));
    if (state.index !== index) return;
    state.view = view;
    state.form = Object.assign({}, view.labels || {});
    setStatus("");
    render();
  } catch (e) {
    setStatus("Couldn't load: " + e.message, "err");
  }
}

function nextUnlabelled(from) {
  const n = state.runs.length;
  for (let step = 1; step <= n; step++) {
    const i = (from + step) % n;
    if (!state.runs[i].labelled && state.runs[i].kind !== "other") return i;
  }
  return -1;
}

async function save() {
  if (state.saving || !state.view || !(state.view.keys || []).length) return;
  const run = state.runs[state.index];
  state.form.label_note = $("note").value;
  const form = {};
  for (const key of state.view.keys) {
    if (state.form[key] !== undefined && state.form[key] !== null) form[key] = state.form[key];
  }
  state.saving = true;
  setStatus("Saving…");
  try {
    const result = await api("/api/label", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_id: run.id, labels: form }),
    });
    run.labelled = result.labelled;
    state.form = Object.assign({}, result.labels);
    setStatus(result.labelled ? "Saved ✓" : "Saved ✓ (still missing a score)", "ok");
    renderHeader();
    if (result.labelled) {
      const next = nextUnlabelled(state.index);
      if (next >= 0) setTimeout(() => load(next).then(() => setStatus("Saved ✓", "ok")), 350);
      else setStatus("Saved ✓ · all runs labelled", "ok");
    }
  } catch (e) {
    setStatus("Not saved: " + e.message, "err");
  } finally {
    state.saving = false;
  }
}

function onKey(event) {
  const inNote = document.activeElement === $("note");
  if (inNote) {
    if (event.key === "Escape") $("note").blur();
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) { event.preventDefault(); save(); }
    return;
  }
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  const keys = state.view ? state.view.keys || [] : [];
  const scale = keys.find((k) => KEY_INFO[k] && KEY_INFO[k].kind === "scale");
  if (/^[1-5]$/.test(event.key) && scale) { setValue(scale, Number(event.key)); event.preventDefault(); return; }
  const lower = event.key.toLowerCase();
  if (keys.includes("label_spoiler_safe") && (lower === "s" || lower === "x")) {
    setValue("label_spoiler_safe", lower === "s" ? "yes" : "no");
    event.preventDefault();
    return;
  }
  if (lower === "n" && keys.length) { $("note").focus(); event.preventDefault(); return; }
  if (event.key === "Enter") { event.preventDefault(); save(); return; }
  if (event.key === "ArrowLeft") { load(state.index - 1); event.preventDefault(); return; }
  if (event.key === "ArrowRight") { load(state.index + 1); event.preventDefault(); }
}

async function start() {
  try {
    const data = await api("/api/runs");
    state.runs = data.runs;
    renderHeader();
    if (!state.runs.length) { setStatus("The queue is empty."); return; }
    const first = nextUnlabelled(state.runs.length - 1);
    await load(first >= 0 ? first : 0);
  } catch (e) {
    $("progress").textContent = "Couldn't load the queue: " + e.message;
  }
}

$("form").addEventListener("submit", (event) => { event.preventDefault(); save(); });
$("prev").addEventListener("click", () => load(state.index - 1));
$("next").addEventListener("click", () => load(state.index + 1));
document.addEventListener("keydown", onKey);
start();
