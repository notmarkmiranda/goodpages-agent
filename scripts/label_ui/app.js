// Good Pages labelling page. Every piece of run data goes in with textContent: never innerHTML.
"use strict";

// The pass/fail questions (keys P/F for the main one, S/X for spoiler-free) and the chips.
const KEY_INFO = {
  label_pick_fit: { name: "Would I actually want these?", keys: ["p", "f"], help: "Pass: every pick suits the history (and the Ask), with true, specific reasons." },
  label_discuss_quality: { name: "Is this a good book club reply?", keys: ["p", "f"], help: "Length and rules are checked automatically (panel above); judge only whether it's a good reply." },
  label_spoiler_safe: { name: "Spoiler-free?", keys: ["s", "x"], help: "Pass: nothing past the spoiler limit; in grounded mode no invented plot." },
  label_recap_tone: { name: "Does this sound fun and specific to me?", keys: ["p", "f"], help: "Pass: warm, my own books and numbers. Line length is checked automatically (panel above). Awkward wording only for clear robotic tells or obvious clichés; mild stock phrasing is fine." },
};
const FAIL_KEY = "label_fail_reasons";
const CHIP_WORDS = {
  generic: "Generic",
  wrong_fact: "Wrong fact",
  spoiler: "Spoiler",
  awkward_wording: "Awkward wording",
  bad_fit: "Bad fit",
  other: "Other",
};
const CHIPS = Object.keys(CHIP_WORDS);

const state = { runs: [], index: 0, view: null, form: {}, saving: false, busy: false, seriesSlots: {}, series: null, tab: "labels", ravenLoading: false };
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

// Series notes: an empty muted span after each pick's (or the Discuss book's) title, filled
// once /api/series answers (after the page renders). textContent only.
function seriesSlot(title) {
  const span = el("span", { class: "series muted" });
  if (title) (state.seriesSlots[title] = state.seriesSlots[title] || []).push(span);
  return span;
}

function applySeries() {
  const s = state.series;
  if (!s || !state.view || s.runId !== state.view.id) return;
  for (const book of s.books || []) {
    const notes = (book.notes || []).filter((n) => typeof n === "string");
    for (const span of state.seriesSlots[book.title] || []) span.textContent = notes.length ? " " + notes.join(" ") : "";
  }
}

async function loadSeries(runId) {
  try {
    const data = await api("/api/series/" + encodeURIComponent(runId));
    state.series = { runId: runId, books: Array.isArray(data.books) ? data.books : [] };
    applySeries();
  } catch (e) {
    // Notes are optional: on any failure show nothing.
  }
}

function renderAsked(view) {
  const box = $("asked");
  box.replaceChildren();
  const a = view.asked || {};
  if (view.kind === "picks") {
    box.append(dl([["Trigger", a.trigger], ["Ask", a.ask]]));
    const h = a.history || {};
    const bookList = (books) => el("ul", {}, ...books.map((b) =>
      el("li", { class: b.mentioned ? "mentioned" : "" }, text(b.title), b.author ? " by " + b.author : "",
        b.status ? tag(b.status) : null, b.rating ? " " + b.rating : "",
        b.mentioned ? tag("named in a reason", "yes") : null)));
    box.append(el("h3", {}, "History the agent read"), el("p", { class: "muted" }, text(h.summary)));
    if ((h.recent || []).length) box.append(bookList(h.recent));
    if ((a.current || []).length) box.append(el("h3", {}, "Reading now"), bookList(a.current));
    if ((a.upNext || []).length) box.append(el("h3", {}, "Up next shelf"), bookList(a.upNext));
  } else if (view.kind === "discuss") {
    box.append(dl([
      ["Book", a.title],
      ["Author", a.author],
      ["Published", a.firstPublishYear],
      ["Spoiler limit", text(a.limit) + "%"],
      ["Mode", a.mode],
    ]));
    box.append(el("div", { class: "series-line" }, seriesSlot(a.title)));
    box.append(el("h3", {}, "What the AI was given about the book"));
    box.append(el("p", { class: "muted" }, "Judge against this, not the Open Library page: editions can carry a different blurb."));
    box.append(el("div", { class: "quote" }, a.description ? text(a.description) : "(no description)"));
    if (a.descriptionSource) box.append(el("p", { class: "muted" }, "Description from: " + text(a.descriptionSource)));
    if ((a.web || []).length) {
      box.append(el("h3", {}, "Web results the AI was given"));
      for (const w of a.web) {
        const safe = /^https?:\/\//.test(text(w.url));
        const head = safe
          ? el("a", { href: w.url, target: "_blank", rel: "noopener noreferrer" }, text(w.title) || text(w.url))
          : el("strong", {}, text(w.title));
        box.append(el("div", { class: "quote" }, head, el("br"), text(w.content)));
      }
    }
    if ((a.subjects || []).length) box.append(el("p", {}, "Subjects: ", ...a.subjects.map((x) => tag(x))));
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
          seriesSlot(pick.title),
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

// The automatic checks (today's rules), at the top of the right column: ✅ passes, ❌ breaks
// the rule, ℹ️ guidance or not checkable from the trace. textContent only.
function renderChecks(view) {
  const box = $("checks");
  box.replaceChildren();
  const c = view.checks;
  box.hidden = !c;
  if (!c) return;
  box.append(el("h2", {}, text(c.title)));
  if (c.note) box.append(el("div", { class: "muted" }, text(c.note)));
  for (const section of c.sections || []) {
    if (section.heading) box.append(el("div", { class: "section" }, text(section.heading)));
    for (const r of section.rows || []) {
      const mark = r.ok === true ? "✅" : r.ok === false ? "❌" : "ℹ️";
      const cls = r.ok === true ? "ok" : r.ok === false ? "bad" : "info";
      box.append(el("div", { class: "check " + cls },
        el("span", { class: "mark" }, mark), el("span", { class: "name" }, text(r.name)),
        r.detail ? el("span", { class: "detail" }, text(r.detail)) : null));
    }
  }
}

function questions(view) {
  return (view.keys || []).filter((k) => KEY_INFO[k]);
}

function failing(view) {
  return questions(view).some((k) => state.form[k] === "fail");
}

function renderControls(view) {
  const box = $("controls");
  box.replaceChildren();
  for (const key of questions(view)) {
    const info = KEY_INFO[key];
    const [passKey, failKey] = info.keys.map((k) => k.toUpperCase());
    const choices = el("div", { class: "choices" });
    for (const [value, label] of [["pass", "✅ Pass (" + passKey + ")"], ["fail", "❌ Fail (" + failKey + ")"]]) {
      const button = el("button", { type: "button", class: value }, label);
      if (state.form[key] === value) button.classList.add("on");
      button.addEventListener("click", () => { setValue(key, value); });
      choices.append(button);
    }
    const question = (view.questions || {})[key] || info.name;
    box.append(el("div", { class: "control" },
      el("div", { class: "label" }, question, " ", el("span", { class: "muted" }, "(" + key + ")")),
      el("div", { class: "muted" }, info.help), choices));
  }
  const panel = $("fail-panel");
  const open = failing(view) && (view.keys || []).includes(FAIL_KEY);
  panel.hidden = !open;
  const chips = $("chips");
  chips.replaceChildren();
  const chosen = state.form[FAIL_KEY] || [];
  CHIPS.forEach((chip, i) => {
    const button = el("button", { type: "button", class: "chip" }, String(i + 1) + " " + CHIP_WORDS[chip]);
    if (chosen.includes(chip)) button.classList.add("on");
    button.addEventListener("click", () => toggleChip(chip));
    chips.append(button);
  });
  const note = $("note");
  if (document.activeElement !== note) note.value = text(state.form.label_note);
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
  state.seriesSlots = {};
  renderAsked(state.view);
  renderProduced(state.view);
  renderChecks(state.view);
  renderControls(state.view);
  applySeries();
}

function setValue(key, value) {
  state.form.label_note = $("note").value;
  state.form[key] = value;
  renderControls(state.view);
  setStatus("");
}

function toggleChip(chip) {
  state.form.label_note = $("note").value;
  const chosen = new Set(state.form[FAIL_KEY] || []);
  if (chosen.has(chip)) chosen.delete(chip);
  else chosen.add(chip);
  state.form[FAIL_KEY] = CHIPS.filter((c) => chosen.has(c));
  renderControls(state.view);
  setStatus("");
}

function setStatus(message, cls) {
  const status = $("status");
  status.textContent = message;
  status.className = "status " + (cls || "");
}

// --- the loading overlay: blocks clicks and keys until the page is ready ---

function setBusy(message) {
  state.busy = Boolean(message);
  $("busy").hidden = !message;
  if (message) $("busy-text").textContent = message;
}

// --- navigation and saving ---

async function load(index) {
  if (index < 0 || index >= state.runs.length) return;
  state.index = index;
  state.view = null;
  setStatus("");
  setBusy("Loading run " + (index + 1) + " of " + state.runs.length + "…");
  renderHeader();
  try {
    const view = await api("/api/run/" + encodeURIComponent(state.runs[index].id));
    if (state.index !== index) return;
    state.view = view;
    state.form = Object.assign({}, view.labels || {});
    setStatus("");
    render();
    if (view.kind === "picks" || view.kind === "discuss") loadSeries(view.id);
  } catch (e) {
    setStatus("Couldn't load: " + e.message, "err");
  } finally {
    if (state.index === index) setBusy("");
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
  // Reasons only while something fails (the server clears them otherwise too).
  if (state.view.keys.includes(FAIL_KEY)) form[FAIL_KEY] = failing(state.view) ? (state.form[FAIL_KEY] || []) : [];
  state.saving = true;
  setStatus("");
  setBusy("Saving…");
  try {
    const result = await api("/api/label", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_id: run.id, labels: form }),
    });
    run.labelled = result.labelled;
    state.form = Object.assign({}, result.labels);
    setStatus(result.labelled ? "Saved ✓" : "Saved ✓ (a question still needs pass or fail)", "ok");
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
    // The next run's load shows its own overlay; otherwise the page is ready again.
    if (!state.view || state.view.id === run.id) setBusy("");
  }
}

function onKey(event) {
  if (state.busy) { event.preventDefault(); return; }
  // Labelling shortcuts only on the Labels tab.
  if (state.tab !== "labels") return;
  const inNote = document.activeElement === $("note");
  if (inNote) {
    if (event.key === "Escape") $("note").blur();
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) { event.preventDefault(); save(); }
    return;
  }
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  const keys = state.view ? state.view.keys || [] : [];
  const lower = event.key.toLowerCase();
  for (const key of state.view ? questions(state.view) : []) {
    const [passKey, failKey] = KEY_INFO[key].keys;
    if (lower === passKey || lower === failKey) {
      setValue(key, lower === passKey ? "pass" : "fail");
      event.preventDefault();
      return;
    }
  }
  if (/^[1-6]$/.test(event.key) && !$("fail-panel").hidden) {
    toggleChip(CHIPS[Number(event.key) - 1]);
    event.preventDefault();
    return;
  }
  if (lower === "n" && keys.length) { $("note").focus(); event.preventDefault(); return; }
  if (event.key === "Enter") { event.preventDefault(); save(); return; }
  if (event.key === "ArrowLeft") { load(state.index - 1); event.preventDefault(); return; }
  if (event.key === "ArrowRight") { load(state.index + 1); event.preventDefault(); }
}

// --- the raven-1 tab: what raven-1 found, read live from LangSmith on every open ---

const KIND_WORDS = { picks: "Picks", discuss: "Discuss", recap: "Recap", other: "Other" };

function when(iso) {
  const d = new Date(text(iso));
  return isNaN(d.getTime()) ? text(iso) : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

function count(n) {
  const v = Number(n) || 0;
  return el("span", { class: v ? "count bad" : "count ok" }, String(v));
}

function renderRaven(data) {
  const t = data.totals || {};
  const days = Number(data.days) || 30;
  $("raven-headline").textContent = "raven-1 checked " + (Number(t.checked) || 0) + " conversation" + (t.checked === 1 ? "" : "s") +
    " in the last " + days + " days: " + (Number(t.flagged) || 0) + " flagged" +
    (Number(t.confirmed) || Number(t.dismissed) ? " (Sonnet confirmed " + (Number(t.confirmed) || 0) + ", dismissed " + (Number(t.dismissed) || 0) + ")" : "");
  $("raven-count").textContent = String(Number(data.questionCount) || 9);
  const kinds = Object.entries(t.byKind || {}).map(([k, v]) =>
    (KIND_WORDS[k] || k) + " " + (Number(v.checked) || 0) + " checked, " + (Number(v.flagged) || 0) + " flagged");
  $("raven-status").textContent = (kinds.length ? kinds.join(" · ") + " · " : "") + (data.readAt ? "read " + when(data.readAt) : "");
  const body = $("raven-questions");
  body.replaceChildren();
  for (const q of data.questions || []) {
    body.append(el("tr", {},
      el("td", {}, text(q.question), " ", el("span", { class: "muted" }, "(" + text(q.key) + ")")),
      el("td", { class: "num" }, String(Number(q.checked) || 0)),
      el("td", { class: "num" }, count(q.flagged))));
  }
  const box = $("raven-flagged");
  box.replaceChildren();
  const flagged = data.flagged || [];
  if (!flagged.length) {
    const n = Number(data.questionCount) || 9;
    box.append(el("p", { class: "all-clear" }, "No flags — every conversation passed all " + n + " questions."));
    return;
  }
  for (const c of flagged) {
    const head = el("div", { class: "head" },
      el("span", { class: "badge " + (KIND_WORDS[c.kind] || "Other") }, KIND_WORDS[c.kind] || text(c.kind)),
      " ", when(c.when), " · ", text(c.reader));
    if (typeof c.url === "string" && /^https?:\/\//.test(c.url)) {
      head.append(" · ", el("a", { href: c.url, target: "_blank", rel: "noopener noreferrer" }, "Open trace"));
    }
    const hits = el("ul", {}, ...(c.flags || []).map((f) => el("li", {},
      el("strong", {}, text(f.question)), " ", tag(text(f.answer) + " (" + text(f.score) + ")", "no"),
      f.note ? el("div", { class: "muted" }, text(f.note)) : null)));
    const op = c.secondOpinion;
    const sonnet = op ? el("div", { class: "muted" },
      el("strong", {}, "Sonnet: " + (op.confirmed ? "confirmed" : "dismissed")), op.comment ? " — " + text(op.comment) : "") : null;
    box.append(el("div", { class: "flagged" }, head, hits, sonnet,
      c.excerpt ? el("div", { class: "quote" }, text(c.excerpt)) : null));
  }
}

async function loadRaven(fresh) {
  if (state.ravenLoading) return;
  state.ravenLoading = true;
  const days = $("raven-days").value;
  setBusy("Asking LangSmith what raven-1 found…");
  try {
    const data = await api("/api/raven?days=" + encodeURIComponent(days) + (fresh ? "&fresh=1" : ""));
    renderRaven(data);
  } catch (e) {
    $("raven-status").textContent = "Couldn't read raven-1's answers: " + e.message;
  } finally {
    state.ravenLoading = false;
    setBusy("");
  }
}

function showTab(tab) {
  if (state.busy && tab !== state.tab) return;
  state.tab = tab;
  const raven = tab === "raven";
  $("labels-view").hidden = raven;
  $("raven-view").hidden = !raven;
  for (const node of document.querySelectorAll(".labels-only")) node.hidden = raven;
  $("tab-labels").classList.toggle("on", !raven);
  $("tab-raven").classList.toggle("on", raven);
  $("tab-labels").setAttribute("aria-selected", String(!raven));
  $("tab-raven").setAttribute("aria-selected", String(raven));
  if (raven) loadRaven(false);
}

async function start() {
  setBusy("Loading the queue…");
  try {
    const data = await api("/api/runs");
    state.runs = data.runs;
    renderHeader();
    if (!state.runs.length) { setBusy(""); setStatus("The queue is empty."); return; }
    const first = nextUnlabelled(state.runs.length - 1);
    await load(first >= 0 ? first : 0);
  } catch (e) {
    setBusy("");
    $("progress").textContent = "Couldn't load the queue: " + e.message;
  }
}

$("form").addEventListener("submit", (event) => { event.preventDefault(); save(); });
$("prev").addEventListener("click", () => load(state.index - 1));
$("next").addEventListener("click", () => load(state.index + 1));
$("tab-labels").addEventListener("click", () => showTab("labels"));
$("tab-raven").addEventListener("click", () => showTab("raven"));
$("raven-refresh").addEventListener("click", () => loadRaven(true));
$("raven-days").addEventListener("change", () => loadRaven(false));
document.addEventListener("keydown", onKey);
start();
