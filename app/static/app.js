// Dashboard client. Sends text to the server, shows the answer, and feeds user/moderator ground-truth
// feedback back to the server for automatic periodic online retraining (Phase 5).
"use strict";

const NAMES = {
  toxicity: "Toxicity", insult: "Insult", identity_attack: "Identity attack",
  obscene: "Obscene", threat: "Threat", sexual_explicit: "Sexual explicit",
};
const MAX_QUEUE = 500;
const PARALLEL = 4;
let LABELS = Object.keys(NAMES);
let CUTS = {};
let MAX_CHARS = 1500;
let lastChecked = null;          // {text, is_reply, publication}
let lastRetrainRounds = 0;

const $ = (id) => document.getElementById(id);
const fmt = (x) => x.toFixed(2);
const nameOf = (t) => NAMES[t] || t.replace(/_/g, " ");

// ------------------------------------------------------------------ server calls
async function predict(text, isReply, publication) {
  const body = { text, is_reply: !!isReply };
  if (publication !== undefined && publication !== null && publication !== "") body.publication = String(publication);
  let res;
  try {
    res = await fetch("/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch (e) {
    throw new Error("Cannot reach the server. Is it still running?");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `The server answered with error ${res.status}.`);
  return data;
}

async function sendFeedback(text, isReply, publication, labels, retrainNow = false) {
  const body = { text, is_reply: !!isReply, labels, retrain_now: !!retrainNow };
  if (publication !== undefined && publication !== null && publication !== "") body.publication = String(publication);
  const res = await fetch("/feedback", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Error ${res.status}`);
  renderOnlineStatus(data);
  return data;
}

function renderOnlineStatus(ol) {
  if (!ol) return;
  // If a background periodic retrain completed, re-score the open comment automatically so the user sees the update
  if ((ol.retrain_rounds || 0) > lastRetrainRounds) {
    lastRetrainRounds = ol.retrain_rounds;
    if ($("fb-status")) $("fb-status").textContent = "Model automatically retrained with new feedback.";
    if (lastChecked && !$("result").hidden) {
      const t0 = performance.now();
      predict(lastChecked.text, lastChecked.is_reply, lastChecked.publication)
        .then((r) => renderResult(r, performance.now() - t0, true))
        .catch(() => {});
    }
  }
}

async function pollOnlineStatus() {
  try {
    const r = await fetch("/retrain/status");
    if (r.ok) renderOnlineStatus(await r.json());
  } catch (e) { /* ignore transient poll failure */ }
}

async function checkHealth() {
  const box = $("status"), txt = $("status-text");
  try {
    const h = await (await fetch("/health")).json();
    if (!h.model_loaded) throw new Error(h.error || "model not loaded");
    LABELS = h.labels; CUTS = h.cuts; MAX_CHARS = h.max_chars;
    box.className = "status ok";
    txt.textContent = "Server ready";
    const sel = $("publication");
    h.publications.forEach((p) => sel.add(new Option(`Publication ${p}`, p)));
    fillSortOptions();
    updateCount();
    if (h.online_learning) {
      lastRetrainRounds = h.online_learning.retrain_rounds || 0;
      renderOnlineStatus(h.online_learning);
    }
    setInterval(pollOnlineStatus, 3000);
  } catch (e) {
    box.className = "status bad";
    txt.textContent = "Server problem: " + e.message;
  }
}

// ------------------------------------------------------------------ tabs
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((t) => { t.classList.toggle("active", t === b); t.setAttribute("aria-selected", t === b); });
  $("tab-check").hidden = b.dataset.tab !== "check";
  $("tab-queue").hidden = b.dataset.tab !== "queue";
}));

// ------------------------------------------------------------------ tab 1: one comment
function updateCount() {
  const n = $("comment").value.length, el = $("char-count");
  el.textContent = `${n.toLocaleString()} / ${MAX_CHARS.toLocaleString()} characters`;
  el.classList.toggle("over", n > MAX_CHARS);
}
$("comment").addEventListener("input", updateCount);
$("comment").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) $("check-form").requestSubmit(); });
$("clear-btn").addEventListener("click", () => {
  $("comment").value = ""; updateCount(); $("check-error").hidden = true;
  $("result").hidden = true; $("result-empty").hidden = false; lastChecked = null; $("comment").focus();
});

function showError(el, msg) { el.textContent = msg; el.hidden = !msg; }

$("check-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = $("comment").value, btn = $("analyse-btn");
  showError($("check-error"), "");
  // the server checks too; these are only quicker messages
  if (!text.trim()) return showError($("check-error"), "The comment is empty.");
  if (text.length > MAX_CHARS) return showError($("check-error"), `The comment is longer than ${MAX_CHARS.toLocaleString()} characters (${text.length.toLocaleString()}).`);
  btn.disabled = true; btn.textContent = "Checking…";
  const t0 = performance.now();
  try {
    const isReply = $("is-reply").checked, pub = $("publication").value;
    const r = await predict(text, isReply, pub);
    lastChecked = { text, is_reply: isReply, publication: pub };
    renderResult(r, performance.now() - t0, false);
  } catch (err) {
    showError($("check-error"), err.message);
  } finally {
    btn.disabled = false; btn.textContent = "Analyse";
  }
});

function renderResult(r, ms, keepFeedbackBoxes = false) {
  const flagged = LABELS.filter((t) => r.flags[t]);
  const v = $("verdict");
  v.className = "verdict " + (flagged.length ? "flagged" : "clear");
  v.textContent = flagged.length ? `Flagged: ${flagged.map(nameOf).join(", ")}` : "No label flagged";
  const ul = $("bars");
  ul.innerHTML = "";
  for (const t of LABELS) {
    const s = r.scores[t], cut = CUTS[t];
    const li = document.createElement("li");
    li.className = "bar-row";
    li.innerHTML = `
      <span class="bar-name"></span>
      <span class="track" title="cut ${fmt(cut)}"><span class="fill"></span><span class="cut"></span></span>
      <span class="val"></span>`;
    li.querySelector(".bar-name").textContent = nameOf(t);
    if (r.flags[t]) li.querySelector(".bar-name").insertAdjacentHTML("beforeend", ' <span class="badge">flag</span>');
    const fill = li.querySelector(".fill");
    fill.classList.toggle("over", r.flags[t]);
    fill.style.width = "0%";
    requestAnimationFrame(() => (fill.style.width = `${Math.max(1, s * 100)}%`));
    li.querySelector(".cut").style.left = `${cut * 100}%`;
    li.querySelector(".val").textContent = fmt(s);
    ul.appendChild(li);
  }
  $("result-meta").textContent = `Answered in ${Math.round(ms)} ms by model ${r.model_version}.`;
  if (!keepFeedbackBoxes) {
    const fb = $("fb-labels");
    fb.innerHTML = "";
    for (const t of LABELS) {
      const lbl = document.createElement("label");
      lbl.className = "check small";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.dataset.label = t;
      cb.checked = !!r.flags[t];
      lbl.append(cb, " " + nameOf(t));
      fb.appendChild(lbl);
    }
    $("fb-status").textContent = "";
  }
  $("result-empty").hidden = true;
  $("result").hidden = false;
}

$("fb-clear-btn").addEventListener("click", () => {
  $("fb-labels").querySelectorAll("input[type=checkbox]").forEach((cb) => (cb.checked = false));
});

$("fb-send-btn").addEventListener("click", async () => {
  if (!lastChecked) return;
  const labels = {};
  $("fb-labels").querySelectorAll("input[type=checkbox]").forEach((cb) => (labels[cb.dataset.label] = cb.checked));
  const btn = $("fb-send-btn");
  btn.disabled = true;
  try {
    const info = await sendFeedback(lastChecked.text, lastChecked.is_reply, lastChecked.publication, labels, false);
    $("fb-status").textContent = `Saved to replay buffer (${info.pending_samples} pending; next auto-retrain in ${info.next_retrain_seconds}s).`;
  } catch (err) {
    $("fb-status").textContent = "Error: " + err.message;
  } finally {
    btn.disabled = false;
  }
});

// ------------------------------------------------------------------ tab 2: moderator queue
let items = [];   // {id, text, is_reply, publication, scores, flags, error, state}

function fillSortOptions() {
  const sel = $("sort-by"), keep = sel.value;
  sel.innerHTML = "";
  sel.add(new Option("Highest of the six scores", "max"));
  LABELS.forEach((t) => sel.add(new Option(nameOf(t), t)));
  sel.value = keep || "toxicity";
}

// CSV parser that handles quoted fields, commas and line breaks inside quotes
function parseCSV(text) {
  const rows = []; let row = [], field = "", q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) {
      if (c === '"') { if (text[i + 1] === '"') { field += '"'; i++; } else q = false; }
      else field += c;
    } else if (c === '"') q = true;
    else if (c === ",") { row.push(field); field = ""; }
    else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      row.push(field); rows.push(row); row = []; field = "";
    } else field += c;
  }
  if (field.length || row.length) { row.push(field); rows.push(row); }
  return rows.filter((r) => r.some((x) => x.trim() !== ""));
}

function fromCSV(text) {
  const rows = parseCSV(text.replace(/^﻿/, ""));
  if (!rows.length) return [];
  const head = rows[0].map((h) => h.trim().toLowerCase());
  let ti = head.findIndex((h) => h === "text" || h === "comment" || h === "comment_text");
  const hasHeader = ti >= 0;
  if (!hasHeader) ti = 0;
  const ri = head.indexOf("is_reply"), pi = head.indexOf("publication");
  return rows.slice(hasHeader ? 1 : 0).map((r) => ({
    text: r[ti] ?? "",
    is_reply: ri >= 0 ? /^(1|true|yes)$/i.test((r[ri] || "").trim()) : false,
    publication: pi >= 0 ? (r[pi] || "").trim() : "",
  })).filter((x) => x.text.trim());
}

let csvRows = null;
$("csv-file").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  showError($("queue-error"), "");
  if (!f) { csvRows = null; return; }
  try {
    csvRows = fromCSV(await f.text());
    $("drop-text").textContent = `${f.name}: ${csvRows.length.toLocaleString()} comments found.`;
  } catch (err) {
    csvRows = null; showError($("queue-error"), "Could not read that file as CSV.");
  }
});

$("score-btn").addEventListener("click", async () => {
  showError($("queue-error"), "");
  const pasted = $("paste").value.split(/\r?\n/).map((s) => s.trim()).filter(Boolean)
    .map((text) => ({ text, is_reply: false, publication: "" }));
  let todo = [...pasted, ...(csvRows || [])];
  if (!todo.length) return showError($("queue-error"), "Paste some comments or choose a CSV file first.");
  if (todo.length > MAX_QUEUE) {
    showError($("queue-error"), `Only the first ${MAX_QUEUE} of ${todo.length.toLocaleString()} comments are loaded.`);
    todo = todo.slice(0, MAX_QUEUE);
  }
  items = todo.map((x, i) => ({ id: i, ...x, scores: null, flags: null, error: null, state: "waiting" }));
  const btn = $("score-btn");
  btn.disabled = true;
  let done = 0, next = 0;
  const tick = () => ($("progress").textContent = `Scored ${done} of ${items.length}…`);
  tick();
  async function worker() {
    while (next < items.length) {
      const it = items[next++];
      try {
        const r = await predict(it.text, it.is_reply, it.publication);
        it.scores = r.scores; it.flags = r.flags;
      } catch (err) {
        it.error = err.message;
      }
      done++; tick();
    }
  }
  await Promise.all(Array.from({ length: Math.min(PARALLEL, items.length) }, worker));
  const failed = items.filter((x) => x.error).length;
  $("progress").textContent = `Scored ${items.length - failed} comments` + (failed ? `; ${failed} could not be scored (see the end of the list).` : ".");
  btn.disabled = false;
  $("queue-card").hidden = false;
  renderQueue();
});

const sortScore = (it, key) => !it.scores ? -1 : key === "max" ? Math.max(...LABELS.map((t) => it.scores[t])) : it.scores[key];

function renderQueue() {
  const key = $("sort-by").value || "toxicity", show = $("show").value;
  const ol = $("queue");
  ol.innerHTML = "";
  const sorted = [...items].sort((a, b) => sortScore(b, key) - sortScore(a, key));
  const visible = sorted.filter((it) => show === "all" || it.state === show);
  const tpl = $("item-template");
  visible.forEach((it) => {
    const li = tpl.content.firstElementChild.cloneNode(true);
    li.querySelector(".rank").textContent = sorted.indexOf(it) + 1;
    const p = li.querySelector(".text");
    p.textContent = it.text;
    if (it.text.length > 240) { p.classList.add("clamp"); p.title = "Click to show the whole comment"; p.addEventListener("click", () => p.classList.toggle("clamp")); }
    const tags = li.querySelector(".tags");
    const tag = (txt, cls = "") => { const s = document.createElement("span"); s.className = "tag " + cls; s.textContent = txt; tags.appendChild(s); };
    if (it.error) tag("Not scored: " + it.error, "err");
    else LABELS.filter((t) => it.flags[t]).forEach((t) => tag(nameOf(t)));
    if (it.state !== "waiting") tag(it.state === "approved" ? "Approved" : "Removed", "state-" + it.state);
    const num = li.querySelector(".num"), lbl = li.querySelector(".lbl");
    if (it.scores) {
      const s = sortScore(it, key);
      num.textContent = fmt(s);
      lbl.textContent = key === "max" ? "highest" : nameOf(key).toLowerCase();
      const over = key === "max" ? LABELS.some((t) => it.flags[t]) : it.flags[key];
      num.classList.toggle("over", over);
    } else num.textContent = "–";
    li.classList.toggle("done", it.state !== "waiting");
    const [ap, rm, un] = ["approve", "remove", "undo"].map((c) => li.querySelector("." + c));
    ap.hidden = rm.hidden = it.state !== "waiting";
    un.hidden = it.state === "waiting";
    ap.addEventListener("click", () => {
      it.state = "approved";
      renderQueue();
      if ($("queue-online-check") && $("queue-online-check").checked && !it.error) {
        const cleanLabels = Object.fromEntries(LABELS.map((t) => [t, false]));
        sendFeedback(it.text, it.is_reply, it.publication, cleanLabels, false).catch(() => {});
      }
    });
    rm.addEventListener("click", () => {
      it.state = "removed";
      renderQueue();
      if ($("queue-online-check") && $("queue-online-check").checked && !it.error) {
        const toxicLabels = Object.fromEntries(LABELS.map((t) => [t, t === "toxicity" ? true : !!(it.flags && it.flags[t])]));
        sendFeedback(it.text, it.is_reply, it.publication, toxicLabels, false).catch(() => {});
      }
    });
    un.addEventListener("click", () => { it.state = "waiting"; renderQueue(); });
    ol.appendChild(li);
  });
  if (!visible.length) ol.innerHTML = `<li class="empty-queue">${show === "waiting" ? "Nothing left to review. Well done." : "No comments here."}</li>`;
  const c = (s) => items.filter((x) => x.state === s).length;
  $("counts").textContent = `${c("waiting")} waiting · ${c("approved")} approved · ${c("removed")} removed`;
}
$("sort-by").addEventListener("change", renderQueue);
$("show").addEventListener("change", renderQueue);

$("download-btn").addEventListener("click", () => {
  const esc = (v) => { const s = String(v ?? ""); return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  const head = ["text", "decision", ...LABELS.map((t) => `score_${t}`), "flagged_labels"];
  const lines = [head.join(",")];
  for (const it of items) {
    lines.push([it.text, it.state, ...LABELS.map((t) => (it.scores ? it.scores[t] : "")),
      it.flags ? LABELS.filter((t) => it.flags[t]).join(" ") : ""].map(esc).join(","));
  }
  const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: "moderation_decisions.csv" });
  document.body.appendChild(a); a.click(); a.remove(); URL.revokeObjectURL(url);
});

checkHealth();
