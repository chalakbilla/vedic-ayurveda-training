// Vedic Ayurveda AI: frontend logic (no build step, no dependencies).
// All dynamic text is inserted with textContent / createElement, never innerHTML.

const USER_NAME = "Ankit Raj";
const STORE_KEY = "vedic.chats.v1";
const MAX_CHATS = 50;
const CHAT_TIMEOUT_MS = 290000;

// ---------------------------------------------------------------- content
const TOPICS = [
  { id: "ayurveda", em: "🌿", label: "Ayurveda", desc: "Doshas, digestion, herbs and the classical medical texts.",
    works: ["Charaka Samhita", "Sushruta Samhita", "Ashtanga Hridaya", "Madhava Nidana", "Bhavaprakasha Nighantu"],
    qs: ["What does Charaka Samhita say about digestion?", "What are the main qualities and functions of Vata dosha in classical Ayurveda?",
         "Describe the classical Ayurvedic properties and uses of Ashwagandha (Withania somnifera).", "What are the three doshas and how do they differ?"] },
  { id: "vedas", em: "📜", label: "Vedas", desc: "Samhitas, Brahmanas, Aranyakas and the Upanishads.",
    works: ["Rigveda, Yajurveda, Samaveda, Atharvaveda", "Upanishads (Max Müller; Taittiriya)", "Satapatha Brahmana", "Aitareya Aranyaka"],
    qs: ["What is the central teaching of the Isha Upanishad?", "What is the Rigveda and how is it organised?",
         "What do the Atharvaveda hymns say about healing?", "Tell me about the Satapatha Brahmana."] },
  { id: "itihasa", em: "🏹", label: "Itihasa", desc: "The Ramayana and the Mahabharata.",
    works: ["Mahabharata (unabridged, English)", "Ramayana"],
    qs: ["Who is Lakshmana?", "Tell me about Arjuna's dilemma in the Mahabharata.", "Who was Ravana?", "What happened to Hanuman in Lanka?"] },
  { id: "puranas", em: "🛕", label: "Puranas", desc: "The 18 Mahapuranas and the Devi Bhagavata.",
    works: ["Vishnu, Shiva, Bhagavata, Garuda, Agni and the other Mahapuranas", "Devi Bhagavata Purana"],
    qs: ["What does the Vishnu Purana say about creation?", "Tell me about the Bhagavata Purana.", "What is described in the Garuda Purana?", "What are the 18 Mahapuranas?"] },
  { id: "yoga", em: "🧘", label: "Yoga & Wellness", desc: "Pranayama, diet and daily routine in the classical texts.",
    works: ["Yoga and pranayama texts", "Ayurvedic clinical and home-remedy texts"],
    qs: ["What are the benefits of pranayama in the classical texts?", "What role does diet (Ahara) play in Ayurveda?",
         "What does Ayurveda say about daily routine (Dinacharya)?", "Describe the Ayurvedic idea of Ojas."] },
  { id: "mantras", em: "🕉", label: "Mantras & Stotras", desc: "Curated mantras in Hinglish with meaning and vidhi.",
    works: ["Curated Vedic & Devotional Mantras in Hinglish (36 entries)", "The Powerful Mantras"],
    qs: ["Gayatri Mantra Hinglish mein likho aur uska arth samjhao.", "Ayurveda mein swasthya ke liye Dhanvantari Mantra Hinglish mein batao aur arth samjhao.",
         "Mahamrityunjaya mantra ka arth batao.", "Ganesh mantra Hinglish mein batao."] },
];

const RELATED = [
  [/agni|digest|\bama\b/i, ["What are the types of Agni in Ayurveda?", "What is Ama in Charaka Samhita?", "How does Ayurveda describe the role of diet in digestion?", "Which foods are described as good for a strong Agni?"]],
  [/vata|pitta|kapha|dosha/i, ["What are the qualities of Pitta dosha?", "What are the qualities of Kapha dosha?", "How do the three doshas differ?", "What does Charaka Samhita say about digestion?"]],
  [/ashwagandha|herb|dravya|nighantu/i, ["What are the classical uses of Tulsi?", "What is Dravyaguna in Ayurveda?", "What does the Bhavaprakasha Nighantu describe?", "What are the three doshas and how do they differ?"]],
  [/rama|sita|lakshman|hanuman|ravana|ramayana/i, ["Who is Sita?", "Who was Ravana?", "What happened to Hanuman in Lanka?", "Who is Lakshmana?"]],
  [/arjuna|krishna|bhishma|karna|mahabharata|draupadi/i, ["Tell me about Arjuna's dilemma in the Mahabharata.", "Who was Bhishma?", "Who was Karna?", "What happened to Abhimanyu?"]],
  [/mantra|gayatri|stotra|jaap/i, ["Mahamrityunjaya mantra ka arth batao.", "Ganesh mantra Hinglish mein batao.", "Dhanvantari Mantra Hinglish mein batao aur arth samjhao.", "Gayatri Mantra Hinglish mein likho aur uska arth samjhao."]],
  [/veda|upanishad|rig|brahmana/i, ["What is the central teaching of the Isha Upanishad?", "What is the Rigveda and how is it organised?", "What do the Atharvaveda hymns say about healing?", "Tell me about the Satapatha Brahmana."]],
  [/purana|vishnu|shiva|bhagavata|garuda/i, ["What does the Vishnu Purana say about creation?", "Tell me about the Bhagavata Purana.", "What is described in the Garuda Purana?", "What are the 18 Mahapuranas?"]],
];
const RELATED_DEFAULT = ["What does Charaka Samhita say about digestion?", "Who is Lakshmana?", "What is the central teaching of the Isha Upanishad?", "Gayatri Mantra Hinglish mein likho aur uska arth samjhao."];

// ---------------------------------------------------------------- helpers
const $ = (s, r = document) => r.querySelector(s);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};
const icon = (id) => {
  const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  s.setAttribute("aria-hidden", "true");
  const u = document.createElementNS("http://www.w3.org/2000/svg", "use");
  u.setAttribute("href", `#${id}`);
  s.append(u);
  return s;
};
const uid = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
const clock = (ts) => new Date(ts).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });

function toast(msg, ms = 3200) {
  const t = $("#toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.hidden = true), ms);
}

// Minimal, safe markdown: paragraphs, "-"/"*"/"•" bullets, **bold**, *italic*.
function inline(parent, text) {
  const re = /(\*\*[^*]+\*\*|\*[^*\s][^*]*\*)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) parent.append(text.slice(last, m.index));
    const raw = m[0];
    const node = raw.startsWith("**") ? el("strong", null, raw.slice(2, -2)) : el("em", null, raw.slice(1, -1));
    parent.append(node);
    last = m.index + raw.length;
  }
  if (last < text.length) parent.append(text.slice(last));
}
function renderMarkdown(text) {
  const box = el("div", "md");
  let list = null, para = [];
  const flush = () => {
    if (para.length) {
      const p = el("p");
      inline(p, para.join(" "));
      box.append(p);
      para = [];
    }
  };
  for (const line of String(text).split(/\r?\n/)) {
    const bullet = line.match(/^\s*(?:[-*•])\s+(.*)$/);
    if (bullet) {
      flush();
      if (!list) { list = el("ul"); box.append(list); }
      const li = el("li");
      inline(li, bullet[1]);
      list.append(li);
    } else if (!line.trim()) {
      flush(); list = null;
    } else {
      list = null;
      para.push(line.trim());
    }
  }
  flush();
  return box;
}

// ---------------------------------------------------------------- state
let chats = [];
let current = newChat();
let view = "chat";
let busy = false;
let useRag = true;
let instance = { state: "unknown", llm_ready: false };
let pendingAction = null;

function newChat() {
  return { id: uid(), title: "New chat", ts: Date.now(), saved: false, messages: [] };
}
function loadChats() {
  try {
    const raw = JSON.parse(localStorage.getItem(STORE_KEY) || "[]");
    if (Array.isArray(raw)) chats = raw.filter((c) => c && Array.isArray(c.messages));
  } catch { chats = []; }
}
function persist() {
  try {
    if (current.messages.length && !chats.includes(current)) chats.unshift(current);
    chats.sort((a, b) => b.ts - a.ts);
    chats = chats.slice(0, MAX_CHATS);
    localStorage.setItem(STORE_KEY, JSON.stringify(chats));
  } catch { /* storage unavailable or full: the chat still works for this session */ }
}

// ---------------------------------------------------------------- sidebar / views
function buildTiles() {
  const wrap = $("#tiles");
  for (const t of TOPICS) {
    const b = el("button", "tile");
    b.type = "button";
    b.append(el("span", "em", t.em), el("span", null, t.label));
    b.addEventListener("click", () => { showView("topics", t.id); closeDrawer(); });
    wrap.append(b);
  }
  const chips = $("#welcomeChips");
  for (const q of ["What does Charaka Samhita say about digestion?", "Who is Lakshmana?", "Gayatri Mantra Hinglish mein likho aur uska arth samjhao."]) {
    const b = el("button", "chip", q);
    b.type = "button";
    b.addEventListener("click", () => ask(q));
    chips.append(b);
  }
}

function showView(name, focusId) {
  view = name;
  for (const v of ["chat", "library", "topics", "saved", "history"]) $(`#view-${v}`).hidden = v !== name;
  for (const b of document.querySelectorAll(".nav-item")) b.classList.toggle("active", b.dataset.view === name);
  $(".content").classList.toggle("single", name !== "chat");
  if (name === "library") renderLibrary();
  if (name === "topics") renderTopics(focusId);
  if (name === "saved") renderChatList("saved");
  if (name === "history") renderChatList("history");
  closeDrawer();
}

function pageHead(title, sub) {
  const h = el("div", "page-head");
  h.append(el("h2", null, title), el("p", null, sub));
  return h;
}
function qButton(q) {
  const b = el("button", "qbtn", q);
  b.type = "button";
  b.addEventListener("click", () => { showView("chat"); ask(q); });
  return b;
}
function renderLibrary() {
  const v = $("#view-library");
  v.replaceChildren(pageHead("Knowledge Library", "The collections the assistant can draw on. Pick a collection to ask about it."));
  const g = el("div", "grid");
  for (const t of TOPICS) {
    const c = el("div", "tcard");
    const h = el("h3");
    h.append(el("span", "em", t.em), t.label);
    c.append(h, el("p", "desc", t.desc));
    const ul = el("ul", "works");
    for (const w of t.works) ul.append(el("li", null, w));
    c.append(ul, qButton(t.qs[0]));
    g.append(c);
  }
  v.append(g);
}
function renderTopics(focusId) {
  const v = $("#view-topics");
  v.replaceChildren(pageHead("Guided Topics", "Tap a question to start. Answers are grounded in the indexed texts."));
  const g = el("div", "grid");
  let focusEl = null;
  for (const t of TOPICS) {
    const c = el("div", "tcard" + (t.id === focusId ? " focus" : ""));
    const h = el("h3");
    h.append(el("span", "em", t.em), t.label);
    c.append(h, el("p", "desc", t.desc));
    const qs = el("div", "qs");
    for (const q of t.qs) qs.append(qButton(q));
    c.append(qs);
    g.append(c);
    if (t.id === focusId) focusEl = c;
  }
  v.append(g);
  if (focusEl) focusEl.scrollIntoView({ block: "center" });
}
function renderChatList(kind) {
  const v = $(`#view-${kind}`);
  const saved = kind === "saved";
  v.replaceChildren(pageHead(saved ? "Saved Chats" : "History", saved ? "Chats you bookmarked on this device." : "Recent chats stored on this device only."));
  const items = chats.filter((c) => (saved ? c.saved : true) && c.messages.length);
  if (!items.length) {
    v.append(el("p", "empty", saved ? "No saved chats yet. Use “Save chat” while chatting." : "No chats yet. Ask your first question."));
    return;
  }
  const list = el("div", "list");
  for (const c of items) {
    const row = el("div", "item");
    const open = el("button", "open");
    open.type = "button";
    open.append(el("span", "t", c.title), el("span", "s", `${new Date(c.ts).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })} · ${c.messages.length} messages`));
    open.addEventListener("click", () => openChat(c));
    const del = el("button", "icon-btn");
    del.type = "button";
    del.setAttribute("aria-label", "Delete chat");
    del.append(icon("i-trash"));
    del.addEventListener("click", () => {
      chats = chats.filter((x) => x !== c);
      if (current === c) current = newChat();
      persist();
      renderChatList(kind);
    });
    row.append(open, del);
    list.append(row);
  }
  v.append(list);
}

// ---------------------------------------------------------------- chat rendering
function relatedFor(text) {
  for (const [re, qs] of RELATED) if (re.test(text)) return qs;
  return RELATED_DEFAULT;
}
function renderRight(msg, question) {
  const box = $("#sources");
  box.replaceChildren();
  const sources = (msg && msg.sources) || [];
  $("#sourcesSub").textContent = !msg ? "Sources appear here with each answer"
    : sources.length ? `${sources.length} relevant source${sources.length > 1 ? "s" : ""} found` : "No retrieved sources for this answer";
  for (const s of sources) {
    const c = el("div", "src");
    const top = el("div", "src-top");
    top.append(el("strong", null, s.work || "Source"));
    if (typeof s.score === "number") top.append(el("span", "rel", `Relevance: ${s.score.toFixed(2)}`));
    c.append(top);
    const loc = [s.section, s.chapter ? `Chapter ${s.chapter}` : "", s.page ? `p. ${s.page}` : ""].filter(Boolean).join(", ");
    if (loc) c.append(el("div", "src-sub", loc));
    if (s.snippet) c.append(el("div", "src-txt", `… ${s.snippet} …`));
    box.append(c);
  }
  if (msg && !sources.length) box.append(el("p", "src-empty", "This reply did not use retrieved passages."));

  const rel = $("#related");
  rel.replaceChildren();
  const seed = `${question || ""} ${(msg && msg.content) || ""}`;
  for (const q of relatedFor(seed).filter((x) => x !== question).slice(0, 4)) {
    const li = el("li");
    const b = el("button", null, q);
    b.type = "button";
    b.append(icon("i-chev"));
    b.addEventListener("click", () => ask(q));
    li.append(b);
    rel.append(li);
  }
}

function userRow(m) {
  const wrap = el("div");
  const row = el("div", "row user");
  row.append(el("div", "bubble-user", m.content));
  const me = el("div", "who-ico me");
  me.append(icon("i-user"));
  row.append(me);
  wrap.append(row, el("div", "stamp", `Today, ${clock(m.ts)}`));
  return wrap;
}

function botRow(m, idx) {
  const row = el("div", "row");
  const ico = el("div", "who-ico bot");
  ico.append(icon("i-lotus"));
  const b = el("div", "bubble-bot" + (m.error ? " error" : ""));
  b.append(renderMarkdown(m.content));

  if (m.error === "instance_off") {
    const a = el("div", "err-actions");
    const btn = el("button", "btn primary", "Turn instance on");
    btn.type = "button";
    btn.addEventListener("click", () => requestPower("start"));
    a.append(btn);
    b.append(a);
  }

  const sources = m.sources || [];
  const top = sources.find((s) => s.snippet);
  if (top && !m.error) {
    const q = el("div", "quote");
    q.append(el("div", "qm", "“"));
    const body = el("div");
    body.append(el("p", "qt", top.snippet));
    const where = [top.work, top.section, top.page ? `p. ${top.page}` : ""].filter(Boolean).join(", ");
    body.append(el("span", "qa", `Source excerpt: ${where}`));
    q.append(body);
    b.append(q);
  }
  if (sources.length) {
    const d = el("details", "inline-src");
    d.append(el("summary", null, `Sources (${sources.length})`));
    const ul = el("ul");
    for (const s of sources) ul.append(el("li", null, [s.work, s.section, s.page ? `p. ${s.page}` : ""].filter(Boolean).join(", ")));
    d.append(ul);
    b.append(d);
  }

  if (!m.error) {
    const foot = el("div", "bot-foot");
    const tags = el("div", "tags");
    for (const w of [...new Set(sources.map((s) => s.work))].slice(0, 4)) tags.append(el("span", "tag", w));
    const acts = el("div", "acts");
    const mk = (id, label, fn, pressed) => {
      const x = el("button", "icon-btn");
      x.type = "button";
      x.setAttribute("aria-label", label);
      if (pressed != null) x.setAttribute("aria-pressed", String(pressed));
      x.append(icon(id));
      x.addEventListener("click", () => fn(x));
      return x;
    };
    acts.append(
      mk("i-copy", "Copy answer", async () => {
        try { await navigator.clipboard.writeText(m.content); toast("Copied"); } catch { toast("Copy failed"); }
      }),
      mk("i-up", "Helpful", (x) => rate(idx, "up", x), m.rating === "up"),
      mk("i-down", "Not helpful", (x) => rate(idx, "down", x), m.rating === "down"),
    );
    foot.append(tags, acts);
    b.append(foot);
    if (m.tokens) b.append(el("div", "meta", `${m.tokens} tokens · ${m.latency_s}s (${m.tok_per_s} tok/s)`));
  }
  row.append(ico, b);
  return row;
}

function rate(idx, kind, btn) {
  const m = current.messages[idx];
  m.rating = m.rating === kind ? null : kind;
  persist();
  const acts = btn.parentElement;
  acts.querySelectorAll("button[aria-pressed]").forEach((x) => x.setAttribute("aria-pressed", "false"));
  if (m.rating) btn.setAttribute("aria-pressed", "true");
}

function renderChat() {
  const box = $("#messages");
  box.replaceChildren();
  $("#welcome").hidden = current.messages.length > 0;
  current.messages.forEach((m, i) => box.append(m.role === "user" ? userRow(m) : botRow(m, i)));
  const saveBtn = $("#btnSave");
  saveBtn.setAttribute("aria-pressed", String(!!current.saved));
  $("span", saveBtn).textContent = current.saved ? "Saved" : "Save chat";
  const lastBot = [...current.messages].reverse().find((m) => m.role === "assistant" && !m.error);
  const idx = lastBot ? current.messages.indexOf(lastBot) : -1;
  const q = idx > 0 ? current.messages[idx - 1].content : "";
  renderRight(lastBot, q);
  const s = $("#scroll");
  s.scrollTop = s.scrollHeight;
}

function addTyping() {
  const row = el("div", "row");
  row.id = "typingRow";
  const ico = el("div", "who-ico bot");
  ico.append(icon("i-lotus"));
  const b = el("div", "bubble-bot");
  const t = el("div", "typing");
  t.append(el("i"), el("i"), el("i"), el("span", null, "Consulting the texts…"));
  b.append(t);
  row.append(ico, b);
  $("#messages").append(row);
  const s = $("#scroll");
  s.scrollTop = s.scrollHeight;
  return t;
}

function openChat(c) {
  current = c;
  showView("chat");
  renderChat();
}

// ---------------------------------------------------------------- sending
async function ask(text) {
  const q = (text || "").trim();
  if (!q || busy) return;
  if (view !== "chat") showView("chat");
  busy = true;
  $("#btnSend").disabled = true;
  const input = $("#question");
  input.value = "";
  input.style.height = "auto";

  current.messages.push({ role: "user", content: q, ts: Date.now() });
  if (current.messages.length === 1) current.title = q.slice(0, 70);
  current.ts = Date.now();
  renderChat();
  const typing = addTyping();
  const slow = setTimeout(() => { typing.lastChild.textContent = "Still working. The first question after start-up can take a minute…"; }, 15000);

  const payload = {
    messages: current.messages.slice(-8).map(({ role, content }) => ({ role, content })),
    use_rag: useRag,
  };
  const ctl = new AbortController();
  const to = setTimeout(() => ctl.abort(), CHAT_TIMEOUT_MS);
  try {
    const r = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: ctl.signal,
    });
    let data = {};
    try { data = await r.json(); } catch { /* non-JSON error page */ }
    if (!r.ok || data.error) {
      const code = data.code || "server_error";
      current.messages.push({ role: "assistant", content: (data.error || "The assistant could not answer right now.") + (data.detail ? ` (${data.detail})` : ""), error: code, ts: Date.now() });
      if (code === "instance_off" || code === "instance_starting") pollStatus();
    } else {
      current.messages.push({
        role: "assistant", content: data.reply, sources: data.sources || [],
        tokens: data.tokens, latency_s: data.latency_s, tok_per_s: data.tok_per_s, ts: Date.now(),
      });
    }
  } catch (e) {
    const msg = e.name === "AbortError" ? "The request took too long. Please try again." : "Could not reach the server. Check your connection and try again.";
    current.messages.push({ role: "assistant", content: msg, error: "network", ts: Date.now() });
  } finally {
    clearTimeout(slow);
    clearTimeout(to);
    busy = false;
    $("#btnSend").disabled = false;
    persist();
    renderChat();
    input.focus();
  }
}

// ---------------------------------------------------------------- instance control
const TRANSITIONAL = new Set(["pending", "stopping", "shutting-down"]);
let pollTimer = null;

function paintInstance() {
  const { state, llm_ready: ready } = instance;
  const dot = $("#instDot"), label = $("#instLabel"), sw = $("#instSwitch"), md = $("#modelDot");
  let text, cls, checked = false, disabled = false;
  switch (state) {
    case "running": checked = true; text = ready ? "Instance on · ready" : "Instance on · model loading"; cls = ready ? "ok" : "warn"; break;
    case "pending": checked = true; disabled = true; text = "Starting…"; cls = "warn"; break;
    case "stopping": case "shutting-down": disabled = true; text = "Stopping…"; cls = "warn"; break;
    case "stopped": text = "Instance off"; cls = "off"; break;
    default: disabled = true; text = "Status unavailable"; cls = ""; break;
  }
  dot.className = `dot ${cls}`;
  label.textContent = text;
  sw.setAttribute("aria-checked", String(checked));
  sw.disabled = disabled;
  md.className = `dot ${state === "running" ? (ready ? "ok" : "warn") : state === "stopped" ? "off" : ""}`;
  $("#modelPill").title = ready ? "Model is ready" : "Model is not ready";
}

async function pollStatus() {
  clearTimeout(pollTimer);
  if (!document.hidden) {
    try {
      const r = await fetch("/api/instance", { cache: "no-store" });
      const d = await r.json();
      instance = r.ok ? d : { state: "unknown", llm_ready: false };
    } catch {
      instance = { state: "unknown", llm_ready: false };
    }
    paintInstance();
  }
  const fast = TRANSITIONAL.has(instance.state) || (instance.state === "running" && !instance.llm_ready);
  pollTimer = setTimeout(pollStatus, fast ? 4000 : 20000);
}

function requestPower(action) {
  pendingAction = action;
  $("#pwTitle").textContent = action === "start" ? "Turn instance on" : "Turn instance off";
  $("#pwText").textContent = action === "start"
    ? "Enter the password to start the model instance. It takes a minute or two to become ready."
    : "Enter the password to stop the model instance. Chat will stop working until it is started again.";
  $("#pwErr").hidden = true;
  $("#pwInput").value = "";
  const d = $("#pwDialog");
  if (!d.open) d.showModal();
  $("#pwInput").focus();
}

async function submitPower(e) {
  e.preventDefault();
  const ok = $("#pwOk");
  ok.disabled = true;
  $("#pwErr").hidden = true;
  try {
    const r = await fetch("/api/instance", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: pendingAction, password: $("#pwInput").value }),
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) {
      const err = $("#pwErr");
      err.textContent = d.error || "Something went wrong.";
      err.hidden = false;
      return;
    }
    $("#pwDialog").close();
    instance = { state: d.state, llm_ready: false };
    // AWS may still report the old state for a moment: show the transition right away.
    if (pendingAction === "start" && d.state === "stopped") instance.state = "pending";
    if (pendingAction === "stop" && d.state === "running") instance.state = "stopping";
    paintInstance();
    toast(pendingAction === "start" ? "Starting the instance…" : "Stopping the instance…");
    clearTimeout(pollTimer);
    pollTimer = setTimeout(pollStatus, 3000);
  } catch {
    const err = $("#pwErr");
    err.textContent = "Could not reach the server.";
    err.hidden = false;
  } finally {
    ok.disabled = false;
  }
}

// ---------------------------------------------------------------- drawer
function openDrawer() { $("#sidebar").classList.add("open"); $("#scrim").hidden = false; }
function closeDrawer() { $("#sidebar").classList.remove("open"); $("#scrim").hidden = true; }

// ---------------------------------------------------------------- init
function init() {
  loadChats();
  buildTiles();

  for (const b of document.querySelectorAll(".nav-item")) b.addEventListener("click", () => showView(b.dataset.view));
  $("#btnMenu").addEventListener("click", openDrawer);
  $("#scrim").addEventListener("click", closeDrawer);
  $("#userName").textContent = USER_NAME;
  $(".avatar").textContent = USER_NAME.charAt(0).toUpperCase();

  $("#btnNew").addEventListener("click", () => { persist(); current = newChat(); renderChat(); $("#question").focus(); });
  $("#btnSave").addEventListener("click", () => {
    if (!current.messages.length) return toast("Ask a question first");
    current.saved = !current.saved;
    persist();
    renderChat();
    toast(current.saved ? "Chat saved on this device" : "Removed from saved chats");
  });
  $("#btnRag").addEventListener("click", (e) => {
    useRag = !useRag;
    e.currentTarget.setAttribute("aria-pressed", String(useRag));
    e.currentTarget.title = useRag ? "Retrieval (RAG) is on" : "Retrieval (RAG) is off";
    toast(useRag ? "RAG on: answers use the indexed texts" : "RAG off: the model answers without retrieved context");
  });
  $("#btnSettings").addEventListener("click", () => {
    if (confirm("Delete all chats stored on this device?")) {
      chats = [];
      current = newChat();
      try { localStorage.removeItem(STORE_KEY); } catch { /* ignore */ }
      renderChat();
      toast("Local chats deleted");
    }
  });

  const form = $("#form"), input = $("#question");
  form.addEventListener("submit", (e) => { e.preventDefault(); ask(input.value); });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask(input.value); }
  });
  input.addEventListener("input", () => { input.style.height = "auto"; input.style.height = `${Math.min(input.scrollHeight, 150)}px`; });

  $("#instSwitch").addEventListener("click", () => requestPower(instance.state === "running" || instance.state === "pending" ? "stop" : "start"));
  $("#pwForm").addEventListener("submit", submitPower);
  $("#pwCancel").addEventListener("click", () => $("#pwDialog").close());
  document.addEventListener("visibilitychange", () => { if (!document.hidden) pollStatus(); });

  renderChat();
  pollStatus();
}

init();
