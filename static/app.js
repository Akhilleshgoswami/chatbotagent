const THREAD_KEY = "agentops.thread_id";

const transcript = document.getElementById("transcript");
const form = document.getElementById("chatForm");
const input = document.getElementById("messageInput");
const sendBtn = document.getElementById("sendBtn");
const threadLabel = document.getElementById("threadLabel");
const newThreadBtn = document.getElementById("newThreadBtn");
const feedKnowledgeBtn = document.getElementById("feedKnowledgeBtn");
const knowledgeStatus = document.getElementById("knowledgeStatus");
const threadList = document.getElementById("threadList");
const sidebar = document.getElementById("sidebar");
const openSidebarBtn = document.getElementById("openSidebarBtn");
const sidebarBackdrop = document.getElementById("sidebarBackdrop");

let threadId = localStorage.getItem(THREAD_KEY) || "";
let busy = false;

function shortId(id) {
  if (!id) return "new thread";
  return id.length > 12 ? `${id.slice(0, 8)}…` : id;
}

function setThread(id, { refreshList = true } = {}) {
  threadId = id || "";
  if (threadId) localStorage.setItem(THREAD_KEY, threadId);
  else localStorage.removeItem(THREAD_KEY);
  threadLabel.textContent = shortId(threadId);
  threadLabel.title = threadId || "new thread";
  highlightActiveThread();
  if (refreshList) refreshThreads();
}

function clearTranscript(emptyCopy) {
  transcript.innerHTML = "";
  const empty = document.createElement("div");
  empty.className = "empty";
  empty.id = "emptyState";
  empty.innerHTML =
    emptyCopy ||
    "<h2>Start a conversation</h2><p>Ask casually, about knowledge, or recent news. Badges show LLM / RAG / tools.</p>";
  transcript.appendChild(empty);
}

function removeEmpty() {
  document.getElementById("emptyState")?.remove();
}

function prettyToolName(name) {
  if (name === "knowledge_search") return "knowledge";
  if (name === "tavily_search_tool") return "tavily / news";
  return name;
}

function buildSourcesEl(sources) {
  if (!sources) return null;
  const wrap = document.createElement("div");
  wrap.className = "sources";

  if (sources.llm !== false) {
    const b = document.createElement("span");
    b.className = "badge llm";
    b.textContent = "LLM";
    wrap.appendChild(b);
  }
  if (sources.rag) {
    const b = document.createElement("span");
    b.className = "badge rag";
    b.textContent = "RAG";
    wrap.appendChild(b);
  }
  for (const tool of sources.tools || []) {
    if (tool === "knowledge_search") continue; // shown as RAG
    const b = document.createElement("span");
    b.className = "badge tool";
    b.textContent = prettyToolName(tool);
    wrap.appendChild(b);
  }

  if (sources.rag_titles?.length) {
    const note = document.createElement("p");
    note.className = "badge-note";
    note.textContent = `Knowledge: ${sources.rag_titles.slice(0, 3).join(" · ")}`;
    wrap.appendChild(note);
  }

  return wrap.childNodes.length ? wrap : null;
}

function appendMessage(role, text, { animate = true, sources = null } = {}) {
  removeEmpty();
  const row = document.createElement("div");
  row.className = `row ${role}`;
  if (!animate) row.style.animation = "none";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  const who = document.createElement("span");
  who.className = "who";
  who.textContent = role === "user" ? "You" : role === "error" ? "Error" : "Agent";
  bubble.appendChild(who);
  bubble.appendChild(document.createTextNode(text));
  if (role === "agent" && sources) {
    const src = buildSourcesEl(sources);
    if (src) bubble.appendChild(src);
  }
  row.appendChild(bubble);
  transcript.appendChild(row);
  transcript.scrollTop = transcript.scrollHeight;
  return row;
}

function renderMessages(messages) {
  transcript.innerHTML = "";
  if (!messages?.length) {
    clearTranscript();
    return;
  }
  for (const msg of messages) {
    if (msg.role === "user" || msg.role === "agent") {
      appendMessage(msg.role, msg.content, {
        animate: false,
        sources: msg.sources || null,
      });
    }
  }
}

function showTyping() {
  removeEmpty();
  const row = document.createElement("div");
  row.className = "row agent";
  row.id = "typingRow";
  row.innerHTML =
    '<div class="bubble"><span class="who">Agent</span><span class="typing"><span></span><span></span><span></span></span></div>';
  transcript.appendChild(row);
  transcript.scrollTop = transcript.scrollHeight;
}

function hideTyping() {
  document.getElementById("typingRow")?.remove();
}

function autosize() {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 144)}px`;
}

function highlightActiveThread() {
  for (const btn of threadList.querySelectorAll(".thread-item")) {
    btn.classList.toggle("active", btn.dataset.threadId === threadId);
  }
}

function renderThreadList(threads) {
  threadList.innerHTML = "";
  if (!threads.length) {
    const empty = document.createElement("p");
    empty.className = "thread-empty";
    empty.textContent = "No threads yet";
    threadList.appendChild(empty);
    return;
  }

  for (const t of threads) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "thread-item";
    btn.dataset.threadId = t.thread_id;
    if (t.thread_id === threadId) btn.classList.add("active");

    const title = document.createElement("span");
    title.className = "thread-title";
    title.textContent = t.preview || shortId(t.thread_id);

    const id = document.createElement("span");
    id.className = "thread-id";
    id.textContent = shortId(t.thread_id);

    btn.appendChild(title);
    btn.appendChild(id);
    btn.addEventListener("click", () => selectThread(t.thread_id));
    threadList.appendChild(btn);
  }
}

async function refreshThreads() {
  try {
    const res = await fetch("/agent/threads");
    if (!res.ok) return;
    const data = await res.json();
    renderThreadList(data);
  } catch {
    /* ignore listing errors in UI */
  }
}

async function loadThreadHistory(id) {
  clearTranscript("<h2>Loading thread…</h2><p>Fetching saved messages.</p>");
  try {
    const res = await fetch(`/agent/threads/${encodeURIComponent(id)}`);
    const data = await res.json();
    if (!res.ok) {
      clearTranscript(
        `<h2>Could not open thread</h2><p>${data.detail || "Not found"}</p>`
      );
      return;
    }
    renderMessages(data.messages);
    highlightActiveThread();
  } catch (err) {
    clearTranscript(
      `<h2>Could not open thread</h2><p>${err?.message || "Network error"}</p>`
    );
  }
}

async function selectThread(id) {
  if (!id) return;
  closeMobileSidebar();
  if (id !== threadId) {
    setThread(id, { refreshList: false });
  }
  await loadThreadHistory(id);
}

function openMobileSidebar() {
  sidebar.classList.add("open");
  sidebarBackdrop.hidden = false;
}

function closeMobileSidebar() {
  sidebar.classList.remove("open");
  sidebarBackdrop.hidden = true;
}

async function feedKnowledge() {
  if (busy) return;
  busy = true;
  feedKnowledgeBtn.disabled = true;
  knowledgeStatus.textContent = "Knowledge: feeding…";

  try {
    const res = await fetch("/agent/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        file_path: "__default_knowledge__",
        title: "RAG Knowledge",
      }),
    });
    const data = await res.json();
    const count = (data.ingest_ids || []).length;
    if (!res.ok || String(data.response || "").startsWith("Error")) {
      knowledgeStatus.textContent = `Knowledge: failed — ${data.response || "error"}`;
    } else {
      knowledgeStatus.textContent = `Knowledge: fed (${count} chunks)`;
      appendMessage("agent", data.response || "Knowledge fed.", {
        sources: { llm: false, rag: true, tools: [], rag_titles: ["RAG Knowledge"] },
      });
    }
  } catch (err) {
    knowledgeStatus.textContent = `Knowledge: failed — ${err?.message || "network"}`;
  } finally {
    busy = false;
    feedKnowledgeBtn.disabled = false;
  }
}

async function sendMessage(message) {
  if (busy || !message.trim()) return;
  busy = true;
  sendBtn.disabled = true;

  appendMessage("user", message);
  input.value = "";
  autosize();
  showTyping();

  try {
    const res = await fetch("/agent/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        thread_id: threadId || null,
      }),
    });

    const data = await res.json();
    hideTyping();

    if (!res.ok) {
      appendMessage("error", data.detail || data.response || "Request failed");
    } else {
      setThread(data.thread_id);
      appendMessage("agent", data.response || "(empty response)", {
        sources: data.sources || { llm: true, rag: false, tools: [] },
      });
    }
  } catch (err) {
    hideTyping();
    appendMessage("error", err?.message || "Network error");
  } finally {
    busy = false;
    sendBtn.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage(input.value);
});

input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage(input.value);
  }
});

input.addEventListener("input", autosize);

newThreadBtn.addEventListener("click", () => {
  setThread("");
  clearTranscript();
  closeMobileSidebar();
  input.focus();
});

feedKnowledgeBtn?.addEventListener("click", feedKnowledge);
openSidebarBtn?.addEventListener("click", openMobileSidebar);
sidebarBackdrop?.addEventListener("click", closeMobileSidebar);

async function boot() {
  setThread(threadId, { refreshList: false });
  await refreshThreads();
  if (threadId) {
    await selectThread(threadId);
  } else {
    clearTranscript();
  }
  input.focus();
}

boot();
