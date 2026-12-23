let selectedMode = "auto";

const chatForm = document.getElementById("chatForm");
const queryInput = document.getElementById("queryInput");
const submitBtn = document.getElementById("submitBtn");
const btnText = document.getElementById("btnText");

const loadingState = document.getElementById("loadingState");
const emptyState = document.getElementById("emptyState");
const resultSection = document.getElementById("resultSection");

const resultQuery = document.getElementById("resultQuery");
const resultMode = document.getElementById("resultMode");
const resultAnswer = document.getElementById("resultAnswer");
const sourceCount = document.getElementById("sourceCount");
const sourcesGrid = document.getElementById("sourcesGrid");

// Mode buttons
document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    selectedMode = btn.dataset.mode;
  });
});

// Quick chips
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const q = chip.dataset.q;
    const mode = chip.dataset.mode || "auto";
    queryInput.value = q;
    selectedMode = mode;

    document.querySelectorAll(".mode-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === mode);
    });
    runSearch(q, mode);
  });
});

// Form submit
chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = queryInput.value.trim();
  if (!q) return;
  runSearch(q, selectedMode);
});

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

function formatSimpleMarkdown(text) {
  const escaped = escapeHtml(text);
  // Bold **...**
  let html = escaped.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  // Bullet lines starting with "- "
  const lines = html.split("\n");
  const out = [];
  let inList = false;

  for (const line of lines) {
    if (line.trim().startsWith("- ")) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      out.push(`<li>${line.trim().slice(2)}</li>`);
    } else {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      if (line.trim()) {
        out.push(`<p>${line}</p>`);
      }
    }
  }
  if (inList) out.push("</ul>");
  return out.join("");
}

function renderSources(sources) {
  sourceCount.textContent = sources.length;
  sourcesGrid.innerHTML = sources
    .map((s) => {
      const scorePct = Math.round((s.score || 0) * 100);
      const docLabel = s.doc_id !== null && s.doc_id !== undefined ? `Doc ${s.doc_id}` : "Doc ?";
      const chunkLabel = s.chunk_id !== null && s.chunk_id !== undefined ? `Chunk ${s.chunk_id}` : "Chunk ?";
      return `
        <article class="source-card">
          <div class="source-top">
            <div class="source-title">${escapeHtml(s.province || "Indonesia")}</div>
            <span class="score-badge">Skor ${Number(s.score || 0).toFixed(3)} (${scorePct}%)</span>
          </div>
          <div class="source-meta">
            <span class="meta-tag">${escapeHtml(docLabel)}</span>
            <span class="meta-tag">${escapeHtml(chunkLabel)}</span>
            <span class="meta-tag">${escapeHtml(s.destination || "Destinasi")}</span>
          </div>
          <p class="source-snippet">${escapeHtml(s.snippet || "")}</p>
        </article>
      `;
    })
    .join("");
}

async function runSearch(message, mode) {
  emptyState.classList.add("hidden");
  resultSection.classList.add("hidden");
  loadingState.classList.remove("hidden");
  submitBtn.disabled = true;
  btnText.textContent = "Mencari...";

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, mode, top_k: 5 }),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Gagal mengambil jawaban dari server.");
    }

    resultQuery.textContent = data.query;
    resultMode.textContent = data.mode;
    resultAnswer.innerHTML = formatSimpleMarkdown(data.answer);
    renderSources(data.sources || []);

    resultSection.classList.remove("hidden");
  } catch (err) {
    resultQuery.textContent = message;
    resultMode.textContent = "error";
    resultAnswer.innerHTML = `<p style="color:#dc2626;"><strong>Error:</strong> ${escapeHtml(err.message)}</p>`;
    sourcesGrid.innerHTML = "";
    sourceCount.textContent = "0";
    resultSection.classList.remove("hidden");
  } finally {
    loadingState.classList.add("hidden");
    submitBtn.disabled = false;
    btnText.textContent = "Cari Wisata";
  }
}