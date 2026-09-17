const chatBox = document.getElementById('chatBox');
const userInput = document.getElementById('userInput');
const chatForm = document.getElementById('chatForm');
const sendBtn = document.getElementById('sendBtn');
const clearChatBtn = document.getElementById('clearChatBtn');

// Reset chat handler
clearChatBtn.addEventListener('click', () => {
    chatBox.innerHTML = `
        <div class="message bot-message">
            <div class="avatar"><i class="fa-solid fa-robot"></i></div>
            <div class="message-content">
                <p>Chat telah dibersihkan. Silakan tanyakan hal lain seputar pariwisata Indonesia!</p>
            </div>
        </div>
    `;
});

function sendQuickPrompt(promptText) {
    userInput.value = promptText;
    handleSend();
}

async function handleSend(e) {
    if (e) e.preventDefault();
    const query = userInput.value.trim();
    if (!query) return;

    // Append User Message
    appendUserMessage(query);
    userInput.value = '';

    // Append Typing Indicator
    const typingId = appendTypingIndicator();
    chatBox.scrollTop = chatBox.scrollHeight;

    try {
        const response = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message: query, top_k: 5 })
        });

        const data = await response.json();
        removeMessage(typingId);

        if (response.ok) {
            appendBotMessage(data.answer, data.sources);
        } else {
            appendBotMessage(`Error: ${data.detail || 'Terjadi kesalahan sistem'}`);
        }
    } catch (err) {
        removeMessage(typingId);
        appendBotMessage(`gagal menghubungi server. Pastikan backend FastAPI sedang berjalan.`);
    }

    chatBox.scrollTop = chatBox.scrollHeight;
}

function appendUserMessage(text) {
    const msgDiv = document.createElement('div');
    msgDiv.className = 'message user-message';
    msgDiv.innerHTML = `
        <div class="avatar"><i class="fa-solid fa-user"></i></div>
        <div class="message-content">
            <p>${escapeHtml(text)}</p>
        </div>
    `;
    chatBox.appendChild(msgDiv);
}

function appendBotMessage(markdownText, sources = []) {
    const msgDiv = document.createElement('div');
    msgDiv.className = 'message bot-message';

    let htmlContent = marked.parse(markdownText);

    let sourcesHtml = '';
    if (sources && sources.length > 0) {
        sourcesHtml = `
            <div class="sources-container">
                <div class="sources-header" onclick="toggleSources(this)">
                    <i class="fa-solid fa-layer-group"></i>  Ref. Retriever (Top ${sources.length} Vector Match)
                    <i class="fa-solid fa-chevron-down" style="margin-left:auto;"></i>
                </div>
                <div class="sources-list" style="display:none;">
                    ${sources.map(s => `
                        <div class="source-item">
                            <div class="source-title">
                                <span> ${s.destination} (${s.province})</span>
                                <span class="source-score">Similarity: ${s.score}</span>
                            </div>
                            <div style="font-size:0.75rem; color:#9ca3af; margin-top:2px;">
                                ${s.type} | ${s.ticket_range} | ${s.best_time}
                            </div>
                        </div>
                    `).join('')}
                </div>
            </div>
        `;
    }

    msgDiv.innerHTML = `
        <div class="avatar"><i class="fa-solid fa-robot"></i></div>
        <div class="message-content">
            ${htmlContent}
            ${sourcesHtml}
        </div>
    `;
    chatBox.appendChild(msgDiv);
}

function toggleSources(el) {
    const list = el.nextElementSibling;
    const icon = el.querySelector('.fa-chevron-down, .fa-chevron-up');
    if (list.style.display === 'none') {
        list.style.display = 'flex';
        icon.className = 'fa-solid fa-chevron-up';
    } else {
        list.style.display = 'none';
        icon.className = 'fa-solid fa-chevron-down';
    }
}

function appendTypingIndicator() {
    const id = 'typing_' + Date.now();
    const msgDiv = document.createElement('div');
    msgDiv.className = 'message bot-message';
    msgDiv.id = id;
    msgDiv.innerHTML = `
        <div class="avatar"><i class="fa-solid fa-robot"></i></div>
        <div class="message-content">
            <div class="typing-indicator">
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
            </div>
        </div>
    `;
    chatBox.appendChild(msgDiv);
    return id;
}

function removeMessage(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.innerText = text;
    return div.innerHTML;
}
