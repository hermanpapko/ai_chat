from __future__ import annotations

import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from agent import ChatSession

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="pl">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>eyai — AI Chat</title>
  <style>
    :root {
      --bg: #0b0f17;
      --panel: #121826;
      --panel-2: #182133;
      --border: #26324a;
      --text: #e6edf7;
      --muted: #93a4c3;
      --accent: #6366f1;
      --accent-hover: #4f46e5;
      --user-bg: #27345a;
      --assistant-bg: #151d2e;
      --pill-bg: #1e293b;
      --danger: #ef4444;
      --ok: #10b981;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: radial-gradient(circle at top, #131c31 0%, var(--bg) 55%);
      color: var(--text);
      height: 100vh;
      display: flex;
      flex-direction: column;
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 14px 20px;
      background: rgba(18, 24, 38, 0.9);
      border-bottom: 1px solid var(--border);
      backdrop-filter: blur(10px);
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 700;
      font-size: 1.05rem;
    }
    .dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: var(--ok);
      box-shadow: 0 0 10px var(--ok);
    }
    .badge {
      font-size: 0.78rem;
      font-weight: 500;
      color: var(--muted);
      background: var(--pill-bg);
      border: 1px solid var(--border);
      padding: 4px 10px;
      border-radius: 999px;
    }
    .controls {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    button.btn {
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 12px;
      font-size: 0.85rem;
      cursor: pointer;
      transition: background 0.15s, border-color 0.15s;
    }
    button.btn:hover { background: #202c44; border-color: #3a4c70; }
    button.btn.active {
      background: rgba(99, 102, 241, 0.22);
      border-color: var(--accent);
      color: #c7d2fe;
    }
    button.btn.danger:hover {
      border-color: var(--danger);
      color: #fecaca;
    }
    main {
      flex: 1;
      overflow-y: auto;
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 14px;
      max-width: 920px;
      width: 100%;
      margin: 0 auto;
    }
    .empty-state {
      margin: auto;
      text-align: center;
      max-width: 560px;
      color: var(--muted);
    }
    .empty-state h2 {
      color: var(--text);
      margin-bottom: 8px;
      font-size: 1.35rem;
    }
    .chips {
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      gap: 8px;
      margin-top: 16px;
    }
    .chip {
      background: var(--panel);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 8px 12px;
      border-radius: 999px;
      font-size: 0.85rem;
      cursor: pointer;
    }
    .chip:hover { border-color: var(--accent); background: var(--panel-2); }
    .msg {
      display: flex;
      flex-direction: column;
      max-width: 82%;
      gap: 6px;
      animation: fadeIn 0.16s ease-out;
    }
    .msg.user { align-self: flex-end; align-items: flex-end; }
    .msg.assistant { align-self: flex-start; align-items: flex-start; }
    .bubble {
      padding: 12px 15px;
      border-radius: 14px;
      line-height: 1.5;
      font-size: 0.95rem;
      word-break: break-word;
      border: 1px solid var(--border);
    }
    .msg.user .bubble {
      background: var(--user-bg);
      border-color: #3b4f85;
      border-bottom-right-radius: 4px;
      white-space: pre-wrap;
    }
    .msg.assistant .bubble {
      background: var(--assistant-bg);
      border-bottom-left-radius: 4px;
    }
    .bubble pre {
      background: #090d16;
      border: 1px solid var(--border);
      padding: 10px 12px;
      border-radius: 8px;
      overflow-x: auto;
      font-size: 0.86rem;
    }
    .bubble code {
      background: rgba(148, 163, 184, 0.14);
      padding: 1px 5px;
      border-radius: 4px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.88em;
    }
    .bubble pre code { background: transparent; padding: 0; }
    .meta {
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
      font-size: 0.75rem;
      color: var(--muted);
    }
    .tool-pill {
      background: rgba(16, 185, 129, 0.14);
      color: #6ee7b7;
      border: 1px solid rgba(16, 185, 129, 0.35);
      padding: 2px 8px;
      border-radius: 999px;
    }
    footer {
      border-top: 1px solid var(--border);
      background: rgba(18, 24, 38, 0.94);
      padding: 14px 20px;
    }
    .composer {
      max-width: 920px;
      margin: 0 auto;
      display: flex;
      gap: 10px;
      align-items: flex-end;
    }
    textarea {
      flex: 1;
      resize: none;
      min-height: 46px;
      max-height: 160px;
      background: var(--panel);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px 14px;
      font: inherit;
      outline: none;
    }
    textarea:focus { border-color: var(--accent); }
    button.send {
      background: var(--accent);
      color: #fff;
      border: none;
      border-radius: 12px;
      padding: 12px 18px;
      font-weight: 600;
      cursor: pointer;
      height: 46px;
    }
    button.send:hover { background: var(--accent-hover); }
    button.send:disabled { opacity: 0.55; cursor: not-allowed; }
    @keyframes fadeIn {
      from { opacity: 0; transform: translateY(4px); }
      to { opacity: 1; transform: translateY(0); }
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <span class="dot"></span>
      <span>eyai Chat</span>
      <span class="badge" id="modelBadge">Loading...</span>
    </div>
    <div class="controls">
      <button class="btn" id="structuredBtn" title="Przełącz ustrukturyzowany tryb JSON">Tryb JSON: wył.</button>
      <button class="btn" id="saveBtn">Zapisz</button>
      <button class="btn danger" id="clearBtn">Wyczyść</button>
    </div>
  </header>

  <main id="chatLog">
    <div class="empty-state" id="emptyState">
      <h2>Cześć! Jestem Twoim czatem AI</h2>
      <p>Pamiętam historię rozmowy, umiem wyszukiwać w DuckDuckGo i Wikipedii, liczyć wyrażenia matematyczne, sprawdzać czas oraz zapisywać notatki.</p>
      <div class="chips">
        <button class="chip" data-prompt="Cześć! Co potrafisz?">Co potrafisz?</button>
        <button class="chip" data-prompt="Która jest teraz godzina i jaka jest data?">Data i godzina</button>
        <button class="chip" data-prompt="Policz 256 * 18 + 42">Policz przykład</button>
        <button class="chip" data-prompt="Znajdź krótką informację w Wikipedii o sztucznej inteligencji">Wikipedia: AI</button>
      </div>
    </div>
  </main>

  <footer>
    <form class="composer" id="chatForm">
      <textarea id="promptInput" rows="1" placeholder="Napisz wiadomość... (Enter — wyślij, Shift+Enter — nowa linia)"></textarea>
      <button class="send" id="sendBtn" type="submit">Wyślij</button>
    </form>
  </footer>

  <script>
    const chatLog = document.getElementById("chatLog");
    const emptyState = document.getElementById("emptyState");
    const chatForm = document.getElementById("chatForm");
    const promptInput = document.getElementById("promptInput");
    const sendBtn = document.getElementById("sendBtn");
    const modelBadge = document.getElementById("modelBadge");
    const structuredBtn = document.getElementById("structuredBtn");
    const clearBtn = document.getElementById("clearBtn");
    const saveBtn = document.getElementById("saveBtn");

    function escapeHtml(text) {
      return text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function formatMarkdown(raw) {
      const codeBlocks = [];
      let text = escapeHtml(raw).replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
        const idx = codeBlocks.length;
        codeBlocks.push(`<pre><code>${code}</code></pre>`);
        return `@@CODEBLOCK_${idx}@@`;
      });
      text = text.replace(/`([^`]+)`/g, "<code>$1</code>");
      text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      text = text.replace(/\n/g, "<br>");
      codeBlocks.forEach((html, idx) => {
        text = text.replace(`@@CODEBLOCK_${idx}@@`, html);
      });
      return text;
    }

    function appendMessage(role, content, tools = []) {
      if (emptyState) emptyState.style.display = "none";
      const wrapper = document.createElement("div");
      wrapper.className = `msg ${role}`;

      const bubble = document.createElement("div");
      bubble.className = "bubble";
      if (role === "user") {
        bubble.textContent = content;
      } else {
        bubble.innerHTML = formatMarkdown(content);
      }
      wrapper.appendChild(bubble);

      if (tools && tools.length > 0) {
        const meta = document.createElement("div");
        meta.className = "meta";
        tools.forEach((t) => {
          const pill = document.createElement("span");
          pill.className = "tool-pill";
          pill.textContent = `tool: ${t}`;
          meta.appendChild(pill);
        });
        wrapper.appendChild(meta);
      }

      chatLog.appendChild(wrapper);
      chatLog.scrollTop = chatLog.scrollHeight;
      return wrapper;
    }

    function updateStatusUI(status) {
      modelBadge.textContent = `${status.provider}: ${status.model}`;
      structuredBtn.classList.toggle("active", Boolean(status.structured_mode));
      structuredBtn.textContent = status.structured_mode ? "Tryb JSON: wł." : "Tryb JSON: wył.";
    }

    async function loadStatus() {
      const res = await fetch("/api/status");
      if (res.ok) updateStatusUI(await res.json());
    }

    async function sendMessage(text) {
      const trimmed = text.trim();
      if (!trimmed) return;

      appendMessage("user", trimmed);
      promptInput.value = "";
      promptInput.style.height = "auto";
      sendBtn.disabled = true;

      const thinking = appendMessage("assistant", "Myślę...");
      try {
        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: trimmed }),
        });
        const data = await res.json();
        thinking.remove();
        if (!res.ok) {
          appendMessage("assistant", `Błąd: ${data.error || res.statusText}`);
        } else {
          appendMessage("assistant", data.reply, data.tools_used || []);
        }
      } catch (err) {
        thinking.remove();
        appendMessage("assistant", `Błąd sieci: ${err.message}`);
      } finally {
        sendBtn.disabled = false;
        promptInput.focus();
      }
    }

    chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      sendMessage(promptInput.value);
    });

    promptInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage(promptInput.value);
      }
    });

    promptInput.addEventListener("input", () => {
      promptInput.style.height = "auto";
      promptInput.style.height = `${Math.min(promptInput.scrollHeight, 160)}px`;
    });

    document.querySelectorAll(".chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        sendMessage(chip.dataset.prompt || "");
      });
    });

    structuredBtn.addEventListener("click", async () => {
      const next = !structuredBtn.classList.contains("active");
      const res = await fetch("/api/mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ structured_mode: next }),
      });
      if (res.ok) updateStatusUI(await res.json());
    });

    clearBtn.addEventListener("click", async () => {
      await fetch("/api/clear", { method: "POST" });
      chatLog.innerHTML = "";
      if (emptyState) {
        emptyState.style.display = "block";
        chatLog.appendChild(emptyState);
      }
    });

    saveBtn.addEventListener("click", async () => {
      const res = await fetch("/api/save", { method: "POST" });
      const data = await res.json();
      if (res.ok) {
        appendMessage("assistant", `Rozmowa zapisana w pliku: \`${data.path}\``);
      } else {
        appendMessage("assistant", `Nie udało się zapisać: ${data.error}`);
      }
    });

    loadStatus();
  </script>
</body>
</html>
"""


class ChatWebApp:
    def __init__(self, session: ChatSession) -> None:
        self.session = session
        self._lock = threading.Lock()

    def handle_get(self, path: str) -> tuple[HTTPStatus, str, bytes]:
        if path in {"/", "/index.html"}:
            return HTTPStatus.OK, "text/html; charset=utf-8", HTML_PAGE.encode("utf-8")

        if path == "/api/status":
            with self._lock:
                payload = {
                    "provider": self.session.provider,
                    "model": self.session.model_name,
                    "structured_mode": self.session.config.structured_mode,
                    "history_length": len(self.session.chat_history),
                    "tools": [t.name for t in self.session.tools],
                }
            return self._json_response(HTTPStatus.OK, payload)

        if path == "/api/history":
            with self._lock:
                history = self.session.get_history_dicts()
            return self._json_response(HTTPStatus.OK, {"history": history})

        return self._json_response(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def handle_post(self, path: str, raw_body: bytes) -> tuple[HTTPStatus, str, bytes]:
        try:
            if path == "/api/chat":
                data = self._decode_json(raw_body)
                message = str(data.get("message", "")).strip()
                if not message:
                    return self._json_response(HTTPStatus.BAD_REQUEST, {"error": "Message is required"})
                with self._lock:
                    reply = self.session.send(message)
                return self._json_response(
                    HTTPStatus.OK,
                    {
                        "reply": reply.text,
                        "tools_used": reply.tools_used,
                        "structured": reply.structured,
                        "provider": reply.provider,
                        "model": reply.model,
                    },
                )

            if path == "/api/clear":
                with self._lock:
                    self.session.clear()
                return self._json_response(HTTPStatus.OK, {"cleared": True})

            if path == "/api/mode":
                data = self._decode_json(raw_body)
                enabled = bool(data.get("structured_mode", False))
                with self._lock:
                    self.session.set_structured_mode(enabled)
                    payload = {
                        "provider": self.session.provider,
                        "model": self.session.model_name,
                        "structured_mode": self.session.config.structured_mode,
                    }
                return self._json_response(HTTPStatus.OK, payload)

            if path == "/api/save":
                with self._lock:
                    saved = self.session.save_markdown()
                return self._json_response(HTTPStatus.OK, {"path": f"notes/{saved.name}"})

            return self._json_response(HTTPStatus.NOT_FOUND, {"error": "Not found"})
        except json.JSONDecodeError:
            return self._json_response(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
        except Exception as exc:
            return self._json_response(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    @staticmethod
    def _decode_json(raw_body: bytes) -> dict[str, Any]:
        return json.loads(raw_body.decode("utf-8")) if raw_body else {}

    @staticmethod
    def _json_response(status: HTTPStatus, payload: dict[str, Any]) -> tuple[HTTPStatus, str, bytes]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return status, "application/json; charset=utf-8", body


def create_server(
    session: ChatSession,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    app = ChatWebApp(session)

    class ChatHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _write_response(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            status, content_type, body = app.handle_get(self.path)
            self._write_response(status, content_type, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            status, content_type, body = app.handle_post(self.path, raw_body)
            self._write_response(status, content_type, body)

    return ThreadingHTTPServer((host, port), ChatHandler)


def run_web_ui(
    session: ChatSession,
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = True,
) -> None:
    server = create_server(session, host=host, port=port)
    url = f"http://{host}:{server.server_address[1]}"
    print(f"eyai Web Chat uruchomiony: {url} ({session.provider}:{session.model_name})")
    print("Naciśnij Ctrl+C, aby zatrzymać.")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nSerwer zatrzymany.")
    finally:
        server.server_close()
