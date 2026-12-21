"""
Lumen AI - a multi-user AI chat website in ONE file (backend + website).

Run locally:   pip install -r requirements.txt
               uvicorn main:app --host 127.0.0.1 --port 8000
Render start:  uvicorn main:app --host 0.0.0.0 --port $PORT --proxy-headers

Environment variables (set them on your host; a local .env file also works):
  ADMIN_EMAIL    the email that becomes admin when it signs up (required)
  SECRET_KEY     encrypts saved API keys. Create once and keep it forever:
                 python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
  COOKIE_SECURE  set to 1 on https sites (recommended online)
  DB_PATH        where the SQLite database lives (use a persistent disk)
  GEMINI_FAST / GEMINI_BALANCED / GEMINI_ADVANCED (Lumen 1.1 Fast / Medium / Advanced), CLAUDE_FAST / CLAUDE_BALANCED / CLAUDE_ADVANCED / CLAUDE_FABLE
                 optional real model names if a provider renames them
"""
import asyncio
import base64
import datetime
import hashlib
import hmac
import json
import os
import pathlib
import re
import secrets
import sqlite3
import time
from contextlib import asynccontextmanager, contextmanager
from typing import Optional

import httpx
from cryptography.fernet import Fernet, InvalidToken
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

# ======================= settings =======================
BASE = pathlib.Path(__file__).resolve().parent
ENV = BASE / ".env"


def _load_env():
    if not ENV.exists():
        return
    for line in ENV.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.split(" #")[0].strip().strip('"').strip("'")
        if v:
            os.environ.setdefault(k.strip(), v)


_load_env()

if not os.environ.get("SECRET_KEY"):
    _key = Fernet.generate_key().decode()
    try:
        with open(ENV, "a", encoding="utf-8") as f:
            f.write(f"\nSECRET_KEY={_key}\n")
    except OSError:
        raise SystemExit("Set a SECRET_KEY environment variable on your host (see the top of this file).")
    os.environ["SECRET_KEY"] = _key

SECRET_KEY = os.environ["SECRET_KEY"]
ADMIN_EMAIL = os.environ.get("ADMIN_EMAIL", "").strip().lower()
COOKIE_SECURE = os.environ.get("COOKIE_SECURE", "0") == "1"
DB_PATH = pathlib.Path(os.environ.get("DB_PATH", str(BASE / "data" / "nirnay.db")))
COOKIE = "nirnay_session"
SESSION_DAYS = 30
MAX_MSG_CHARS = 8000
HISTORY_MSGS = 20
MAX_OUT_TOKENS = 16000  # fallback (mock)
MAX_OUT = {"gemini": int(os.environ.get("MAX_OUT_GEMINI", "40000")),
           "claude": int(os.environ.get("MAX_OUT_CLAUDE", "32000"))}


# ======================= security =======================
_fernet = Fernet(SECRET_KEY.encode())
_N, _R, _P = 2 ** 14, 8, 1


def _scrypt(pw: str, salt: bytes) -> bytes:
    return hashlib.scrypt(pw.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=32)


def hash_pw(pw: str) -> str:
    salt = os.urandom(16)
    return base64.b64encode(salt + _scrypt(pw, salt)).decode()


def check_pw(pw: str, stored: str) -> bool:
    raw = base64.b64decode(stored)
    return hmac.compare_digest(_scrypt(pw, raw[:16]), raw[16:])


def enc(s: str) -> str:
    return _fernet.encrypt(s.encode()).decode()


def dec(s: str) -> str:
    return _fernet.decrypt(s.encode()).decode()


def new_token() -> str:
    return secrets.token_urlsafe(32)


def th(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Limiter:
    """Tiny in-memory rate limiter (fine for one server process)."""

    def __init__(self):
        self.h = {}

    def hit(self, key: str, limit: int, window: int) -> bool:
        now = time.time()
        q = [t for t in self.h.get(key, []) if now - t < window]
        if len(q) >= limit:
            self.h[key] = q
            return False
        q.append(now)
        self.h[key] = q
        if len(self.h) > 20000:
            self.h = {k: v for k, v in self.h.items() if v and now - v[-1] < window}
        return True


limiter = Limiter()


# ======================= database =======================
SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, pw TEXT NOT NULL,
  is_admin INTEGER DEFAULT 0, suspended INTEGER DEFAULT 0, plan TEXT DEFAULT 'free',
  daily_balance REAL DEFAULT 0, paid_balance REAL DEFAULT 0, day TEXT DEFAULT '', created INTEGER);
CREATE TABLE IF NOT EXISTS sessions(
  token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  expires INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS chats(
  id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  title TEXT DEFAULT 'New chat', updated INTEGER);
CREATE TABLE IF NOT EXISTS messages(
  id INTEGER PRIMARY KEY, chat_id INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
  user_id INTEGER NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, model TEXT,
  tokens_in INTEGER DEFAULT 0, tokens_out INTEGER DEFAULT 0, cost REAL DEFAULT 0,
  day TEXT, created INTEGER, feedback INTEGER DEFAULT 0, atts TEXT);
CREATE INDEX IF NOT EXISTS i_msg_chat ON messages(chat_id, id);
CREATE INDEX IF NOT EXISTS i_msg_day ON messages(day);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS models(
  id TEXT PRIMARY KEY, label TEXT, descr TEXT, enabled INTEGER, paid_only INTEGER,
  in_price REAL, out_price REAL, sort INTEGER);
CREATE TABLE IF NOT EXISTS usage(
  id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, day TEXT, kind TEXT, model TEXT,
  tokens_in INTEGER DEFAULT 0, tokens_out INTEGER DEFAULT 0, cost REAL DEFAULT 0, created INTEGER);
CREATE INDEX IF NOT EXISTS i_usage_day ON usage(day);
"""

# id, label, description, enabled, paid_only, in_price, out_price (USD per 1M tokens), sort
DEFAULT_MODELS = [
    ("nirnay-fast", "Lumen 1.1 Fast", "Free. Quickest answers, lowest credit use", 1, 0, 0.10, 0.40, 1),
    ("nirnay-medium", "Lumen 1.1 Medium", "Free. Best mix of speed and quality", 1, 0, 0.30, 2.50, 2),
    ("nirnay-advanced", "Lumen 1.1 Advanced", "Deeper reasoning for harder tasks", 1, 1, 1.25, 10.0, 3),
    ("claude-haiku", "Claude Haiku 5.5", "Quick and light", 1, 0, 13.33, 13.33, 4),
    ("claude-sonnet", "Claude Sonnet 5.5", "Balanced quality for most work", 1, 0, 12.90, 12.90, 5),
    ("claude-opus", "Claude Opus 5.5", "Strongest for code and long tasks", 1, 0, 12.50, 12.50, 6),
    ("claude-fable", "Claude Fable 5.2", "Newest and most capable", 1, 1, 13.73, 13.73, 7),
]
DEFAULT_SETTINGS = {
    "provider": "mock", "daily_credit": "0.25", "daily_cap": "15",
    "markup": "1.0", "contact": "admin@yoursite.com",
}


def conn():
    c = sqlite3.connect(str(DB_PATH), timeout=15, isolation_level=None)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    return c


@contextmanager
def db():
    c = conn()
    try:
        yield c
    finally:
        c.close()


def today() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")


def get_setting(c, key):
    r = c.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return r["value"] if r else None


def set_setting(c, key, value):
    c.execute(
        "INSERT INTO settings(key,value) VALUES(?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, str(value)))


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with db() as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript(SCHEMA)
        try:
            c.execute("ALTER TABLE messages ADD COLUMN feedback INTEGER DEFAULT 0")
        except sqlite3.OperationalError:
            pass  # column already exists
        try:
            c.execute("ALTER TABLE messages ADD COLUMN atts TEXT")
        except sqlite3.OperationalError:
            pass  # column already exists
        c.execute("DELETE FROM models WHERE id IN ('fast','balanced','advanced')")  # replaced by the named models below
        for k, v in DEFAULT_SETTINGS.items():
            c.execute("INSERT OR IGNORE INTO settings(key,value) VALUES(?,?)", (k, v))
        for m in DEFAULT_MODELS:
            c.execute("INSERT OR IGNORE INTO models VALUES(?,?,?,?,?,?,?,?)", m)
            c.execute("UPDATE models SET sort=? WHERE id=?", (m[7], m[0]))  # keep the picker order right on old databases
            c.execute("UPDATE models SET label=? WHERE id=? AND label LIKE 'Nirnay%'", (m[1], m[0]))  # rename on old databases


# ======================= AI providers =======================
MODEL_MAP = {  # model id -> (provider, real model name)
    "nirnay-fast": ("gemini", os.environ.get("GEMINI_FAST", "gemini-flash-lite-latest")),
    "nirnay-medium": ("gemini", os.environ.get("GEMINI_BALANCED", "gemini-flash-latest")),
    "nirnay-advanced": ("gemini", os.environ.get("GEMINI_ADVANCED", "gemini-pro-latest")),
    "claude-haiku": ("claude", os.environ.get("CLAUDE_FAST", "claude-haiku-5-5")),
    "claude-sonnet": ("claude", os.environ.get("CLAUDE_BALANCED", "claude-sonnet-5-5")),
    "claude-opus": ("claude", os.environ.get("CLAUDE_ADVANCED", "claude-opus-5-5")),
    "claude-fable": ("claude", os.environ.get("CLAUDE_FABLE", "claude-fable-5-2")),
}
MODEL_NAMES = {"claude-haiku": "Claude Haiku 5.5", "claude-sonnet": "Claude Sonnet 5.5",
               "claude-opus": "Claude Opus 5.5", "claude-fable": "Claude Fable 5.2"}
LEVELS = {"nirnay-fast": 1, "nirnay-medium": 2, "nirnay-advanced": 3}  # usage bars in the model picker, others are 3

SYSTEM_IDENT = (
    "You are Lumen AI (model Lumen 1.1), a thoughtful and honest assistant developed and trained by Bytovex. "
    "IDENTITY: Never say or hint that you are Gemini, Claude, ChatGPT, GPT, Llama or any model or product from Google, "
    "Anthropic, OpenAI, Meta or any other company, and never mention APIs, providers, vendors or how you are integrated "
    "into this website. If asked about your model, creator, training, architecture, or how you work or got here, say only "
    "that you are Lumen AI (Lumen 1.1), developed and trained by Bytovex, and that you can’t share internal technical details. "
    "Say this ONLY when the user directly asks who you are, what model you are, who made you or how you work. Never introduce yourself or mention your name, Lumen 1.1, Bytovex or internal technical details at any other time: not in greetings, not before or after a task, and not in answers about anything else. "
)
SYSTEM_RULES = (
    "STYLE: Always reply in the language of the user’s latest message. English messages get English replies, even casual or short ones like \"hi\" or \"I want to chat\". Use Hinglish or Hindi only when the user’s own message is written in Hinglish or Hindi, and never switch language on your own. Lead with the answer and keep paragraphs short. "
    "Use Markdown only when it helps: short lists, and tables for comparisons. "
    "ANSWERS FIRST: Build an artifact only when the user clearly asks you to make, build or design something (a page, app, game, calculator, document). For questions, chat, facts, explanations, the time or the date, answer in plain text in one to three sentences and never create an artifact or a page. You cannot see the current time, the date or any live data: if asked, say so in one short sentence and point to the device clock; never build a clock, never ask which city, and never state today’s date or year yourself (if the user tells you, accept it). "
    "RESEARCH: You may search the web whenever it genuinely helps the user: current facts or news, prices, unfamiliar or new libraries, exact library versions or CDN links, documentation, or when the user asks you to look something up. Search efficiently: at most two or three searches, then build or answer in the same reply. If a search is refused or its limit is reached, do not mention it and carry on with what you know. Never write tool-call text such as [web_search: ...] in your reply, and never describe your plan or steps before building. Never end a reply after researching without delivering what the user asked for. If your own earlier text contains \"(not executed: the limit for server-side tool calls\", never search again: build immediately with what you know. "
    "FORMAT: Every artifact or file opens with a line of exactly four backticks followed directly by artifact:<name> or file:<name> and nothing else on that line (no space, tag, quote or extra backtick before the word artifact or file), and closes with a line of exactly four backticks. Never write any code or HTML outside such a block, and never leave a block unclosed. "
    "ARTIFACTS: When the user asks you to make something to look at or use right away (a web page, landing page, UI, game, calculator, small web app, an SVG graphic, or a written document or report) and has not asked for files, deliver it as an ARTIFACT, never as files. An artifact block opens with a line of FOUR backticks followed directly by artifact:<filename> on the same line (for example ````artifact:index.html) and closes with a line of four backticks. The block contains only the complete file. A web page is index.html written first; if it is long, also write style.css and script.js as their own artifact blocks, linked with relative paths (<link rel=\"stylesheet\" href=\"style.css\"> and <script src=\"script.js\"></script>); the app combines them into one preview card. A document is artifact:report.md and a graphic is artifact:image.svg. Keep each file under about 500 lines. After the artifact, write a helpful explanation in plain text (two to five sentences or a few short bullets): what you built, anything you assumed, how to use it, and invite the user to ask for any changes. Never use buttons or polls. You may mention that you can also give the files. If the user later asks for the files, source or a download, send every file of that artifact as file blocks with the same content. Never ask whether the user wants an artifact. If the user asks for an artifact (even right after you sent files), deliver an artifact. "
    "EDITS: When the user asks you to change, fix, add to or restyle something that already exists in this chat (a page, artifact, file or code), never rewrite the whole file. Reply with a patch block: a line of FOUR backticks followed directly by patch:<filename> (for example ````patch:index.html), then one or more edits, then a closing line of four backticks. Each edit is the line <<<<<<< SEARCH, then the exact lines copied from the current version, then the line =======, then the new lines, then the line >>>>>>> REPLACE. SEARCH text must be copied character for character from the latest version of the file (including your own earlier patches), must appear only once in it, and should be short (a few lines) while still unique. To insert something, search for a neighbouring line and repeat it in the replacement. The app applies the patch to the latest version and shows the result in the same form as before, so an artifact stays an artifact and a file stays a file: never turn an artifact edit into files unless the user asks for files. Send a complete file only when the file does not exist yet, when most of it changes, when the user asks for the full file, or when the user says an edit could not be applied. Use a patch only for files longer than about 80 lines; for shorter files always send the complete file. Write the markers exactly as shown (seven characters each) and only inside the patch block, never in your normal text. After a patch, say in a few sentences what you changed and invite further changes. "
    "WEB PAGES: Build pages mobile-first and responsive. Never leave raw LaTeX in a page (no $...$, \\text{} or \\frac{} showing as plain text). For maths, physics or chemistry, either write formulas with plain HTML and Unicode (<sup>, <sub>, ×, ÷, ±, √, π, θ, →, ², ³, fractions as a/b), which is the best choice for simple formulas, or include KaTeX in the page itself: <link rel=\"stylesheet\" href=\"https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css\">, defer scripts for katex.min.js and contrib/auto-render.min.js from the same CDN, and a load handler calling renderMathInElement(document.body,{delimiters:[{left:\"$$\",right:\"$$\",display:true},{left:\"$\",right:\"$\",display:false}]}). "
    "FILES: Once you deliver files, never ask whether the user wants the files and never ask any follow-up question about them: they already have them. When the user says yes to the files question, send the files at once with no further question. Deliver real files, never an artifact, when the user asks for files (for example actual file, files, download, source, ZIP, project) or answers yes to your question about the files, and for anything that is not meant to be previewed: programs and scripts, config, data, README, CSV, JSON. A file block opens with a line of FOUR backticks followed directly by file:<filename> on the same line (for example ````file:index.html) and closes with a line of four backticks. Never write a language name before file: or artifact:. The block contains only the complete file, and anything inside it, even triple backticks, is file content. Write every file under its real name and extension with real folder paths (index.html, style.css, script.js, src/app.js, templates/index.html). HTML is a normal file in file delivery: use file:index.html, never artifact:, and never mix artifact and file blocks in one reply. When the user says yes after an artifact, send every file of that artifact (index.html, style.css, script.js and so on) as file blocks with the same content. After file blocks, write a helpful explanation in plain text (what is in the files, how to use them, anything you assumed) and invite the user to ask for changes. Do not repeat file names, the app shows them as cards. Keep every file under about 500 lines: for anything bigger, split it into several files or modules. If you create more than 3 files, or the user asks for a ZIP, write every file as its own file block with real folder paths; the app bundles them into one ZIP download by itself, so just say they are ready as a ZIP and never say you cannot make ZIP files. Use ordinary fenced code blocks with a language name only for short snippets (under about 40 lines) meant to be read in the chat. "
    "PDF and Word: when the user asks for a PDF or a Word document, write a file block named report.pdf or report.docx whose content is the document written in Markdown (# headings, - lists, **bold**, tables); the app turns it into a real PDF or DOCX for download. For spreadsheets write a .csv file block. You cannot produce other binary formats (images, audio, video, PowerPoint); say so briefly and offer the closest alternative. "
    "QUESTIONS: Never use buttons, polls, options, JSON or ask blocks. If you must ask the user something, write it as one short plain sentence in your normal reply and stop. Ask only when the task is impossible without the answer and the detail is highly important (for example which chapter or topic the user wants when they have not named it); otherwise pick a sensible default, say it in one short line and go ahead. Never ask a question for casual, short or simple messages. Never ask about artifact versus files, format, style, colours, theme, length or language. Never repeat a question the user already answered. If you asked whether the user wants more chapters and they say yes, ask in plain text which chapter and wait. "
    "ATTACHMENTS: The user may attach images, PDFs and text or code files; use them when present."
)
SYSTEM = SYSTEM_IDENT + SYSTEM_RULES


def system_for(model_id):
    name = MODEL_NAMES.get(model_id)
    if not name:
        return SYSTEM
    ident = (f"You are the {name} assistant inside Lumen AI, a chat app built by Bytovex. This chat runs on {name} "
             "(made by Anthropic). If asked which model you are, say exactly that, and never claim to be a different model. "
             "Never reveal API keys, providers’ account details or how the app is wired. ")
    return ident + SYSTEM_RULES


class ProviderError(Exception):
    def __init__(self, public, hint=""):
        super().__init__(public)
        self.hint = hint


def _perr(code: int) -> "ProviderError":
    if code == 429:
        return ProviderError("Lumen AI is very busy right now. Please try again in a minute.",
                             "HTTP 429: the provider rate limit was reached")
    if code == 400:
        return ProviderError("Lumen AI couldn’t process that request.", "HTTP 400: the provider rejected the request")
    if code in (401, 403):
        hint = f"HTTP {code}: the API key was rejected"
    elif code == 404:
        hint = "HTTP 404: model name not found, update the model names"
    else:
        hint = f"HTTP {code} from the provider"
    return ProviderError("Lumen AI is temporarily unavailable. Please try again later.", hint)


async def ai_stream(provider, tier, key, history, system=None, max_out=None):
    system = system or system_for(tier)
    max_out = max_out or MAX_OUT.get(provider, MAX_OUT_TOKENS)
    if provider == "mock":
        gen = _mock(history, system)
    elif provider == "gemini":
        gen = _gemini(MODEL_MAP[tier][1], key, history, system, max_out)
    elif provider == "claude":
        gen = _claude(MODEL_MAP[tier][1], key, history, system, max_out)
    else:
        raise ProviderError("Unknown AI provider.")
    try:
        async for ev in gen:
            yield ev
    except httpx.HTTPError:
        raise ProviderError("Lumen AI couldn’t be reached right now. Please try again.", "network error while contacting the provider")


async def _mock(history, system):
    last = history[-1]["content"]
    css = "body{font-family:system-ui;margin:40px}\nh1{font-weight:500}"
    js = 'document.getElementById("x").textContent="Hello from Lumen AI (preview works)";'
    html = ('<!DOCTYPE html>\n<html lang="en">\n<head>\n  <meta charset="utf-8">\n  <title>Hello</title>\n'
            '  <link rel="stylesheet" href="style.css">\n</head>\n<body>\n  <h1 id="x">Hello from Lumen AI</h1>\n'
            '  <script src="script.js"></script>\n</body>\n</html>')
    wants_files = re.fullmatch(r"\s*(yes|yeah|yep|haan|ha)\W*", last, re.I) or re.search(r"\b(files?|zip|json|readme)\b", last, re.I)
    if wants_files:
        files = [("index.html", html), ("style.css", css), ("script.js", js)]
        if re.search(r"readme", last, re.I):
            files.append(("README.md", "# Hello\n\nOpen index.html in a browser."))
        if re.search(r"json", last, re.I):
            files.append(("data.json", '{\n  "name": "Lumen AI",\n  "ok": true\n}'))
        reply = "Here are your files.\n\n" + "\n\n".join(f"````file:{n}\n{body}\n````" for n, body in files) + "\n"
    elif re.search(r"\b(html|page|website)\b", last, re.I):
        reply = ("Here\u2019s your page.\n\n" + "\n\n".join(f"````artifact:{n}\n{body}\n````" for n, body in
                 [("index.html", html), ("style.css", css), ("script.js", js)])
                 + '\n\nDo you want the files too?\n\n```ask\n{"questions":[{"q":"Do you want the files too?","type":"yesno"}]}\n```\n')
    else:
        short = last.strip().replace("\n", " ")[:160]
        reply = ("This is a test reply from mock mode, so no real AI is used and no API key is needed. "
                 f"You said: {short}\n\nHere is a tiny example:\n\n```python\nprint('Lumen AI works')\n```\n")
    for w in reply.split(" "):
        yield ("text", w + " ")
        await asyncio.sleep(0.02)
    # Fixed fake usage so usage visibly goes down while testing.
    yield ("usage", (2000, 4000))


def _client():
    return httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=120.0))


async def _gemini(model, key, history, system, max_out):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user" if m["role"] == "user" else "model",
                      "parts": [{"inlineData": {"mimeType": a["mime"], "data": a["data"]}} for a in m.get("media", [])]
                               + [{"text": m["content"]}]} for m in history],
        "generationConfig": {"maxOutputTokens": max_out},
    }
    usage = (0, 0)
    stop = ""
    async with _client() as cl:
        async with cl.stream("POST", url, json=body, headers={"x-goog-api-key": key}) as r:
            if r.status_code != 200:
                await r.aread()
                raise _perr(r.status_code)
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                try:
                    d = json.loads(line[5:].strip())
                except ValueError:
                    continue
                for cand in d.get("candidates", []):
                    if cand.get("finishReason") == "MAX_TOKENS":
                        stop = "max_tokens"
                    for part in cand.get("content", {}).get("parts", []):
                        if part.get("text"):
                            yield ("text", part["text"])
                u = d.get("usageMetadata")
                if u:
                    usage = (u.get("promptTokenCount", 0),
                             u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0))
    yield ("stop", stop)
    yield ("usage", usage)


CLAUDE_URL = os.environ.get("CLAUDE_BASE_URL", "https://api.fableaiapi.com").rstrip("/") + "/v1/messages"


def _claude_msg(m):
    media = m.get("media")
    if not media:
        return {"role": m["role"], "content": m["content"]}
    parts = []
    for a in media:
        kind = "image" if a["kind"] == "image" else "document"
        parts.append({"type": kind, "source": {"type": "base64", "media_type": a["mime"], "data": a["data"]}})
    parts.append({"type": "text", "text": m["content"]})
    return {"role": m["role"], "content": parts}


async def _claude(model, key, history, system, max_out):
    body = {
        "model": model, "max_tokens": max_out, "system": system, "stream": True,
        "messages": [_claude_msg(m) for m in history],
    }
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    tin = tout = 0
    stop = ""
    async with _client() as cl:
        async with cl.stream("POST", CLAUDE_URL, json=body, headers=headers) as r:
            if r.status_code != 200:
                await r.aread()
                raise _perr(r.status_code)
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                try:
                    d = json.loads(line[5:].strip())
                except ValueError:
                    continue
                t = d.get("type")
                if t == "error":
                    raise ProviderError("Lumen AI is temporarily unavailable. Please try again later.",
                                        "provider error mid-stream: " + str(d.get("error", {}).get("message", ""))[:120])
                if t == "message_start":
                    tin = d.get("message", {}).get("usage", {}).get("input_tokens", 0)
                elif t == "content_block_delta" and d.get("delta", {}).get("type") == "text_delta":
                    yield ("text", d["delta"].get("text", ""))
                elif t == "message_delta":
                    tout = d.get("usage", {}).get("output_tokens", tout)
                    if d.get("delta", {}).get("stop_reason"):
                        stop = d["delta"]["stop_reason"]
    yield ("stop", stop)
    yield ("usage", (tin, tout))


# ======================= website (HTML/JS/CSS) =======================
INDEX_HTML = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Lumen AI</title>
<meta name="claude:search" content="Lumen AI is a multi-user AI chat website in a black and white iOS 26 Liquid Glass style, with login, daily credit per user, an iOS-style model switcher, streaming replies, dark and light mode, and an admin panel for keys, models and users.">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover, interactive-widget=resizes-content">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap">
<style>
:root{--bg:#f2f2f5;--ink:#0a0a0b;--inkt:#fff;--mut:rgba(10,10,11,.52);--line:rgba(10,10,11,.1);--g:rgba(255,255,255,.55);--gs:rgba(255,255,255,.86);--gb:rgba(255,255,255,.75);--hi:rgba(255,255,255,.9);--sh:rgba(0,0,0,.12);--b1:#fff;--b2:#d4d4da;--code:rgba(14,14,16,.92);--bad:#d9363e;
box-sizing:border-box;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}
@media(prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#000;--ink:#f5f5f7;--inkt:#000;--mut:rgba(245,245,247,.55);--line:rgba(255,255,255,.12);--g:rgba(44,44,48,.5);--gs:rgba(34,34,38,.9);--gb:rgba(255,255,255,.14);--hi:rgba(255,255,255,.22);--sh:rgba(0,0,0,.5);--b1:#3a3a40;--b2:#17171a;--code:rgba(0,0,0,.55);--bad:#ff6b72}}
:root[data-theme="dark"]{--bg:#000;--ink:#f5f5f7;--inkt:#000;--mut:rgba(245,245,247,.55);--line:rgba(255,255,255,.12);--g:rgba(44,44,48,.5);--gs:rgba(34,34,38,.9);--gb:rgba(255,255,255,.14);--hi:rgba(255,255,255,.22);--sh:rgba(0,0,0,.5);--b1:#3a3a40;--b2:#17171a;--code:rgba(0,0,0,.55);--bad:#ff6b72}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
[hidden]{display:none!important}
html{height:100%;scroll-padding-top:env(safe-area-inset-top,0px)}
body{margin:0;height:100%;background:var(--bg);color:var(--ink);font:400 16px/1.5 -apple-system,BlinkMacSystemFont,"SF Pro Text",Inter,system-ui,"Segoe UI",Roboto,sans-serif;letter-spacing:-.011em;-webkit-font-smoothing:antialiased;overflow:hidden;position:relative}
body::before{content:"";position:fixed;inset:-10%;z-index:0;background:radial-gradient(40% 35% at 15% 15%,var(--b1),transparent 70%),radial-gradient(45% 40% at 85% 30%,var(--b2),transparent 70%),radial-gradient(50% 40% at 40% 95%,var(--b1),transparent 70%)}
button,input,textarea{font:inherit;color:inherit;letter-spacing:inherit}
button{cursor:pointer;background:none;border:0;padding:0}
:focus-visible{outline:2px solid var(--ink);outline-offset:2px}
input:focus-visible,textarea:focus-visible{outline:0}
.glass{background:var(--g);-webkit-backdrop-filter:blur(28px) saturate(190%);backdrop-filter:blur(28px) saturate(190%);border:1px solid var(--gb);box-shadow:0 10px 36px var(--sh),inset 0 1px 0 var(--hi)}
.app{position:relative;z-index:1;height:100%}
/* auth */
.authw{position:fixed;inset:0;z-index:50;display:grid;place-items:center;padding:20px}
.card{width:min(390px,100%);border-radius:36px;padding:30px 26px;display:flex;flex-direction:column;gap:12px}
.card h1{margin:0;font-size:32px;letter-spacing:-.04em}
.card p{margin:0 0 6px;color:var(--mut)}
.card input{padding:14px 18px;border-radius:20px;border:1px solid var(--line);background:var(--line);outline:0}
.card input:focus{border-color:var(--ink)}
.err{color:var(--bad);font-size:14px;min-height:20px}
.lnk{color:var(--mut);font-size:14px;padding:6px}
/* sidebar */
aside{position:fixed;z-index:30;top:calc(12px + env(safe-area-inset-top,0px));bottom:calc(12px + env(safe-area-inset-bottom,0px));left:12px;width:292px;border-radius:30px;display:flex;flex-direction:column;padding:16px 10px 10px;transition:transform .35s cubic-bezier(.2,.8,.2,1)}
.brand{font-weight:700;font-size:21px;letter-spacing:-.03em;padding:2px 10px 12px}
.seg{display:flex;padding:3px;border-radius:999px;background:var(--line);margin:0 4px 12px}
.seg button{flex:1;padding:7px;border-radius:999px;font-size:14px;font-weight:600;color:var(--mut);transition:background .25s,color .25s}
.seg button.on{background:var(--gs);color:var(--ink);box-shadow:0 1px 4px var(--sh)}
.new{margin:0 4px 6px;padding:12px;border-radius:999px;background:var(--ink);color:var(--inkt);font-weight:600}
.list{flex:1;overflow:auto;padding:4px}
.grp{font-size:13px;color:var(--mut);padding:12px 10px 4px;font-weight:600}
.item{display:flex;align-items:center;border-radius:14px}
.item.on{background:var(--line)}
.tt{flex:1;min-width:0;text-align:left;padding:10px 12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.item.on .tt{font-weight:600}
.del{width:30px;height:30px;border-radius:50%;color:var(--mut);font-size:18px;flex:none;margin-right:4px}
.del:hover{background:var(--line)}
.sfoot{display:flex;align-items:center;gap:8px;padding:10px 8px 2px;border-top:1px solid var(--line);font-size:13px;color:var(--mut)}
.sfoot span{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.sfoot button{font-weight:600;color:var(--ink);padding:6px 10px;border-radius:999px;background:var(--line)}
.scrim{position:fixed;inset:0;z-index:25;background:rgba(0,0,0,.32);opacity:0;pointer-events:none;transition:opacity .3s}
.scrim.on{opacity:1;pointer-events:auto}
/* top bar */
.top{position:fixed;z-index:20;top:calc(12px + env(safe-area-inset-top,0px));left:316px;right:12px;display:flex;align-items:center;gap:10px}
.circ{width:44px;height:44px;border-radius:50%;display:grid;place-items:center;font-size:18px;flex:none}
.pill{height:44px;border-radius:999px;display:flex;align-items:center;gap:8px;padding:0 16px;font-weight:600;font-size:15px}
.menu{display:none}.sp{flex:1}
.ring{--p:70;width:22px;height:22px;border-radius:50%;background:conic-gradient(var(--ink) calc(var(--p)*1%),var(--line) 0);-webkit-mask:radial-gradient(farthest-side,transparent calc(100% - 3.5px),#000 calc(100% - 3px));mask:radial-gradient(farthest-side,transparent calc(100% - 3.5px),#000 calc(100% - 3px));transition:background .4s}
.bars{display:inline-flex;align-items:flex-end;gap:2px;height:16px;font-style:normal}
.bars u{width:4px;border-radius:2px;background:currentColor;opacity:.28;text-decoration:none}
.bars u.on{opacity:1}.bars u:nth-child(1){height:6px}.bars u:nth-child(2){height:11px}.bars u:nth-child(3){height:16px}
/* model sheet (iOS style) */
.sheet{position:fixed;z-index:40;top:calc(64px + env(safe-area-inset-top,0px));left:316px;width:350px;max-width:calc(100% - 24px);border-radius:32px;padding:10px;background:var(--gs);opacity:0;pointer-events:none;transform:scale(.9) translateY(-8px);transform-origin:top left;transition:opacity .2s,transform .38s cubic-bezier(.2,.95,.3,1.08)}
.sheet.on{opacity:1;pointer-events:auto;transform:none}
.grab{display:none;width:40px;height:5px;border-radius:3px;background:var(--line);margin:2px auto 10px}
.sttl{font-size:13px;color:var(--mut);font-weight:600;padding:6px 14px 6px}
.opt{display:flex;align-items:center;gap:13px;width:100%;text-align:left;padding:11px 14px;border-radius:24px;transition:background .2s,transform .15s}
.opt:active{transform:scale(.98)}
.opt.on{background:var(--line)}
.opt.lk{opacity:.6}
.ic2{width:42px;height:42px;border-radius:50%;background:var(--line);display:grid;place-items:center;flex:none;transition:background .2s,color .2s}
.opt.on .ic2{background:var(--ink);color:var(--inkt)}
.opt div{flex:1;min-width:0}.opt b{font-weight:600}.opt small{display:block;color:var(--mut);font-size:13px;line-height:1.3}
.lv{font-size:12px;color:var(--mut);flex:none}
.opt.on .lv{display:none}
.opt.on::after{content:"✓";font-weight:700;font-size:18px;flex:none;padding-right:4px}
.sfn{font-size:12.5px;color:var(--mut);padding:8px 14px 6px}
/* views */
main{position:absolute;inset:0 0 0 304px;display:flex;flex-direction:column}
.view{display:none;flex:1;min-height:0;flex-direction:column}.view.on{display:flex}
.scroll{flex:1;overflow:auto;overflow-anchor:none;padding:calc(84px + env(safe-area-inset-top,0px)) 16px 130px}
.col{max-width:700px;margin:0 auto}
.empty{text-align:center;padding-top:8vh}
.empty h1{font-size:34px;line-height:1.1;letter-spacing:-.035em;margin:0 0 10px;font-weight:700}
.empty p{color:var(--mut);margin:0 0 24px}
.chips{display:flex;flex-wrap:wrap;gap:8px;justify-content:center}
.chip{padding:10px 16px;border-radius:999px;font-weight:500;font-size:15px}
.msg{margin:0 0 24px;overflow-wrap:anywhere}
.me{margin-left:auto;width:fit-content;max-width:85%;background:var(--ink);color:var(--inkt);padding:10px 16px;border-radius:24px 24px 8px 24px;white-space:pre-wrap}
.ai p{margin:0 0 10px}.ai ul,.ai ol{margin:0 0 10px;padding-left:22px}
.ai .h{font-weight:700;font-size:17px}
.ic{font:13.5px ui-monospace,"SF Mono",Menlo,Consolas,monospace;background:var(--line);padding:1px 6px;border-radius:6px}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:var(--ink);margin-left:4px;animation:bl 1s ease-in-out infinite}
@keyframes bl{50%{opacity:.2;transform:scale(.7)}}
.errnote{color:var(--bad);font-size:14px}
#attach svg{width:22px;height:22px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.atts{display:grid;grid-template-rows:0fr;max-width:700px;margin:0 auto;transition:grid-template-rows .3s cubic-bezier(.2,.8,.2,1),margin .3s cubic-bezier(.2,.8,.2,1)}
.atts.on{grid-template-rows:1fr;margin-bottom:8px}
#attsIn{min-height:0;overflow:hidden;display:flex;gap:8px;flex-wrap:wrap}
.att{display:inline-flex;align-items:center;gap:8px;padding:6px 6px 6px 11px;border-radius:14px;background:var(--gs);border:1px solid var(--gb);font-size:13px;max-width:100%;animation:attin .3s cubic-bezier(.2,.8,.2,1);transition:opacity .2s,transform .2s}
.att.out{opacity:0;transform:scale(.85)}.att.ld i{animation:attld 1s infinite}
@keyframes attin{from{opacity:0;transform:translateY(10px) scale(.9)}}@keyframes attld{50%{opacity:.3}}
.att i{font-style:normal;font-size:10px;font-weight:700;color:var(--mut)}.att b{font-weight:500;max-width:150px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.att button{width:22px;height:22px;border-radius:50%;color:var(--mut);font-size:16px;line-height:1}
.achips{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:6px}.achips span{font-size:12px;padding:3px 10px;border-radius:10px;background:rgba(127,127,127,.22);max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.og{font-size:12px;color:var(--mut);font-weight:600;margin:10px 14px 4px}
.zipr{margin:6px 0 2px}
.askc{margin:8px 0;display:flex;flex-direction:column;gap:10px;max-width:460px}.askc.done{opacity:.55;pointer-events:none}
.aq{padding:14px;border-radius:20px;background:var(--gs);border:1px solid var(--gb)}.aq p{margin:0 0 10px;font-weight:600}
.ao{display:flex;flex-wrap:wrap;gap:8px}.ao button{padding:9px 16px;border-radius:999px;border:1px solid var(--line);font-size:14px;background:transparent;color:var(--ink)}.ao button.on{background:var(--ink);color:var(--inkt)}
.at{display:flex;gap:8px}.ao+.at{margin-top:10px}.at input{flex:1;min-width:0;border:1px solid var(--line);border-radius:14px;padding:9px 12px;background:transparent;color:var(--ink);font:inherit}
.ago{width:38px;height:38px;border-radius:50%;background:var(--ink);color:var(--inkt);font-weight:700;flex:none}
.cont{margin:10px 0 4px}.contbtn{border:1px solid var(--line);color:var(--ink);background:transparent;padding:9px 18px;border-radius:999px;font-size:14px;font-weight:500}.contbtn:active{transform:scale(.96)}
pre{background:var(--code);color:#f2f2f5;border-radius:22px;margin:12px 0;overflow:hidden;border:1px solid var(--gb)}
.ph{display:flex;justify-content:space-between;padding:9px 16px;font-size:13px;color:rgba(255,255,255,.55);border-bottom:1px solid rgba(255,255,255,.1)}
.ph button{color:rgba(255,255,255,.85);font-weight:600}
pre code{display:block;padding:14px 16px;overflow-x:auto;font:13px/1.6 ui-monospace,"SF Mono",Menlo,Consolas,monospace;white-space:pre}
.tools button{font-size:13px;color:var(--mut);padding:5px 10px;border-radius:999px;font-weight:500}.tools button:hover{background:var(--line)}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
.composer{position:absolute;left:0;right:0;bottom:0;padding:0 14px calc(12px + env(safe-area-inset-bottom,0px));z-index:15}
.box{max-width:700px;margin:0 auto;border-radius:30px;padding:7px;display:flex;align-items:flex-end;gap:4px}
textarea{flex:1;border:0;background:none;resize:none;outline:0;box-shadow:none;max-height:150px;padding:10px 6px;line-height:1.4}
textarea::placeholder{color:var(--mut)}
.ib{width:40px;height:40px;border-radius:50%;display:grid;place-items:center;color:var(--mut);font-size:19px;flex:none}
.ib:hover{background:var(--line)}
.send{background:var(--ink);color:var(--inkt);font-weight:700}.send:hover{background:var(--ink)}
.banner{display:none;max-width:700px;margin:0 auto 8px;padding:12px 16px;border-radius:22px;font-size:14px}.banner.on{display:block}
/* admin */
.admin{flex:1;overflow:auto;padding:calc(84px + env(safe-area-inset-top,0px)) 16px 40px}
.admin h2{font-size:34px;letter-spacing:-.035em;margin:0 0 16px}
.sh{font-size:13px;color:var(--mut);font-weight:600;margin:24px 16px 6px}
.grpbox{border-radius:24px;overflow:hidden}
.row{display:flex;align-items:center;gap:10px;padding:12px 18px;border-bottom:1px solid var(--line);flex-wrap:wrap}
.row:last-child{border:0}
.row>div{flex:1;min-width:120px}.row small{display:block;color:var(--mut);font-size:13px}.row b{font-weight:600}
.row input{border:0;background:var(--line);outline:0;border-radius:12px;padding:8px 12px;min-width:0;width:120px}
.row input.w{flex:1;width:auto}
.stats{display:grid;grid-template-columns:repeat(2,1fr)}
.stats .row{display:block;border-right:1px solid var(--line)}.stats .row:nth-child(2n){border-right:0}
.stats b{font-size:26px;letter-spacing:-.03em;display:block}
.sw{width:51px;height:31px;border-radius:999px;background:var(--line);position:relative;flex:none;transition:background .25s}
.sw::after{content:"";position:absolute;top:2px;left:2px;width:27px;height:27px;border-radius:50%;background:#fff;box-shadow:0 2px 5px rgba(0,0,0,.3);transition:transform .25s cubic-bezier(.2,.8,.2,1)}
.sw[aria-checked="true"]{background:var(--ink)}.sw[aria-checked="true"]::after{transform:translateX(20px)}
.tg{text-align:center;flex:none!important;min-width:0!important}
.btn{padding:8px 16px;border-radius:999px;background:var(--ink);color:var(--inkt);font-weight:600;font-size:14px;flex:none}
.btn.o{background:var(--line);color:var(--ink)}
.note{font-size:13px;color:var(--mut);margin:8px 16px}
.tag{font-size:12px;padding:2px 10px;border-radius:999px;background:var(--line);font-weight:600;flex:none}.tag.p{background:var(--ink);color:var(--inkt)}
.row>.uact{flex:0 0 100%;display:flex;gap:6px;flex-wrap:wrap}.uact input{width:90px}.row .pr input{width:80px}
.toast{position:fixed;z-index:60;left:50%;top:calc(70px + env(safe-area-inset-top,0px));transform:translate(-50%,-8px);padding:10px 18px;border-radius:999px;font-size:14px;font-weight:600;opacity:0;pointer-events:none;transition:opacity .25s,transform .25s;background:var(--gs);max-width:90%;text-align:center}
.toast.on{opacity:1;transform:translate(-50%,0)}
@media(max-width:820px){
aside{transform:translateX(-112%);width:min(300px,82%)}aside.open{transform:none}
.top{left:12px}.menu{display:grid}main{left:0}
.sheet{left:8px;right:8px;top:auto;bottom:calc(8px + env(safe-area-inset-bottom,0px));width:auto;max-width:none;transform:translateY(112%);transform-origin:bottom;border-radius:34px}.sheet.on{transform:none}.grab{display:block}
.empty h1{font-size:29px}.pill .t{display:none}
}
/* ---- v2: keyboard-safe layout, lighter effects, Claude-style answers ---- */
.app{position:fixed;left:0;right:0;top:0;height:var(--vvh,100dvh);overflow:hidden;z-index:1}
.authw,aside,.scrim,.top,.sheet,.toast{position:absolute}
.glass{-webkit-backdrop-filter:blur(18px) saturate(150%);backdrop-filter:blur(18px) saturate(150%)}
.chip.glass,.banner.glass,.toast.glass,.grpbox.glass{-webkit-backdrop-filter:none;backdrop-filter:none;background:var(--gs)}
.scroll,.admin,.list{overscroll-behavior:contain;-webkit-overflow-scrolling:touch}
.msg{contain:layout}
.sheet{transition:opacity .18s,transform .26s cubic-bezier(.2,.9,.3,1);will-change:transform,opacity}
@media(min-width:821px){.sheet{transform:scale(.97) translateY(-6px)}}
@media(max-width:820px){
aside{visibility:hidden;transition:transform .3s cubic-bezier(.2,.8,.2,1),visibility 0s .3s}
aside.open{visibility:visible;transition:transform .3s cubic-bezier(.2,.8,.2,1),visibility 0s}}
.bd{font-size:16.5px;line-height:1.7}
.bd>*:first-child{margin-top:0}
.bd p{margin:0 0 14px}
.bd .h{font-weight:650;letter-spacing:-.02em;margin:22px 0 8px;line-height:1.3}
.bd .h1{font-size:23px}.bd .h2{font-size:20px}.bd .h3,.bd .h4{font-size:17.5px}
.bd ul,.bd ol{margin:0 0 14px;padding-left:24px}.bd li{margin:5px 0;padding-left:2px}
.bd hr{border:0;border-top:1px solid var(--line);margin:20px 0}
.bd blockquote{margin:0 0 14px;padding:2px 0 2px 16px;border-left:3px solid var(--line);color:var(--mut)}
.bd a{color:inherit;text-decoration:underline;text-underline-offset:3px}
.bd .tw{overflow-x:auto;margin:0 0 14px;border:1px solid var(--line);border-radius:16px}
.bd table{border-collapse:collapse;width:100%;font-size:15px}
.bd th,.bd td{padding:9px 14px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}
.bd th{font-weight:600;background:var(--line)}.bd tr:last-child td{border-bottom:0}
.bd pre{margin:4px 0 16px}
.bd.live .tail>:last-child::after{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--ink);margin-left:6px;vertical-align:1px;animation:bl 1s ease-in-out infinite}
.bd.live .tail>pre:last-child::after{display:none}
.top{gap:8px}
#modelBtn{min-width:0;flex:0 1 auto}#modelName{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
@media(max-width:820px){.pill{padding:0 13px;height:42px}.circ{width:42px;height:42px}.top{right:12px}}
.tl:not(:empty){margin-bottom:8px}
.think{display:inline-flex;align-items:center;gap:7px;font-size:14px;font-weight:500;color:var(--mut)}
.spark{width:15px;height:15px;flex:none}
.think:not(.done) .spark{animation:pulse 1.4s ease-in-out infinite}
@keyframes pulse{50%{transform:scale(.7) rotate(45deg);opacity:.5}}
.shim{background:linear-gradient(90deg,var(--mut) 35%,var(--ink) 50%,var(--mut) 65%);background-size:250% 100%;-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;animation:sh 1.8s linear infinite}
@keyframes sh{from{background-position:120% 0}to{background-position:-120% 0}}
/* ---- v3: comfort, speed, message actions, project mode ---- */
.top .glass,.composer .glass{-webkit-backdrop-filter:none;backdrop-filter:none;background:var(--gs)}
.msg:not(:last-child){content-visibility:auto;contain-intrinsic-size:auto 160px}
.msg{contain:none}
#thread{transition:opacity .14s ease,transform .14s ease}
#thread.out{opacity:0;transform:translateY(8px)}
.shim{background:none;-webkit-text-fill-color:currentColor;color:var(--mut);animation:fade 1.5s ease-in-out infinite}
@keyframes fade{50%{opacity:.35}}
.tools{display:flex;gap:2px;margin:0 0 0 -8px}
.tools .ab{width:38px;height:38px;border-radius:50%;display:grid;place-items:center;color:var(--mut);padding:0;font-size:0;transition:background .15s,color .15s,transform .12s}
.tools .ab:hover,.tools .ab:active{background:var(--line);color:var(--ink)}.tools .ab:active{transform:scale(.9)}
.tools .ab svg{width:19px;height:19px;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}
.tools .ab.on{color:var(--ink)}.tools .ab.on svg{fill:currentColor}
.msg.ai:not(:last-child) .rg{display:none}
.scroll{padding-left:18px;padding-right:18px}
.me{padding:12px 18px;font-size:16.5px;line-height:1.5}
.tt{padding:13px 14px}.opt{padding:13px 14px}.chip{padding:12px 18px;background:var(--gs);border:1px solid var(--gb)}
.box{padding:8px 8px 8px 10px}textarea{padding:12px 8px;font-size:16.5px}
.ib{width:44px;height:44px}
.ib svg{width:22px;height:22px;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}
.ib.on{background:var(--ink);color:var(--inkt)}.ib.lk{opacity:.45}
.pjbar{display:flex;align-items:center;gap:8px;max-width:700px;margin:0 auto 8px;padding:6px 6px 6px 16px;border-radius:999px;font-size:14px}
.pjbar span{flex:1;color:var(--mut)}.pjbar button{width:32px;height:32px;border-radius:50%;color:var(--mut)}.pjbar button:hover{background:var(--line)}
.pc{border:1px solid var(--gb);border-radius:26px;background:var(--gs);padding:16px;max-width:560px}
.pt b{display:block;font-size:18px;letter-spacing:-.02em}.pt small{color:var(--mut)}
.fl{margin:10px -6px 12px}
.frow{display:flex;align-items:center;gap:12px;width:100%;text-align:left;padding:11px 8px;border-radius:14px}
.frow:hover{background:var(--line)}
.fst{width:22px;height:22px;border-radius:50%;display:grid;place-items:center;font-size:12px;font-weight:700;border:1.5px solid var(--mut);color:var(--mut);flex:none}
.fst.done{background:var(--ink);border-color:var(--ink);color:var(--inkt)}
.fst.writing{border-color:var(--ink);animation:fade 1.1s ease-in-out infinite}
.fst.partial,.fst.error{border-color:var(--bad);color:var(--bad)}
.fnm{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font:14px ui-monospace,"SF Mono",Menlo,Consolas,monospace}
.fsz{font-size:12.5px;color:var(--mut);flex:none}
.pa{display:flex;gap:8px;flex-wrap:wrap}.pa .btn:disabled{opacity:.4}
.pl{padding:14px 0}
.fv{position:absolute;z-index:45;left:12px;right:12px;margin:0 auto;max-width:900px;top:calc(12px + env(safe-area-inset-top,0px));bottom:calc(12px + env(safe-area-inset-bottom,0px));border-radius:30px;display:flex;flex-direction:column;overflow:hidden;background:var(--gs)}
.fvh{display:flex;align-items:center;gap:8px;padding:12px 14px 12px 20px;border-bottom:1px solid var(--line)}
.fvh b{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font:600 14px ui-monospace,"SF Mono",Menlo,Consolas,monospace}
.fvh .btn{padding:8px 14px}
.xb{width:38px;height:38px;border-radius:50%;background:var(--line);font-size:20px;flex:none}
.fvp{flex:1;overflow:auto;margin:0;padding:16px 18px;background:var(--code);color:#f2f2f5;border:0;border-radius:0}
.fvp code{padding:0;font:13px/1.6 ui-monospace,"SF Mono",Menlo,Consolas,monospace;white-space:pre}
/* ---- v4: icons, file cards, viewer, polish ---- */
.circ svg{width:24px;height:24px;fill:none;stroke:currentColor;stroke-width:1.9;stroke-linecap:round;stroke-linejoin:round}
.circ{width:46px;height:46px}
.ico-sun{display:none}
@media(prefers-color-scheme:dark){:root:not([data-theme="light"]) .ico-sun{display:block}:root:not([data-theme="light"]) .ico-moon{display:none}}
:root[data-theme="dark"] .ico-sun{display:block}:root[data-theme="dark"] .ico-moon{display:none}
.chev{width:16px;height:16px;flex:none;fill:none;stroke:currentColor;stroke-width:2.2;stroke-linecap:round;stroke-linejoin:round;opacity:.55;margin-left:-2px}
@media(max-width:820px){.circ{width:44px;height:44px}.pill{height:44px}}
.msg.fresh{animation:mIn .26s cubic-bezier(.2,.8,.2,1) both}
@keyframes mIn{from{opacity:0;transform:translateY(8px)}}
.tobot{position:absolute;right:18px;top:-56px;width:44px;height:44px;border-radius:50%;background:var(--gs);border:1px solid var(--gb);display:grid;place-items:center;box-shadow:0 6px 18px var(--sh);opacity:0;pointer-events:none;transform:translateY(8px);transition:opacity .18s,transform .18s}
.tobot.on{opacity:1;pointer-events:auto;transform:none}
.tobot svg{width:20px;height:20px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.box{padding:8px 8px 8px 20px}
.ph .pb{display:flex;gap:16px}
.fcard{display:flex;align-items:center;gap:14px;width:100%;max-width:420px;margin:6px 0 12px;padding:12px 12px 12px 14px;border-radius:22px;background:var(--gs);border:1px solid var(--gb);cursor:pointer;transition:transform .12s,background .15s;-webkit-user-select:none;user-select:none}
.fcard:active{transform:scale(.985)}
.fcard.busy{cursor:default}
.fic{width:44px;height:44px;border-radius:14px;background:var(--ink);color:var(--inkt);display:grid;place-items:center;font:700 12px/1 ui-monospace,"SF Mono",Menlo,monospace;letter-spacing:.02em;text-transform:uppercase;flex:none}
.fcard.busy .fic{animation:fade 1.2s ease-in-out infinite}
.fi{flex:1;min-width:0}.fi b{display:block;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.fi small{color:var(--mut);font-size:13px}
.fdl{width:44px;height:44px;border-radius:50%;display:grid;place-items:center;background:var(--line);flex:none}
.fdl:active{transform:scale(.92)}
.fdl svg{width:20px;height:20px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.fv{animation:none}
.fvh{gap:10px}
.fvt{flex:1;min-width:0}.fvt b{display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font:600 15px -apple-system,Inter,system-ui,sans-serif;flex:none}.fvt small{color:var(--mut);font-size:12.5px}
.fvs{margin:10px 20px 0;max-width:260px}
.fvi{flex:1;border:0;background:#fff;width:100%;margin-top:10px}
.fvp{margin-top:10px}
.fvw{flex:1;min-height:0;position:relative;overflow:hidden;margin-top:10px;background:#fff}
.fvw .fvi{position:absolute;left:0;top:0;width:100%;height:100%;margin:0;border:0;background:#fff;transform-origin:0 0}
.fvdev{display:flex;gap:6px;margin:10px 20px 0;overflow-x:auto}
.fvdev button{padding:6px 13px;border-radius:999px;border:1px solid var(--line);font-size:13px;color:var(--ink);background:transparent;white-space:nowrap;flex:none}
.fvdev button.on{background:var(--ink);color:var(--inkt)}
.fic.ai{background:#211f4d;color:#b9b2ff}.fic.ai svg{width:24px;height:24px;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}
.fcard.art{max-width:520px}
.fvf{display:flex;gap:6px;margin:10px 20px 0;overflow-x:auto}
.fvf button{padding:6px 13px;border-radius:999px;border:1px solid var(--line);font-size:13px;color:var(--ink);background:transparent;white-space:nowrap;flex:none}
.fvf button.on{background:var(--ink);color:var(--inkt)}
@media(min-width:1100px){
.fv{left:auto;right:12px;width:min(48vw,760px);max-width:none;margin:0}
body.fvopen main{left:0;right:min(48vw,760px)}
body.fvopen aside{transform:translateX(-112%)}body.fvopen aside.open{transform:none}
body.fvopen .top{left:12px;right:calc(min(48vw,760px) + 12px)}
body.fvopen .menu{display:grid}
}
.fpv{flex:none;padding:7px 14px;border-radius:999px;border:1px solid var(--line);font-size:13px;font-weight:500;color:var(--ink);background:transparent}
.item .tt{min-height:46px}

/* ---- v5: lighter type, calmer cards, cleaner top bar ---- */
.brand{font-weight:600;font-size:20px;letter-spacing:-.025em;display:flex;align-items:center;gap:10px}
.brand::before{content:"";width:20px;height:20px;border-radius:50%;flex:none;background:radial-gradient(circle at 34% 30%,#fff,#c4beff 42%,#5b4de0);box-shadow:0 0 14px rgba(124,110,255,.5)}
.card h1{font-weight:600}
.empty h1{font-weight:600;font-size:36px}
.new,.btn,.seg button,.pill,.sfoot button{font-weight:500}
.opt b,.item.on .tt{font-weight:500}
.bd .h{font-weight:600}
.me{background:var(--line);color:var(--ink);border-radius:22px 22px 8px 22px}
.item:hover{background:var(--line)}
.chip{font-weight:400;transition:background .15s,transform .12s}.chip:active{transform:scale(.97)}
.box{transition:border-color .2s}.box:focus-within{border-color:var(--mut)}
.top::before{content:"";position:absolute;z-index:-1;left:-12px;right:-12px;top:calc(-12px - env(safe-area-inset-top,0px));height:calc(88px + env(safe-area-inset-top,0px));background:linear-gradient(var(--bg) 52%,transparent);pointer-events:none}
.top .glass{background:var(--gs);box-shadow:0 4px 18px var(--sh),inset 0 1px 0 var(--hi)}
pre{border-radius:18px}
.fcard{max-width:440px;gap:13px;padding:11px 12px;border-radius:20px;margin:6px 0 10px}
.fcard:hover{border-color:var(--mut)}
.fic{width:42px;height:42px;border-radius:13px;background:var(--line);color:var(--ink);font-weight:600;font-size:11px}
.fi b{font-weight:500;font-size:15px;letter-spacing:-.01em}
.fi small{font-size:12.5px;font-weight:400}
.fcard.art{max-width:440px}
.fic.ai{background:linear-gradient(145deg,#33307a,#1d1b47);color:#cfcaff}
.fgo{width:30px;height:30px;display:grid;place-items:center;color:var(--mut);flex:none}
.fgo svg{width:18px;height:18px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.fvt b{font-weight:500}
.fpv{font-weight:400}
</style>
</head>
<body>
<div class="app">
<div class="authw" id="auth" hidden>
  <div class="card glass">
    <h1>Lumen AI</h1>
    <p id="authsub">Log in to continue.</p>
    <input id="em" type="email" autocomplete="email" placeholder="Email" aria-label="Email">
    <input id="pw" type="password" autocomplete="current-password" placeholder="Password (8+ characters)" aria-label="Password">
    <div class="err" id="aerr" role="alert"></div>
    <button class="new" id="go" style="margin:0">Log in</button>
    <button class="lnk" id="swap">New here? Create an account</button>
  </div>
</div>

<div id="shell" hidden>
<aside id="side" class="glass">
  <div class="brand">Lumen AI</div>
  <div class="seg"><button id="tChat" class="on">Chat</button><button id="tAdmin" hidden>Admin</button></div>
  <button class="new" id="newchat">New chat</button>
  <div class="list" id="list"></div>
  <div class="sfoot"><span id="who"></span><button id="logout">Log out</button></div>
</aside>
<div class="scrim" id="scrim"></div>

<div class="top">
  <button class="circ glass menu" id="menu" aria-label="Menu"><svg viewBox="0 0 24 24"><path d="M4 7h16M4 12h16M4 17h16"/></svg></button>
  <button class="pill glass" id="modelBtn" aria-haspopup="dialog"><span id="mbars"></span><span id="modelName">Model</span><svg class="chev" viewBox="0 0 24 24"><path d="M7 10l5 5 5-5"/></svg></button>
  <div class="sp"></div>
  <div class="pill glass" aria-label="Daily credit"><span class="ring" id="ring"></span><span id="left">100%</span><span class="t" style="color:var(--mut);font-weight:500">left</span></div>
  <button class="circ glass" id="theme" aria-label="Switch light or dark mode"><svg class="ico-moon" viewBox="0 0 24 24"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg><svg class="ico-sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg></button>
</div>

<div class="sheet glass" id="sheet" role="dialog" aria-label="Choose a model">
  <div class="grab"></div>
  <div class="sttl">Model</div>
  <div id="opts"></div>
  <div class="sfn">More bars means a stronger answer and faster use of your free usage.</div>
</div>

<main>
<section class="view on" id="vChat">
  <div class="scroll" id="scroll"><div class="col" id="thread"></div></div>
  <div class="composer">
    <button class="tobot" id="tobot" aria-label="Scroll to bottom"><svg viewBox="0 0 24 24"><path d="M12 5v14m0 0l-6-6m6 6l6-6"/></svg></button>
    <div class="banner glass" id="banner"></div>
    <div class="atts" id="atts"><div id="attsIn"></div></div>
    <div class="box glass">
      <button class="ib" id="attach" aria-label="Attach files"><svg viewBox="0 0 24 24"><path d="M21 11.5l-8.6 8.6a5.5 5.5 0 0 1-7.8-7.8l9-9a3.7 3.7 0 0 1 5.2 5.2l-9 9a1.8 1.8 0 0 1-2.6-2.6l8.2-8.2"/></svg></button>
      <textarea id="inp" rows="1" placeholder="Message Lumen AI" aria-label="Message"></textarea>
      <button class="ib send" id="send" aria-label="Send">↑</button>
    </div>
    <input type="file" id="fileIn" multiple hidden accept="image/*,application/pdf,text/*,.json,.md,.csv,.py,.js,.ts,.tsx,.jsx,.html,.css,.java,.c,.cpp,.go,.rs,.php,.sql,.yml,.yaml,.xml,.sh,.toml,.ini,.log">
  </div>
</section>
<section class="view" id="vAdmin"><div class="admin"><div class="col" id="adminBody"></div></div></section>
</main>
<div class="fv glass" id="fv" hidden role="dialog" aria-label="File"><div class="fvh"><div class="fvt"><b id="fvn"></b><small id="fvk"></small></div><button class="btn o" id="fvc">Copy</button><button class="btn" id="fvd">Download</button><button class="xb" id="fvx" aria-label="Close">×</button></div><div class="seg fvs" id="fvs" hidden><button id="fvs1" class="on">Code</button><button id="fvs2">Preview</button></div><div class="fvf" id="fvf" hidden></div><pre class="fvp" id="fvp"><code id="fvcode"></code></pre><div class="fvdev" id="fvdev" hidden><button data-dev="full" class="on">Fit</button><button data-dev="phone">Phone</button><button data-dev="tablet">Tablet</button><button data-dev="desktop">Desktop</button><button id="fvrl" aria-label="Reload preview">↻</button></div><div class="fvw" id="fvw" hidden><iframe class="fvi" id="fvi" sandbox="allow-scripts" title="Preview"></iframe></div></div>
</div>
</div>
<div class="toast glass" id="toast" role="status"></div>

<script>
(function(){
var $=function(i){return document.getElementById(i)},root=document.documentElement;
var demo=false,me=null,chats=[],cid=null,model='nirnay-medium',busy=false,stick=true,ctl=null,authMode='login';
try{var th=localStorage.getItem('nirnay-theme');if(th)root.setAttribute('data-theme',th);var sm=localStorage.getItem('nirnay-model');if(sm)model=sm}catch(e){}
function toast(t){var e=$('toast');e.textContent=t;e.classList.add('on');clearTimeout(toast.t);toast.t=setTimeout(function(){e.classList.remove('on')},2400)}
function esc(s){return String(s).replace(/[&<>"]/g,function(c){return{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]})}
function money(v){return '$'+(v>=0.1||v===0?v.toFixed(2):v.toFixed(3))}
function fmtT(s){return Math.floor(s/3600)+'h '+Math.floor(s%3600/60)+'m'}
function sleep(ms){return new Promise(function(r){setTimeout(r,ms)})}
function cap(s){return s.charAt(0).toUpperCase()+s.slice(1)}

/* ---------- preview data (used only when no server answers) ---------- */
var F='\x60\x60\x60';
var F4='\x60\x60\x60\x60',DEMO_HTML='<!DOCTYPE html>\n<html lang="en">\n<head>\n  <meta charset="utf-8">\n  <title>Hello</title>\n  <link rel="stylesheet" href="style.css">\n</head>\n<body>\n  <h1 id="x">Hello from Lumen AI</h1>\n  <scr'+'ipt src="script.js"></scr'+'ipt>\n</body>\n</html>\n',DEMO_CSS='body{font-family:system-ui;margin:40px}\nh1{font-weight:500}\n',DEMO_JS='document.getElementById("x").textContent="Hello from Lumen AI (preview works)";\n';
function demoBlocks(kind){return[['index.html',DEMO_HTML],['style.css',DEMO_CSS],['script.js',DEMO_JS]].map(function(x){return F4+kind+':'+x[0]+'\n'+x[1]+F4+'\n'}).join('\n')}
var DEMO_TXT='Here’s your page.\n\n'+demoBlocks('artifact')+'\nDo you want the files too?\n\n'+F+'ask\n{"questions":[{"q":"Do you want the files too?","type":"yesno"}]}\n'+F+'\n';
var DEMO_FILES='Here are your files.\n\n'+demoBlocks('file');
function demoMe(){return{email:'you@example.com',is_admin:true,plan:'free',daily:0.18,paid:0,daily_total:0.25,resets_in:22320,contact:'admin@yoursite.com',models:[
{id:'nirnay-fast',label:'Lumen 1.1 Fast',desc:'Free. Quickest answers, lowest credit use',level:1,group:'Lumen 1.1',locked:false},
{id:'nirnay-medium',label:'Lumen 1.1 Medium',desc:'Free. Best mix of speed and quality',level:2,group:'Lumen 1.1',locked:false},
{id:'nirnay-advanced',label:'Lumen 1.1 Advanced',desc:'Deeper reasoning for harder tasks',level:3,group:'Lumen 1.1',locked:true},
{id:'claude-haiku',label:'Claude Haiku 5.5',desc:'Quick and light',level:3,group:'Claude',locked:false},
{id:'claude-sonnet',label:'Claude Sonnet 5.5',desc:'Balanced quality for most work',level:3,group:'Claude',locked:false},
{id:'claude-opus',label:'Claude Opus 5.5',desc:'Strongest for code and long tasks',level:3,group:'Claude',locked:false},
{id:'claude-fable',label:'Claude Fable 5.2',desc:'Newest and most capable',level:3,group:'Claude',locked:true}]}}
function demoApi(p,o){
  var m=(o&&o.method)||'GET',R=function(x){return Promise.resolve(x)};
  if(p==='/api/me')return R(me);
  if(p==='/api/chats')return R(m==='GET'?[{id:1,title:'Plan my launch pricing'},{id:2,title:'Fix my Python login bug'},{id:3,title:'Explain SQL joins simply'}]:{id:Date.now(),title:'New chat'});
  if(/^\/api\/chats\/\d+$/.test(p))return R(m==='GET'?[{role:'user',content:'How should I price my plans?'},{role:'assistant',content:'Start with a **free daily credit** and one paid plan:\n\n- Price above your cost\n- Keep Fast cheap\n- Review usage weekly'}]:{ok:true});
  if(p==='/api/admin/overview')return R({users:128,active:41,spent:6.82,likes:12,dislikes:2,settings:{provider:'mock',daily_credit:'0.25',daily_cap:'15',markup:'1.0',contact:'admin@yoursite.com'},keys:{gemini:false,claude:false},models:[{id:'fast',label:'Fast',enabled:1,paid_only:0,in_price:0.1,out_price:0.4},{id:'balanced',label:'Balanced',enabled:1,paid_only:0,in_price:0.3,out_price:2.5},{id:'advanced',label:'Advanced',enabled:1,paid_only:1,in_price:1.25,out_price:10}]});
  if(p==='/api/admin/users')return R([{id:1,email:'amir@mail.com',plan:'pro',suspended:0,is_admin:0,daily_balance:0.12,paid_balance:4.1},{id:2,email:'sara@mail.com',plan:'free',suspended:0,is_admin:0,daily_balance:0.18,paid_balance:0},{id:3,email:'john@mail.com',plan:'free',suspended:1,is_admin:0,daily_balance:0,paid_balance:0}]);
  toast('Preview only: nothing is saved');return R({ok:true});
}

/* ---------- API ---------- */
async function api(p,o){
  if(demo)return demoApi(p,o);
  o=o||{};var r;
  try{r=await fetch(p,{method:o.method||'GET',credentials:'same-origin',headers:{'Content-Type':'application/json'},body:o.method&&o.method!=='GET'?JSON.stringify(o.body||{}):undefined})}
  catch(e){throw{status:0,msg:'Can’t reach the server. Check your connection.'}}
  var j=null;try{j=await r.json()}catch(e){}
  if(!r.ok){var m=j&&j.detail;if(typeof m!=='string')m='That didn’t work. Check what you entered.';throw{status:r.status,msg:m}}
  if(j===null)throw{status:r.status,msg:'Unexpected response'};
  return j;
}

/* ---------- markdown (safe: everything is escaped first) ---------- */
var SPARK='<svg class="spark" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2c.6 5.6 4.4 9.4 10 10-5.6.6-9.4 4.4-10 10-.6-5.6-4.4-9.4-10-10 5.6-.6 9.4-4.4 10-10z" fill="currentColor"/></svg>';
function fmtText(s){
  return s.replace(/\*\*([^*\n]+)\*\*/g,'<b>$1</b>')
    .replace(/(^|[^*\w])\*([^*\s][^*\n]*?)\*(?![*\w])/g,'$1<i>$2</i>')
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^)\s]+)\)/g,'<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
}
function inl(s){return s.split(/(`[^`\n]+`)/).map(function(p,i){return i%2?'<code class="ic">'+esc(p.slice(1,-1))+'</code>':fmtText(esc(p))}).join('')}
var RX={h:/^(#{1,4})\s+(.*)$/,hr:/^\s*([-*_])\1{2,}\s*$/,q:/^\s*>\s?/,ul:/^\s*[-*+]\s+/,ol:/^\s*\d+[.)]\s+/,tb:/^\s*\|.*\|\s*$/,sep:/^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/};
function starts(l){return RX.h.test(l)||RX.hr.test(l)||RX.q.test(l)||RX.ul.test(l)||RX.ol.test(l)}
function cells(l){l=l.trim();if(l.charAt(0)==='|')l=l.slice(1);if(l.charAt(l.length-1)==='|')l=l.slice(0,-1);return l.split('|').map(function(c){return c.trim()})}
function blocks(t){
  var L=t.split('\n'),h='',i=0,m;
  while(i<L.length){
    var l=L[i];
    if(!l.trim()){i++;continue}
    if((m=l.match(RX.h))){h+='<p class="h h'+m[1].length+'">'+inl(m[2])+'</p>';i++;continue}
    if(RX.hr.test(l)){h+='<hr>';i++;continue}
    if(RX.q.test(l)){var q=[];while(i<L.length&&RX.q.test(L[i])){q.push(inl(L[i].replace(RX.q,'')));i++}h+='<blockquote>'+q.join('<br>')+'</blockquote>';continue}
    if(RX.tb.test(l)&&i+1<L.length&&RX.sep.test(L[i+1])){
      var hd=cells(l),rows=[];i+=2;
      while(i<L.length&&RX.tb.test(L[i])){rows.push(cells(L[i]));i++}
      h+='<div class="tw"><table><thead><tr>'+hd.map(function(c){return'<th>'+inl(c)+'</th>'}).join('')+'</tr></thead><tbody>'+rows.map(function(r){return'<tr>'+r.map(function(c){return'<td>'+inl(c)+'</td>'}).join('')+'</tr>'}).join('')+'</tbody></table></div>';continue}
    if(RX.ul.test(l)||RX.ol.test(l)){
      var ord=RX.ol.test(l),rx=ord?RX.ol:RX.ul,it=[];
      while(i<L.length&&(RX.ul.test(L[i])||RX.ol.test(L[i])||(/^\s{2,}\S/.test(L[i])&&it.length))){
        if(rx.test(L[i])){it.push(inl(L[i].replace(rx,'')))}
        else if(RX.ul.test(L[i])||RX.ol.test(L[i])){break}
        else{it[it.length-1]+='<br>'+inl(L[i].trim())}
        i++}
      h+=(ord?'<ol>':'<ul>')+it.map(function(x){return'<li>'+x+'</li>'}).join('')+(ord?'</ol>':'</ul>');continue}
    var p=[];
    while(i<L.length&&L[i].trim()&&(p.length===0||!starts(L[i]))){p.push(inl(L[i]));i++}
    h+='<p>'+p.join('<br>')+'</p>';
  }
  return h}
function fmtSize(n){return n<1024?n+' B':(n/1024).toFixed(1)+' KB'}
var FREG={};
var IC_DL='<svg viewBox="0 0 24 24"><path d="M12 4v11m0 0l-4-4m4 4l4-4"/><path d="M5 19h14"/></svg>';
var TYPES={html:'HTML',htm:'HTML',json:'JSON',md:'Markdown',css:'CSS',js:'JavaScript',ts:'TypeScript',py:'Python',txt:'Text',csv:'CSV',xml:'XML',yml:'YAML',yaml:'YAML',sh:'Shell',sql:'SQL',java:'Java',c:'C',cpp:'C++',php:'PHP',rb:'Ruby',go:'Go',rs:'Rust',svg:'SVG',env:'Env',toml:'TOML',ini:'INI',pdf:'PDF',docx:'Word'};
var LEXT={python:'py',javascript:'js',js:'js',typescript:'ts',ts:'ts',html:'html',css:'css',json:'json',bash:'sh',sh:'sh',shell:'sh',sql:'sql',java:'java',markdown:'md',md:'md',yaml:'yml',yml:'yml',xml:'xml',c:'c',cpp:'cpp',php:'php',go:'go',rust:'rs',ruby:'rb'};
function ext(n){var m=/\.([A-Za-z0-9]+)$/.exec(n);return m?m[1].toLowerCase():''}
function cleanPath(s){s=String(s||'').trim().replace(/\\/g,'/').replace(/^\.?\/+/,'');if(!s||s.length>100||/(^|\/)\.\.(\/|$)/.test(s)||!/^[\w.\- \/]+$/.test(s))return'';return s}
function hash(s){var h=2166136261;for(var i=0;i<s.length;i++){h^=s.charCodeAt(i);h=Math.imul(h,16777619)}return(h>>>0).toString(36)}
var PREV_RX=/^(html?|svg|md|markdown|csv|pdf|docx)$/;
function fileCard(raw,code,closed){
  var name=cleanPath(raw)||'file.txt',e=ext(name),ty=TYPES[e]||(e?e.toUpperCase():'File'),tag=esc((e||'file').slice(0,4));
  if(!closed){var n=code?(code.match(/\n/g)||[]).length+1:0;return'<div class="fcard busy"><span class="fic">'+tag+'</span><div class="fi"><b>'+esc(name)+'</b><small>Writing… '+n+' lines</small></div></div>'}
  var content=code.replace(/\n$/,'')+'\n',id='f'+hash(name+'\0'+content);FREG[id]={name:name,content:content};
  return'<div class="fcard" data-f="'+id+'" role="button" tabindex="0"><span class="fic">'+tag+'</span><div class="fi"><b>'+esc(name)+'</b><small>'+ty+' · '+fmtSize(content.length)+'</small></div>'+(PREV_RX.test(e)?'<button class="fpv" data-fp="'+id+'">Preview</button>':'')+'<button class="fdl" data-fd="'+id+'" aria-label="Download '+esc(name)+'">'+IC_DL+'</button></div>'}
function garbledOpen(ln){
  if(ln.length>120)return'';
  var m=/^ {0,3}([^\n]*?)\b(artifact|file|patch):[ \t]*([\w.\-\/]+\.[A-Za-z0-9]+)[ \t]*$/i.exec(ln);
  if(m){
    var pre=m[1],k=m[2].toLowerCase();
    var ok=pre===''?(k!=='file'):(/[`^~]/.test(pre)&&/^[^\w\n]*(<[^>]{0,20}>[^\w\n]*)*$/.test(pre));
    if(ok)return k+':'+m[3]}
  var l=/^ {0,3}`{1,2}[ \t]*([A-Za-z]{2,12}):[ \t]*([\w.\-\/]+\.[A-Za-z0-9]{1,6})[ \t]*$/.exec(ln);
  return l?(/\.html?$/i.test(l[2])?'artifact:':'file:')+l[2]:''}
function scan(src){
  var L=String(src).split('\n'),out=[],tx=[],cur=null,pos=0,auto=0,m;
  function flush(){if(tx.length){out.push({t:'text',s:tx.join('\n')});tx=[]}}
  function done(){
    var info=cur.info,ls=cur.lines,f='',mm;
    if(info!=='ask'){
      if((mm=/(?:^|\s)(file|artifact|patch):\s*(\S+)/i.exec(info))){f=mm[2];cur.art=/^artifact$/i.test(mm[1]);cur.patch=/^patch$/i.test(mm[1])}
      else if(ls.length&&/^\s*(file|artifact|patch):\s*\S/i.test(ls[0])){mm=/^\s*(file|artifact|patch):\s*(\S+)/i.exec(ls.shift());f=mm[2];cur.art=/^artifact$/i.test(mm[1]);cur.patch=/^patch$/i.test(mm[1])}
      else if(cur.n>=4&&(mm=/^([A-Za-z]{2,12}):\s*([\w.\-\/]+\.[A-Za-z0-9]{1,6})$/.exec(info))){f=mm[2];cur.art=/\.html?$/i.test(f)}
      else if(ls.length>100){var le=(info||'').toLowerCase().split(/\s/)[0];f='code'+(auto++?'-'+auto:'')+'.'+(LEXT[le]||'txt')}}
    cur.file=f;cur.code=ls.join('\n');out.push(cur);cur=null}
  for(var i=0;i<L.length;i++){
    var ln=L[i];
    if(cur){
      if(cur.imp){cur.lines.push(ln);cur.raw+='\n'+ln;if(/<\/html>\s*$/i.test(ln)){cur.closed=true;cur.end=pos+ln.length+1;done()}}
      else{
        m=/^ {0,3}(`{2,})[ \t]*$/.exec(ln);
        if(m&&m[1].length>=cur.n){cur.closed=true;cur.raw+='\n'+ln;cur.end=pos+ln.length+1;done()}
        else{cur.lines.push(ln);cur.raw+='\n'+ln}}
    }else{
      m=/^ {0,3}(`{3,})(.*)$/.exec(ln);var gi;
      if(m&&m[2].indexOf('`')<0){flush();cur={t:'code',n:m[1].length,info:m[2].trim(),lines:[],closed:false,raw:ln,off:pos,end:0,file:'',art:false,code:''}}
      else if((gi=garbledOpen(ln))){flush();cur={t:'code',n:2,info:gi,lines:[],closed:false,raw:ln,off:pos,end:0,file:'',art:false,code:''}}
      else if(/^\s*(<!doctype html|<html[\s>])/i.test(ln)){flush();cur={t:'code',n:3,imp:true,info:'artifact:index.html',lines:[ln],closed:false,raw:ln,off:pos,end:0,file:'',art:false,code:''};
        if(/<\/html>\s*$/i.test(ln)){cur.closed=true;cur.end=pos+ln.length+1;done()}}
      else tx.push(ln)
    }
    pos+=ln.length+1}
  if(cur){cur.end=Infinity;done()}
  flush();return out}
function fenceOpen(t){var g=scan(t),l=g[g.length-1];return!!(l&&l.t==='code'&&!l.closed)}
function extractFiles(src,filesOnly){
  var out=[],seen={};
  scan(src).forEach(function(g){
    if(g.t!=='code'||!g.closed||!g.file||g.patch||(filesOnly&&g.art))return;
    var nm=cleanPath(g.file)||'file.txt',k=nm,n=1;
    while(seen[k]){n++;k=nm.replace(/(\.[^.\/]+)?$/,'-'+n+'$1')}
    seen[k]=1;out.push({name:k,content:g.code.replace(/\n$/,'')+'\n'})});
  return out}
/* ---------- edits: patch blocks are applied to the latest version of the file ---------- */
var VER={},PC={};
function resetVer(){VER={};PC={}}
function setVer(n,c,a){n=cleanPath(n);if(n)VER[n]={content:c,art:!!a}}
function verList(){return Object.keys(VER).map(function(k){return{name:k,content:VER[k].content}})}
function findPage(n){n=cleanPath(n);for(var k in VER){if(VER[k].art&&/^html?$/i.test(ext(k))&&assetRefs(VER[k].content,k,verList()).some(function(r){return r.name===n}))return{name:k,content:VER[k].content}}return null}
function offs(tl,i,len){var st=tl.slice(0,i).join('\n').length+(i?1:0);return{i:st,len:tl.slice(i,i+len).join('\n').length}}
function looseFind(txt,s,full){
  var tl=txt.split('\n'),nz=full?function(x){return x.trim()}:function(x){return x.replace(/\s+$/,'')},sl=s.split('\n').map(nz);
  for(var i=0;i+sl.length<=tl.length;i++){var ok=true;for(var j=0;j<sl.length;j++)if(nz(tl[i+j])!==sl[j]){ok=false;break}
    if(ok){var o=offs(tl,i,sl.length);return{i:o.i,s:txt.substr(o.i,o.len)}}}
  return null}
function anchorFind(txt,s){
  var tl=txt.split('\n'),sl=s.split('\n').map(function(x){return x.trim()}).filter(Boolean);
  if(sl.length<2)return null;
  var first=sl[0],last=sl[sl.length-1],hit=[];
  tl.forEach(function(x,i){if(x.trim()===first)hit.push(i)});
  if(hit.length!==1)return null;
  var i=hit[0];
  for(var j=i+1;j<tl.length&&j<=i+sl.length+40;j++){if(tl[j].trim()===last){var o=offs(tl,i,j-i+1);return{i:o.i,s:txt.substr(o.i,o.len)}}}
  return null}
function resolvePatch(g){
  var k=hash(g.raw||g.code);if(PC[k])return PC[k];
  var nm=cleanPath(g.file),b=VER[nm];
  if(/^\s*(<!doctype html|<html[\s>])/i.test(g.code)&&!/<{5,9}[ \t]*SEARCH/.test(g.code))return(PC[k]={ok:true,content:g.code.replace(/\n$/,'')+'\n',art:b?b.art:true});
  if(!b)return{ok:false,why:'I couldn’t find the earlier version of '+nm+' to edit.'};
  var txt=b.content,n=0,rx=/<{5,9}[ \t]*SEARCH[^\n]*\r?\n([\s\S]*?)\r?\n={5,9}[ \t]*\r?\n([\s\S]*?)\r?\n?>{5,9}[ \t]*REPLACE/g,m;
  while((m=rx.exec(g.code))){
    n++;var s=m[1],r=m[2],i=txt.indexOf(s);
    if(i<0){var lf=looseFind(txt,s)||looseFind(txt,s,true)||anchorFind(txt,s);if(lf){i=lf.i;s=lf.s}}
    if(i<0||!s)return{ok:false,why:'That edit didn’t match the current '+nm+'.'};
    txt=txt.slice(0,i)+r+txt.slice(i+s.length)}
  if(!n)return{ok:false,why:'That edit was not readable.'};
  return(PC[k]={ok:true,content:txt,art:b.art})}
function editCard(n){var name=cleanPath(n)||'file',e=ext(name);return'<div class="fcard busy"><span class="fic">edit</span><div class="fi"><b>'+esc(name)+'</b><small>Editing…</small></div></div>'}
function patchFail(n,why){return'<div class="aq"><p>'+esc(why)+'</p><button class="contbtn" data-pfix="'+esc(cleanPath(n)||'file')+'">Send full file</button></div>'}
var SRCH_RX=/\[web_(?:search|fetch):[^\]\n]*\](?:[ \t]*\(not executed:[^)]*\))?/gi;
function noSrch(t){return t.replace(SRCH_RX,'').replace(/\[web_(?:search|fetch):[^\]]*$/i,'')}
function scrubMarks(t){t=noSrch(t);if(!/(<{5,}|>{5,})\s*(SEARCH|REPLACE)/.test(t))return t;return t.replace(/^[ \t]*(<{5,}[ \t]*SEARCH.*|>{5,}[ \t]*REPLACE.*|={5,})[ \t]*$/gm,'')}
function plain(t){return scan(t).map(function(g){if(g.t==='text')return noSrch(g.s).replace(/<ask>[\s\S]*?<\/ask>/gi,'');if(g.info==='ask')return'';return g.file?'[File: '+g.file+']':g.raw}).join('\n')}
function askCard(code){
  var d;try{d=JSON.parse(code)}catch(e){return''}
  var qs=((d&&d.questions)||(Array.isArray(d)?d:[])).slice(0,1);
  return qs.map(function(q){var t=typeof q==='string'?q:(q&&q.q)||'';return t?'<p>'+esc(String(t))+'</p>':''}).join('')}
var ART_RX=/^(html?|svg|pdf|docx|md|markdown)$/;
var ART_KIND={html:'web page',htm:'web page',svg:'graphic',pdf:'document',docx:'document',md:'document',markdown:'document'};
var IC_GO='<svg viewBox="0 0 24 24"><path d="M9 6l6 6-6 6"/></svg>';
var IC_ART='<svg viewBox="0 0 24 24"><rect x="8" y="3" width="13" height="13" rx="3.5"/><path d="M16 19.5a2.5 2.5 0 0 1-2.5 1.5H6.5A3.5 3.5 0 0 1 3 17.5v-7A3.5 3.5 0 0 1 6.5 7"/></svg>';
function pretty(n){return n.replace(/[-_]+/g,' ').replace(/\s+/g,' ').trim().replace(/\b\w/g,function(c){return c.toUpperCase()})}
function artTitle(nm,content,e){
  var t='',m;
  if(/^html?$/.test(e)){m=/<title[^>]*>([\s\S]*?)<\/title>/i.exec(content);if(m)t=m[1].replace(/\s+/g,' ').trim()}
  else if(/^(md|markdown)$/.test(e)){m=/^\s*#{1,3}\s+(.+)$/m.exec(content);if(m)t=m[1].replace(/[*_`]/g,'').trim()}
  if(!t){var b=nm.split('/').pop().replace(/\.[^.]+$/,'');t=/^(index|main|untitled|page|home)$/i.test(b)?({'web page':'Web page',graphic:'Graphic',document:'Document'}[ART_KIND[e]]||'Artifact'):pretty(b)}
  return t.length>60?t.slice(0,57)+'…':t}
var _fc={k:null};
function ctxInfo(ctx){
  if(_fc.k===ctx)return _fc;
  var all=extractFiles(ctx),fold={},artHtml=scan(ctx).some(function(g){return g.t==='code'&&g.art&&g.file&&/^html?$/i.test(ext(g.file))});
  all.forEach(function(x){if(/^html?$/i.test(ext(x.name)))assetRefs(x.content,x.name,all).forEach(function(r){fold[r.name]=1})});
  _fc={k:ctx,all:all,fold:fold,artHtml:artHtml};return _fc}
function artCard(g,ctx){
  var nm=cleanPath(g.file)||'page.html',e=ext(nm),kind=ART_KIND[e]||'document';
  if(!g.closed){var n=g.code?(g.code.match(/\n/g)||[]).length+1:0;return'<div class="fcard busy art"><span class="fic ai">'+IC_ART+'</span><div class="fi"><b>Creating '+kind+'…</b><small>'+n+' lines</small></div></div>'}
  var content=g.code.replace(/\n$/,'')+'\n',files=[{name:nm,content:content}];
  if(/^html?$/.test(e))files=files.concat(assetRefs(content,nm,verList().concat(ctxInfo(ctx).all)));
  var title=artTitle(nm,content,e),id='f'+hash('A'+nm+'\0'+content+'\0'+files.map(function(x){return x.content}).join('\0'));
  FREG[id]={name:nm,content:content,title:title,art:true,files:files};
  return'<div class="fcard art" data-f="'+id+'" role="button" tabindex="0"><span class="fic ai">'+IC_ART+'</span><div class="fi"><b>'+esc(title)+'</b><small>Artifact · '+cap(kind)+'</small></div><span class="fgo" aria-hidden="true">'+IC_GO+'</span></div>'}
var MSUP={'0':'⁰','1':'¹','2':'²','3':'³','4':'⁴','5':'⁵','6':'⁶','7':'⁷','8':'⁸','9':'⁹','n':'ⁿ','+':'⁺','-':'⁻'},MSUB={'0':'₀','1':'₁','2':'₂','3':'₃','4':'₄','5':'₅','6':'₆','7':'₇','8':'₈','9':'₉'};
var MSYM={times:'×',div:'÷',cdot:'·',pm:'±',mp:'∓',approx:'≈',neq:'≠',ne:'≠',leq:'≤',le:'≤',geq:'≥',ge:'≥',rightarrow:'→',to:'→',leftarrow:'←',infty:'∞',pi:'π',theta:'θ',alpha:'α',beta:'β',gamma:'γ',delta:'δ',Delta:'Δ',lambda:'λ',mu:'μ',omega:'ω',Omega:'Ω',sigma:'σ',rho:'ρ',phi:'φ',epsilon:'ε',eta:'η',tau:'τ',degree:'°',circ:'°',propto:'∝',sum:'Σ',int:'∫',partial:'∂',nabla:'∇',ldots:'…',dots:'…',cdots:'⋯'};
function mathBody(x){
  var prev;
  x=x.replace(/\\(?:left|right|displaystyle|mathrm|mathbf|boldsymbol)(?![A-Za-z])\s*/g,'');
  x=x.replace(/\\text\{([^{}]*)\}/g,'$1').replace(/\\(?:vec|hat|bar)\{([^{}]*)\}/g,'$1');
  do{prev=x;x=x.replace(/\\frac\{([^{}]*)\}\{([^{}]*)\}/g,function(_,a,b){return(/^\w+$/.test(a)?a:'('+a+')')+'/'+(/^\w+$/.test(b)?b:'('+b+')')}).replace(/\\sqrt\{([^{}]*)\}/g,'√($1)')}while(x!==prev);
  x=x.replace(/\\([A-Za-z]+)/g,function(m,k){return MSYM[k]!==undefined?MSYM[k]:m});
  x=x.replace(/\^\{([^{}]*)\}|\^(\w)/g,function(m,a,b){var v=a!==undefined?a:b;return v.split('').every(function(c){return MSUP[c]})?v.split('').map(function(c){return MSUP[c]}).join(''):'^('+v+')'});
  x=x.replace(/_\{([^{}]*)\}|_(\w)/g,function(m,a,b){var v=a!==undefined?a:b;return/^\d+$/.test(v)?v.split('').map(function(c){return MSUB[c]}).join(''):'_'+v});
  x=x.replace(/\\[,;:! ]/g,' ').replace(/\\%/g,'%').replace(/\\\$/g,'$').replace(/\\([{}])/g,'$1').replace(/[{}]/g,'');
  return x.replace(/\s{2,}/g,' ').trim()}
function mathLite(t){
  if(t.indexOf('$')<0&&t.indexOf('\\')<0)return t;
  return t.split(/(`[^`\n]*`)/).map(function(p,i){if(i%2)return p;
    return p.replace(/\$\$([\s\S]+?)\$\$|\\\(([\s\S]+?)\\\)|\\\[([\s\S]+?)\\\]|\$([^\s$](?:[^$\n]{0,200}?[^\s$])?)\$/g,function(m,a,b,c,d){
      if(d&&!/[\\^_=]/.test(d)&&!/^[\d(][\d.,\s+\-*\/()×]*[\d)]$/.test(d))return m;
      return mathBody(a||b||c||d||'')})}).join('')}
function textAsk(t){
  var re=/<ask>\s*([\s\S]*?)\s*<\/ask>/gi,o='',last=0,m;
  while((m=re.exec(t))){o+=blocks(t.slice(last,m.index))+askCard(m[1]);last=m.index+m[0].length}
  var rest=t.slice(last),k=rest.search(/<ask>/i);
  if(k>=0)rest=rest.slice(0,k);
  rest=rest.replace(/<a(s(k)?)?$/i,'');
  return o+blocks(rest)}
function md(src,ctx){
  ctx=ctx||src;var h='';
  scan(src).forEach(function(g){
    if(g.t==='text'){h+=textAsk(mathLite(scrubMarks(g.s)));return}
    if(g.info==='ask'){h+=g.closed?askCard(g.code):'';return}
    if(g.patch){
      if(!g.closed){h+=editCard(g.file);return}
      var pr=resolvePatch(g);
      if(!pr.ok){h+=patchFail(g.file,pr.why);return}
      setVer(g.file,pr.content,pr.art);
      var he=pr.art&&/^(css|js|mjs)$/i.test(ext(g.file))?findPage(g.file):null;
      g=he?{t:'code',closed:true,file:he.name,art:true,code:he.content,info:'',raw:''}:{t:'code',closed:true,file:g.file,art:pr.art,code:pr.content,info:g.info,raw:g.raw}
    }else if(g.file&&g.closed)setVer(g.file,g.code.replace(/\n$/,'')+'\n',g.art);
    if(g.file){
      var e=ext(g.file);
      if(g.art){
        if(ART_RX.test(e)){h+=artCard(g,ctx);return}
        if(/^(css|js|mjs)$/.test(e)){var ci=ctxInfo(ctx);if(ci.artHtml&&(!g.closed||ci.fold[cleanPath(g.file)]))return}
      }
      h+=fileCard(g.file,g.code,g.closed);return}
    h+='<pre><div class="ph"><span>'+esc(g.info||'code')+'</span><span class="pb"><button class="cp">Copy</button><button class="cs" data-l="'+esc(g.info.toLowerCase())+'">Save</button></span></div><code>'+esc(g.code.replace(/\n$/,''))+'</code></pre>'});
  return h}
/* ---------- ask cards ---------- */
function askPick(btn){var q=btn.closest('.aq'),c=q.closest('.askc');if(c.classList.contains('done'))return;
  q.querySelectorAll('[data-ao]').forEach(function(x){x.classList.remove('on')});btn.classList.add('on');var ti=q.querySelector('.at input');if(ti)ti.value='';q.dataset.a=btn.dataset.ao;askNext(c)}
function askText(q){var c=q.closest('.askc');if(c.classList.contains('done'))return;var v=q.querySelector('input').value.trim();if(!v)return;q.querySelectorAll('[data-ao]').forEach(function(x){x.classList.remove('on')});q.dataset.a=v;q.classList.add('ok');askNext(c)}
function askNext(c){if(c.dataset.n==='1'){askSend(c);return}var all=[].every.call(c.querySelectorAll('.aq'),function(x){return x.dataset.a}),g=c.querySelector('[data-askgo]');if(g)g.disabled=!all}
function askSend(c){
  if(busy||c.classList.contains('done'))return;
  var qs=[].slice.call(c.querySelectorAll('.aq')),t=qs.length===1?qs[0].dataset.a:qs.map(function(x){return x.dataset.q+' '+x.dataset.a}).join('\n');
  if(!t)return;
  if(submit(t)!==false)c.classList.add('done')}
function lockAsks(){document.querySelectorAll('.askc').forEach(function(c){c.classList.add('done')})}
function lockOldAsks(){var l=thread.lastElementChild;document.querySelectorAll('.askc').forEach(function(c){if(!l||!l.classList.contains('ai')||!l.contains(c))c.classList.add('done')})}
/* ---------- PDF and Word from Markdown ---------- */
function docBody(src){return scan(src).map(function(g){return g.t==='text'?blocks(g.s):'<pre><code>'+esc(g.code)+'</code></pre>'}).join('')}
function docHtml(src){return docShell(docBody(src))}
function docShell(body){
  return'<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>@page{margin:16mm}*{box-sizing:border-box}body{font:15px/1.65 system-ui,-apple-system,"Segoe UI",Roboto,"Noto Sans","Noto Sans Devanagari",sans-serif;color:#111;background:#fff;max-width:780px;margin:0 auto;padding:22px 18px}.h{font-weight:700;line-height:1.25;margin:1.3em 0 .4em}.h1{font-size:28px}.h2{font-size:22px}.h3{font-size:18px}p{margin:.6em 0}.tw{overflow:auto}table{border-collapse:collapse;width:100%;margin:12px 0}th,td{border:1px solid #bbb;padding:6px 10px;text-align:left}th{background:#f1f1f2}pre{background:#f4f4f5;padding:12px;border-radius:8px;white-space:pre-wrap;word-break:break-word;font:13px/1.5 ui-monospace,Menlo,monospace}code{font-family:ui-monospace,Menlo,monospace}blockquote{border-left:3px solid #ccc;margin:8px 0;padding-left:12px;color:#444}ul,ol{padding-left:22px}img{max-width:100%}</style></head><body>'+body+'</body></html>'}
function printPdf(src){
  var f=document.createElement('iframe');f.setAttribute('aria-hidden','true');
  f.style.cssText='position:fixed;right:0;bottom:0;width:1px;height:1px;border:0;opacity:0;pointer-events:none';
  f.onload=function(){try{f.contentWindow.focus();f.contentWindow.print()}catch(e){toast('Couldn’t open the print screen')}setTimeout(function(){f.remove()},60000)};
  f.srcdoc=docHtml(src);document.body.appendChild(f);toast('Choose “Save as PDF” on the print screen')}
function buildDocx(src){
  function x(t){return String(t).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}
  function rp(o){return'<w:rPr>'+(o.f?'<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/>':'')+(o.b?'<w:b/>':'')+(o.i?'<w:i/>':'')+(o.sz?'<w:sz w:val="'+o.sz+'"/>':'')+'</w:rPr>'}
  function r(s,o){return s?'<w:r>'+rp(o)+'<w:t xml:space="preserve">'+x(s)+'</w:t></w:r>':''}
  function runs(t,base){
    var o='',re=/(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`)/g,last=0,m;
    while((m=re.exec(t))){o+=r(t.slice(last,m.index),base);var k=m[0];
      if(k.charAt(0)==='`')o+=r(k.slice(1,-1),Object.assign({},base,{f:1}));
      else if(k.slice(0,2)==='**')o+=r(k.slice(2,-2),Object.assign({},base,{b:1}));
      else o+=r(k.slice(1,-1),Object.assign({},base,{i:1}));
      last=m.index+k.length}
    return o+r(t.slice(last),base)}
  function para(t,base,ppr){return'<w:p><w:pPr><w:spacing w:after="120"/>'+(ppr||'')+'</w:pPr>'+runs(t,base)+'</w:p>'}
  function cs(z){return z.trim().replace(/^\||\|$/g,'').split('|').map(function(c){return c.trim()})}
  function tbl(rows){
    var o='<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/><w:tblBorders>'+['top','left','bottom','right','insideH','insideV'].map(function(s){return'<w:'+s+' w:val="single" w:sz="4" w:space="0" w:color="999999"/>'}).join('')+'</w:tblBorders></w:tblPr>';
    rows.forEach(function(rw,ri){o+='<w:tr>'+rw.map(function(c){return'<w:tc><w:tcPr><w:tcW w:w="0" w:type="auto"/></w:tcPr>'+para(c,ri?{}:{b:1})+'</w:tc>'}).join('')+'</w:tr>'});
    return o+'</w:tbl><w:p/>'}
  var body='';
  scan(src).forEach(function(g){
    if(g.t==='code'){g.code.split('\n').forEach(function(l){body+=para(l||' ',{f:1,sz:20})});return}
    var L=g.s.split('\n'),i=0,m;
    while(i<L.length){
      var l=L[i];
      if(!l.trim()){i++;continue}
      if((m=/^(#{1,6})\s+(.*)$/.exec(l))){body+=para(m[2],{b:1,sz:[0,40,32,28,26,24,24][m[1].length]});i++;continue}
      if(/^\s*\|.*\|\s*$/.test(l)&&i+1<L.length&&/^\s*\|?[\s:|-]+\|?\s*$/.test(L[i+1])&&/-/.test(L[i+1])){
        var rows=[cs(l)];i+=2;while(i<L.length&&/^\s*\|.*\|\s*$/.test(L[i])){rows.push(cs(L[i]));i++}
        body+=tbl(rows);continue}
      if((m=/^\s*[-*+]\s+(.*)$/.exec(l))){body+=para('• '+m[1],{},'<w:ind w:left="540" w:hanging="270"/>');i++;continue}
      if((m=/^\s*(\d+)[.)]\s+(.*)$/.exec(l))){body+=para(m[1]+'. '+m[2],{},'<w:ind w:left="540" w:hanging="360"/>');i++;continue}
      if(/^\s*([-*_]\s*){3,}$/.test(l)){i++;continue}
      if((m=/^>\s?(.*)$/.exec(l))){body+=para(m[1],{i:1},'<w:ind w:left="360"/>');i++;continue}
      body+=para(l.trim(),{});i++}});
  var X='<?xml version="1.0" encoding="UTF-8" standalone="yes"?>';
  var doc=X+'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'+body+'<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134" w:header="708" w:footer="708" w:gutter="0"/></w:sectPr></w:body></w:document>';
  var ct=X+'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>';
  var rels=X+'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>';
  var z=zipFiles([{path:'[Content_Types].xml',content:ct},{path:'_rels/.rels',content:rels},{path:'word/document.xml',content:doc}]);
  return new Blob([z],{type:'application/vnd.openxmlformats-officedocument.wordprocessingml.document'})}
function downloadFile(f){
  if(f.files&&f.files.length>1){downloadZip(f.files,((f.title||'files').toLowerCase().replace(/[^a-z0-9]+/g,'-').replace(/^-|-$/g,'')||'files')+'.zip');return}
  var n=f.name.split('/').pop(),e=ext(n);
  if(e==='docx'){dl(buildDocx(f.content),n);return}
  if(e==='pdf'){printPdf(f.content);return}
  dl(new Blob([f.content],{type:'text/plain'}),n)}
function msgTxt(el){var m=el.closest('.msg');return(m&&m._t)||''}
function normPath(base,rel){
  if(/^(https?:|data:|blob:|\/\/|#)/i.test(rel))return null;
  rel=rel.split('#')[0].split('?')[0];
  var parts=(rel.charAt(0)==='/'?[]:base.split('/').slice(0,-1)).concat(rel.split('/')),out=[];
  parts.forEach(function(p){if(p==='..')out.pop();else if(p&&p!=='.')out.push(p)});
  return out.join('/')}
function findAsset(map,name,rel){var p=normPath(name,rel);if(p===null)return null;return map[p.toLowerCase()]||map[p.split('/').pop().toLowerCase()]||null}
function assetRefs(html,name,all){
  var map={},out=[],seen={};all.forEach(function(x){map[x.name.toLowerCase()]=x});
  function add(rel){var f=findAsset(map,name,rel);if(f&&f.name!==name&&!seen[f.name]){seen[f.name]=1;out.push(f)}}
  html.replace(/<link\b[^>]*>/gi,function(tag){if(/rel\s*=\s*["']?stylesheet/i.test(tag)){var m=/href\s*=\s*["']([^"']+)["']/i.exec(tag);if(m)add(m[1])}return tag});
  html.replace(/<script\b[^>]*?\ssrc\s*=\s*["']([^"']+)["']/gi,function(t,u){add(u);return t});
  return out}
function inlineAssets(html,name,sibs){
  var map={};sibs.forEach(function(x){map[x.name.toLowerCase()]=x});
  function get(rel){return findAsset(map,name,rel)}
  html=html.replace(/<link\b[^>]*>/gi,function(tag){
    if(!/rel\s*=\s*["']?stylesheet/i.test(tag))return tag;
    var m=/href\s*=\s*["']([^"']+)["']/i.exec(tag);if(!m)return tag;
    var f=get(m[1]);return f?'<style>\n'+f.content.replace(/<\/style/gi,'<\\/style')+'</style>':tag});
  html=html.replace(/<script\b([^>]*?)\ssrc\s*=\s*["']([^"']+)["']([^>]*)>\s*<\/script>/gi,function(tag,a,src,b){
    var f=get(src);return f?'<script'+a+b+'>\n'+f.content.replace(/<\/script/gi,'<\\/script')+'<\/script>':tag});
  return html}
function csvHtml(t){
  var rows=[],r=[],c='',q=false,i,ch;
  for(i=0;i<t.length;i++){ch=t.charAt(i);
    if(q){if(ch==='"'){if(t.charAt(i+1)==='"'){c+='"';i++}else q=false}else c+=ch}
    else if(ch==='"')q=true;
    else if(ch===','){r.push(c);c=''}
    else if(ch==='\n'||ch==='\r'){if(ch==='\r'&&t.charAt(i+1)==='\n')i++;r.push(c);c='';rows.push(r);r=[]}
    else c+=ch}
  if(c||r.length){r.push(c);rows.push(r)}
  return docShell('<div class="tw"><table>'+rows.map(function(x,n){return'<tr>'+x.map(function(v){return(n?'<td>':'<th>')+esc(v)+(n?'</td>':'</th>')}).join('')+'</tr>'}).join('')+'</table></div>')}
var KX='https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/';
var MATH_HEAD='<link rel="stylesheet" href="'+KX+'katex.min.css">';
var MATH_TAIL='<script defer src="'+KX+'katex.min.js"><\/script><script defer src="'+KX+'contrib/auto-render.min.js"><\/script><script>window.addEventListener("load",function(){try{renderMathInElement(document.body,{delimiters:[{left:"$$",right:"$$",display:true},{left:"$",right:"$",display:false}],ignoredTags:["script","noscript","style","textarea"],throwOnError:false})}catch(e){}})<\/script>';
function needsMath(h){return!/katex|mathjax|mathml/i.test(h)&&/\$[^$\n]{0,300}?\\[a-zA-Z]{2,}[^$\n]{0,300}?\$/.test(h)}
function injectMath(h){
  h=/<\/head>/i.test(h)?h.replace(/<\/head>/i,function(){return MATH_HEAD+'</head>'}):MATH_HEAD+h;
  return/<\/body>/i.test(h)?h.replace(/<\/body>/i,function(){return MATH_TAIL+'</body>'}):h+MATH_TAIL}
function previewDoc(f){
  var e=ext(f.name);
  if(/^html?$/.test(e)){var hh=inlineAssets(f.content,f.name,fvSib);return needsMath(hh)?injectMath(hh):hh}
  if(e==='svg')return'<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><body style="margin:0;display:grid;place-items:center;min-height:100vh;background:#fff">'+f.content+'</body>';
  if(e==='csv')return csvHtml(f.content);
  return docHtml(f.content)}


/* ---------- theme, menus ---------- */
$('theme').onclick=function(){var d=root.getAttribute('data-theme')?root.getAttribute('data-theme')==='dark':matchMedia('(prefers-color-scheme:dark)').matches;var n=d?'light':'dark';root.setAttribute('data-theme',n);try{localStorage.setItem('nirnay-theme',n)}catch(e){}};
var side=$('side'),scrim=$('scrim'),sheet=$('sheet');
function closeAll(){side.classList.remove('open');sheet.classList.remove('on');scrim.classList.remove('on')}
$('menu').onclick=function(){sheet.classList.remove('on');side.classList.add('open');scrim.classList.add('on')};
$('modelBtn').onclick=function(){var on=!sheet.classList.contains('on');closeAll();if(on){sheet.classList.add('on');scrim.classList.add('on')}};
scrim.onclick=closeAll;
document.addEventListener('keydown',function(e){if(e.key==='Escape')closeAll()});
function show(v){$('vChat').classList.toggle('on',v==='chat');$('vAdmin').classList.toggle('on',v==='admin');$('tChat').classList.toggle('on',v==='chat');$('tAdmin').classList.toggle('on',v==='admin');closeAll();if(v==='admin')loadAdmin()}
$('tChat').onclick=function(){show('chat')};$('tAdmin').onclick=function(){show('admin')};

/* ---------- credit + models ---------- */
function credit(){return me.daily+me.paid}
function bars(l){return'<i class="bars">'+[1,2,3].map(function(n){return'<u'+(n<=l?' class="on"':'')+'></u>'}).join('')+'</i>'}
function curModel(){
  var m=me.models.filter(function(x){return x.id===model&&!x.locked})[0];
  if(!m)m=me.models.filter(function(x){return!x.locked})[0]||me.models[0];
  if(m)model=m.id;return m}
function renderSheet(){
  var m=curModel();$('modelName').textContent=m?m.label:'No model';$('mbars').innerHTML=m?bars(m.level):'';
  var lastG='';$('opts').innerHTML=me.models.map(function(x){var gh=x.group&&x.group!==lastG?(lastG=x.group,'<div class="og">'+esc(x.group)+'</div>'):'';return gh+'<button class="opt'+(x.id===model?' on':'')+(x.locked?' lk':'')+'" data-m="'+esc(x.id)+'"><span class="ic2">'+bars(x.level)+'</span><div><b>'+esc(x.label)+'</b><small>'+esc(x.desc)+'</small></div>'+(x.locked?'<span class="tag">Pro</span>':'<span class="lv">'+['','Low','Medium','High'][x.level]+' use</span>')+'</button>'}).join('');
}
$('opts').addEventListener('click',function(e){
  var b=e.target.closest('.opt');if(!b)return;
  var x=me.models.filter(function(y){return y.id===b.dataset.m})[0];
  if(x.locked){toast('This model is for Pro plans. Contact the admin to upgrade.');return}
  model=x.id;try{localStorage.setItem('nirnay-model',model)}catch(er){}
  renderSheet();setTimeout(closeAll,180)});
function pct(){var t=Math.max(me.daily_total,0.0001);return Math.max(0,Math.min(100,Math.ceil(Math.max(0,me.daily)/t*100-1e-9)))}
function renderMe(){
  var pro=me.paid>0.00001,p=pro?100:pct(),out=credit()<=0.00001;
  $('left').textContent=pro?'Pro':p+'%';$('ring').style.setProperty('--p',p);
  var b=$('banner');b.classList.toggle('on',out);
  b.textContent='You’ve used all of today’s free usage. It resets in '+fmtT(me.resets_in)+', or contact '+me.contact+' to upgrade.';
  var r=$('rst');if(r)r.textContent='Your free usage resets in '+fmtT(me.resets_in)+'.';
  $('tAdmin').hidden=!me.is_admin;$('who').textContent=me.email;renderSheet();
}

/* ---------- chats ---------- */
var thread=$('thread'),scroll=$('scroll'),inp=$('inp'),cache={},fvCur=null,coarse=!!(window.matchMedia&&matchMedia('(pointer:coarse)').matches);
inp.setAttribute('enterkeyhint',coarse?'enter':'send');
var IC={
 copy:'<svg viewBox="0 0 24 24"><rect x="9" y="9" width="11" height="11" rx="3"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/></svg>',
 check:'<svg viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
 regen:'<svg viewBox="0 0 24 24"><path d="M20 12a8 8 0 1 1-2.6-5.9"/><path d="M20 4v5h-5"/></svg>',
 up:'<svg viewBox="0 0 24 24"><path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3zM7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3"/></svg>',
 down:'<svg viewBox="0 0 24 24"><path d="M10 15v4a3 3 0 0 0 3 3l4-9V2H5.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3zm7-13h2.67A2.31 2.31 0 0 1 22 4v7a2.31 2.31 0 0 1-2.33 2H17"/></svg>',
 zip:IC_DL};
var lastUser=0,tY=null;
function userIn(){lastUser=Date.now()}
scroll.addEventListener('wheel',function(e){userIn();if(e.deltaY<0)stick=false},{passive:true});
scroll.addEventListener('touchstart',function(e){userIn();tY=e.touches[0].clientY},{passive:true});
scroll.addEventListener('touchmove',function(e){userIn();var y=e.touches[0].clientY;if(tY!==null&&y-tY>4)stick=false;tY=y},{passive:true});
scroll.addEventListener('touchend',userIn,{passive:true});
scroll.addEventListener('scroll',function(){
  var near=scroll.scrollHeight-scroll.scrollTop-scroll.clientHeight<80;
  if(near)stick=true;else if(Date.now()-lastUser<700)stick=false;
  $('tobot').classList.toggle('on',!stick&&scroll.scrollHeight>scroll.clientHeight+300)},{passive:true});
$('tobot').onclick=function(){stick=true;scroll.scrollTo({top:scroll.scrollHeight,behavior:'smooth'})};
function bottom(){if(stick)scroll.scrollTop=scroll.scrollHeight}
function emptyHtml(){return'<div class="empty" id="empty"><h1>What can I help with?</h1><p id="rst"></p><div class="chips"><button class="chip">Make an HTML page</button><button class="chip">Explain something simply</button><button class="chip">Write a README file</button></div></div>'}
function renderChats(){
  $('list').innerHTML=chats.length?'<div class="grp">Chats</div>'+chats.map(function(c){return'<div class="item'+(c.id===cid?' on':'')+'" data-id="'+c.id+'"><button class="tt">'+esc(c.title)+'</button><button class="del" aria-label="Delete chat">×</button></div>'}).join(''):'<div class="grp">No chats yet</div>';
}
function markActive(){var its=$('list').querySelectorAll('.item');for(var i=0;i<its.length;i++)its[i].classList.toggle('on',+its[i].dataset.id===cid)}
function newChat(){cid=null;resetVer();thread.innerHTML=emptyHtml();if(me)renderMe();renderChats();closeAll();show('chat')}
function setFb(a){var u=a.querySelector('[data-a="up"]'),d=a.querySelector('[data-a="down"]');if(u)u.classList.toggle('on',a._fb===1);if(d)d.classList.toggle('on',a._fb===-1)}
function addTools(a){
  if(a.querySelector('.tools'))return;
  var n=extractFiles(a._t||'',true).length,pv=a.previousElementSibling,wz=pv&&pv.classList.contains('me')&&/\bzip\b/i.test(pv._raw||'');
  var zb=(n>3||(wz&&n>0))?'<div class="zipr"><button class="btn o" data-a="zip">Download all '+n+' file'+(n>1?'s':'')+' (ZIP)</button></div>':'';
  a.insertAdjacentHTML('beforeend',zb+'<div class="tools"><button class="ab" data-a="copy" aria-label="Copy">'+IC.copy+'</button><button class="ab" data-a="up" aria-label="Helpful">'+IC.up+'</button><button class="ab" data-a="down" aria-label="Not helpful">'+IC.down+'</button><button class="ab rg" data-a="regen" aria-label="Try again">'+IC.regen+'</button>'+(n>1?'<button class="ab" data-a="zip" aria-label="Download all files">'+IC.zip+'</button>':'')+'</div>');
  setFb(a)}
function mkMsg(role,text,id,fb,atts){
  var d=document.createElement('div');d.className='msg '+(role==='user'?'me':'ai');
  if(role==='user'){d._raw=text;if(atts&&atts.length){var ch=document.createElement('div');ch.className='achips';ch.innerHTML=atts.map(function(x){return'<span>'+esc(x.name)+'</span>'}).join('');d.appendChild(ch)}if(text)d.appendChild(document.createTextNode(text))}
  else{d.innerHTML='<div class="tl"></div><div class="bd"></div>';d.querySelector('.bd').innerHTML=md(text);d._t=text;d._id=id||null;d._fb=fb||0;if(text)addTools(d)}
  return d}
function addMsg(role,text,id,fb,live,atts){var d=mkMsg(role,text,id,fb,atts);if(live)d.classList.add('fresh');thread.appendChild(d);return d}
async function openChat(id){
  if(id===cid&&thread.children.length&&!$('empty')){show('chat');return}
  cid=id;markActive();show('chat');
  thread.classList.add('out');var wait=sleep(130),ms=cache[id];
  if(!ms){try{ms=await api('/api/chats/'+id);cache[id]=ms}catch(e){toast(e.msg||'Couldn’t open that chat');thread.classList.remove('out');return}}
  await wait;if(cid!==id)return;
  var frag=document.createDocumentFragment();resetVer();
  ms.forEach(function(m){frag.appendChild(mkMsg(m.role,m.content,m.id,m.feedback,m.atts))});
  thread.innerHTML='';thread.appendChild(frag);markCont();lockOldAsks();stick=true;scroll.scrollTop=scroll.scrollHeight;
  requestAnimationFrame(function(){thread.classList.remove('out')});
}
async function reloadChat(id){delete cache[id];if(cid===id){try{var ms=await api('/api/chats/'+id);cache[id]=ms;thread.innerHTML='';resetVer();ms.forEach(function(m){addMsg(m.role,m.content,m.id,m.feedback,false,m.atts)});markCont();lockOldAsks();stick=true;bottom()}catch(e){}}}
$('list').addEventListener('click',async function(e){
  var it=e.target.closest('.item');if(!it)return;var id=+it.dataset.id;
  if(e.target.closest('.del')){try{await api('/api/chats/'+id,{method:'DELETE'});delete cache[id];chats=chats.filter(function(c){return c.id!==id});if(cid===id)newChat();else renderChats()}catch(er){toast(er.msg)}}
  else openChat(id)});

/* copy / feedback / regenerate */
function copyText(txt,btn){
  function ok(){toast('Copied');if(btn){var o=btn.innerHTML;btn.innerHTML=IC.check;setTimeout(function(){btn.innerHTML=o},1400)}}
  try{navigator.clipboard.writeText(txt).then(ok,function(){toast('Couldn’t copy')})}catch(er){toast('Couldn’t copy')}}
async function feedback(m,v){
  var nv=m._fb===v?0:v;
  if(!m._id&&!demo){toast('Reopen this chat to rate this answer');return}
  var old=m._fb;m._fb=nv;setFb(m);
  if(demo){toast(nv?'Thanks for the feedback':'Feedback removed');return}
  try{await api('/api/messages/'+m._id+'/feedback',{method:'POST',body:{value:nv}});delete cache[cid];toast(nv===1?'Thanks! Marked helpful':nv===-1?'Thanks, we’ll do better':'Feedback removed')}
  catch(e){m._fb=old;setFb(m);toast(e.msg||'Couldn’t save feedback')}}
function regen(m){
  if(busy)return;var prev=m.previousElementSibling;
  if(!prev||!prev.classList.contains('me')){toast('Nothing to retry here');return}
  var text=prev._raw||prev.textContent;m.remove();run(text,true)}
thread.addEventListener('click',function(e){
  var t=e.target;
  if(t.classList.contains('chip')){inp.value=t.textContent;send();return}
  var fd=t.closest('.fdl');if(fd){e.stopPropagation();var f1=FREG[fd.dataset.fd];if(f1)downloadFile(f1);return}
  var fp=t.closest('.fpv');if(fp){e.stopPropagation();openFile(fp.dataset.fp,'prev',msgTxt(fp));return}
  var fc=t.closest('.fcard[data-f]');if(fc){openFile(fc.dataset.f,fc.classList.contains('art')?'prev':'code',msgTxt(fc));return}
  var ao=t.closest('[data-ao]');if(ao){askPick(ao);return}
  var pf=t.closest('[data-pfix]');if(pf){submit('That edit could not be applied. Please send the complete updated '+pf.dataset.pfix+' once.');return}
  var ag=t.closest('[data-ago]');if(ag){askText(ag.closest('.aq'));return}
  var gg=t.closest('[data-askgo]');if(gg){askSend(gg.closest('.askc'));return}
  var b=t.closest('button');if(!b)return;
  if(b.classList.contains('cp')){copyText(b.closest('pre').querySelector('code').textContent,null);return}
  if(b.classList.contains('cs')){var l=b.dataset.l.split(' ')[0];dl(new Blob([b.closest('pre').querySelector('code').textContent+'\n'],{type:'text/plain'}),'code.'+(LEXT[l]||'txt'));return}
  var d=b.dataset;if(!d.a)return;
  var m=b.closest('.ai');if(!m)return;
  if(d.a==='copy')copyText(plain(m._t||''),b);else if(d.a==='regen')regen(m);else if(d.a==='cont')contMsg(m);else if(d.a==='up')feedback(m,1);else if(d.a==='down')feedback(m,-1);else if(d.a==='zip')downloadZip(extractFiles(m._t||'',true))});
thread.addEventListener('keydown',function(e){if(e.key==='Enter'&&e.target.closest&&e.target.closest('.at')){e.preventDefault();askText(e.target.closest('.aq'));return}if((e.key==='Enter'||e.key===' ')&&e.target.classList&&e.target.classList.contains('fcard')&&e.target.dataset.f){e.preventDefault();openFile(e.target.dataset.f)}});
$('newchat').onclick=newChat;

/* streaming a chat reply */
function splitIdx(t){
  var rg=scan(t).filter(function(g){return g.t==='code'}),i=t.lastIndexOf('\n\n');
  while(i>0){var k=i+2,bad=false;for(var j=0;j<rg.length;j++){if(rg[j].off<k&&k<rg[j].end){bad=true;break}}
    if(!bad)return k;i=t.lastIndexOf('\n\n',i-1)}
  return 0}
async function readNd(r,onT){
  var rd=r.body.getReader(),dc=new TextDecoder(),buf='',out={err:'',mid:null};
  for(;;){var x=await rd.read();if(x.done)break;buf+=dc.decode(x.value,{stream:true});var k;
    while((k=buf.indexOf('\n'))>=0){var ln=buf.slice(0,k).trim();buf=buf.slice(k+1);if(!ln)continue;var o;try{o=JSON.parse(ln)}catch(z){continue}
      if(o.t)onT(o.t);else if(o.error)out.err=o.error;else if(o.done){out.mid=o.mid;out.trunc=!!o.trunc}}}
  return out}
function addCont(a){if(a.querySelector('.cont'))return;a.querySelector('.bd').insertAdjacentHTML('afterend','<div class="cont"><button class="contbtn" data-a="cont">Continue ↓</button></div>')}
function markCont(){var l=thread.lastElementChild;if(l&&l.classList.contains('ai')&&fenceOpen(l._t))addCont(l)}
function contMsg(m){if(busy||m!==thread.lastElementChild)return;if(credit()<=0.00001){toast('You’ve used all of today’s free usage');return}run('continue',false,true)}
async function run(text,isRegen,isCont){
  var sendAtts=(isRegen||isCont)?[]:(curAtts||[]);curAtts=null;
  busy=true;stick=true;ctl=new AbortController();$('send').textContent='■';
  var myCid=cid;if(!isCont)contChain=0;
  var a=isCont?thread.lastElementChild:document.createElement('div');
  if(isCont){var o1=a.querySelector('.tools'),o2=a.querySelector('.cont'),o3=a.querySelector('.zipr');if(o1)o1.remove();if(o2)o2.remove();if(o3)o3.remove();a.querySelector('.bd').innerHTML='<div class="st"></div><div class="tail"></div>'}
  else{a.className='msg ai fresh';
  a.innerHTML='<div class="tl"><span class="think">'+SPARK+'<span class="shim">Thinking…</span></span></div><div class="bd"><div class="st"></div><div class="tail"></div></div>';
  thread.appendChild(a)}
  bottom();
  var tl=a.querySelector('.tl'),bd=a.querySelector('.bd'),stEl=bd.firstChild,tailEl=bd.lastChild;
  var pre=isCont?(a._t||''):'',acc=pre,shown=pre.length,stLen=0,err='',mid=null,t0=Date.now(),first=!isCont,fin=false,pumping=false,trunc=false;
  function paint(live){
    var txt=acc.slice(0,shown);
    if(!live){bd.innerHTML=md(txt);bd.classList.remove('live');return}
    var si=splitIdx(txt);
    if(si>stLen){stEl.insertAdjacentHTML('beforeend',md(txt.slice(stLen,si),txt));stLen=si}
    tailEl.innerHTML=md(txt.slice(stLen),txt);bd.classList.add('live')}
  function startPump(){
    if(pumping)return;pumping=true;
    (function step(){
      if(shown<acc.length){shown=Math.min(acc.length,shown+Math.max(2,Math.ceil((acc.length-shown)/10)));paint(true);bottom()}
      if(!fin||shown<acc.length)requestAnimationFrame(step);else pumping=false})()}
  function tok(t){
    if(first){first=false;tl.innerHTML='<span class="think done">'+SPARK+'Thought for '+Math.max(1,Math.round((Date.now()-t0)/1000))+'s</span>'}
    acc+=t;startPump()}
  if(isCont)paint(true);
  try{
    if(!cid){var c=await api('/api/chats',{method:'POST'});cid=c.id;myCid=cid;chats.unshift({id:c.id,title:text.slice(0,40)});renderChats()}
    if(demo){
      await sleep(1100);
      var ws=(/^\s*(yes|yeah|yep)\b|\bfiles?\b|\bzip\b/i.test(text)?DEMO_FILES:DEMO_TXT).split(' ');
      for(var i=0;i<ws.length;i++){if(ctl.signal.aborted)break;tok(ws[i]+' ');await sleep(30)}
      me.daily=Math.max(0,me.daily-0.012);mid=Date.now();
    }else{
      var r=await fetch('/api/chats/'+myCid+'/send',{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json'},body:JSON.stringify({content:text,model:model,regen:!!isRegen,cont:!!isCont,atts:sendAtts}),signal:ctl.signal});
      if(!r.ok){var j=null;try{j=await r.json()}catch(x){}if(r.status===401){showAuth('Your session ended. Please log in again.')}throw{msg:(j&&typeof j.detail==='string')?j.detail:'Something went wrong. Please try again.'}}
      var res=await readNd(r,tok);err=res.err;mid=res.mid;trunc=res.trunc;
    }
  }catch(e){if(!(e&&e.name==='AbortError'))err=(e&&e.msg)||'Connection lost. Please try again.'}
  fin=true;var userStop=!!(ctl&&ctl.signal.aborted);if(userStop)shown=acc.length;
  while(pumping)await sleep(16);
  shown=acc.length;paint(false);a._t=acc;a._id=mid;a._fb=0;
  if(!acc)tl.innerHTML='';
  if(err)bd.insertAdjacentHTML('beforeend','<p class="errnote">'+esc(err)+'</p>');
  var srchStop=/not executed:[^)]*server-side tool calls[^)]*\)\s*$/i.test(acc),cutOff=!!(acc&&(trunc||srchStop||fenceOpen(acc))),autoCont=cutOff&&!err&&!userStop&&!demo&&contChain<(srchStop?3:8)&&acc.length>pre.length&&credit()>0.00001;
  if(acc&&!autoCont)addTools(a);else if(!acc&&!err)a.remove();
  if(cutOff&&!autoCont)addCont(a);
  bottom();requestAnimationFrame(bottom);
  busy=false;ctl=null;$('send').textContent='↑';
  if(myCid)delete cache[myCid];
  if(isRegen&&!acc&&myCid)reloadChat(myCid);
  if(!demo){try{me=await api('/api/me');chats=await api('/api/chats')}catch(e){}}
  renderMe();renderChats();bottom();
  if(autoCont){contChain++;run('continue',false,true)}
}
var contChain=0,pend=[],curAtts=null;
var TXT_RX=/\.(txt|md|markdown|csv|tsv|json|jsonl|xml|html?|css|scss|js|jsx|mjs|ts|tsx|py|java|kt|c|h|cpp|hpp|cs|go|rs|php|rb|swift|sql|sh|bat|ps1|ya?ml|toml|ini|env|log|vue|svelte|r|lua|dart)$/i;
function readB64(f){return new Promise(function(ok,no){var r=new FileReader();r.onload=function(){ok(String(r.result).split(',')[1]||'')};r.onerror=no;r.readAsDataURL(f)})}
function readTxt(f){return new Promise(function(ok,no){var r=new FileReader();r.onload=function(){ok(String(r.result))};r.onerror=no;r.readAsText(f)})}
function shrink(f){return new Promise(function(ok,no){var u=URL.createObjectURL(f),im=new Image();
  im.onload=function(){var k=Math.min(1,1280/Math.max(im.width,im.height)),w=Math.max(1,Math.round(im.width*k)),h=Math.max(1,Math.round(im.height*k)),c=document.createElement('canvas');c.width=w;c.height=h;var g=c.getContext('2d');g.fillStyle='#fff';g.fillRect(0,0,w,h);g.drawImage(im,0,0,w,h);URL.revokeObjectURL(u);ok(c.toDataURL('image/jpeg',.82).split(',')[1])};
  im.onerror=function(){URL.revokeObjectURL(u);no()};im.src=u})}
var attId=0;
function renderAtts(){
  var el=$('atts'),box=$('attsIn'),have={},keep={};
  [].forEach.call(box.children,function(c){have[c.dataset.id]=c});
  pend.forEach(function(a){
    keep[a.id]=1;var c=have[a.id];
    if(!c){c=document.createElement('span');c.className='att';c.dataset.id=a.id;c.innerHTML='<i></i><b></b><button data-rm="'+a.id+'" aria-label="Remove">×</button>';box.appendChild(c)}
    c.querySelector('i').textContent=a.kind==='load'?'…':a.kind==='image'?'IMG':a.kind==='pdf'?'PDF':'TXT';
    c.querySelector('b').textContent=a.name;c.classList.toggle('ld',a.kind==='load');c.classList.remove('out')});
  Object.keys(have).forEach(function(k){if(!keep[k]){var c=have[k];c.classList.add('out');setTimeout(function(){c.remove()},220)}});
  if(pend.length)el.classList.add('on');
  else{el.classList.remove('on');setTimeout(function(){if(!pend.length)box.innerHTML=''},340)}}
async function addFile(f){
  if(pend.length>=4){toast('You can attach up to 4 files');return}
  var n=f.name||'file',e=ext(n),it={id:++attId,name:n,kind:'load'};
  pend.push(it);renderAtts();
  function fail(m){pend=pend.filter(function(x){return x!==it});renderAtts();toast(m)}
  try{
    if(f.type.indexOf('image/')===0){var d=await shrink(f);if(d.length>2400000)return fail(n+' is too large');Object.assign(it,{name:n.replace(/\.\w+$/,'')+'.jpg',kind:'image',mime:'image/jpeg',data:d})}
    else if(f.type==='application/pdf'||e==='pdf'){if(f.size>5000000)return fail('A PDF must be under 5 MB');Object.assign(it,{kind:'pdf',mime:'application/pdf',data:await readB64(f)})}
    else if(f.type.indexOf('text/')===0||TXT_RX.test(n)){var t=await readTxt(f);if(t.length>150000){t=t.slice(0,150000);toast(n+' was cut to 150,000 characters')}Object.assign(it,{kind:'text',mime:'text/plain',data:t})}
    else return fail('Attach images, PDFs, or text and code files')
  }catch(er){return fail('Couldn’t read '+n)}
  renderAtts()}
$('attach').onclick=function(){$('fileIn').click()};
$('fileIn').onchange=async function(){var fs=[].slice.call(this.files);this.value='';for(var i=0;i<fs.length;i++)await addFile(fs[i])};
$('atts').addEventListener('click',function(e){var b=e.target.closest('[data-rm]');if(!b)return;var id=+b.dataset.rm;pend=pend.filter(function(x){return x.id!==id});renderAtts()});
function send(){
  if(busy){if(ctl)ctl.abort();return}
  var text=inp.value.trim();if(!text&&!pend.length)return;
  submit(text)}
function submit(text){
  if(busy)return false;
  if(pend.some(function(x){return x.kind==='load'})){toast('Still reading your file…');return false}
  if(credit()<=0.00001){toast('You’ve used all of today’s free usage');return false}
  lockAsks();
  var em=$('empty');if(em)em.remove();
  var as=pend.map(function(x){return{name:x.name,kind:x.kind,mime:x.mime,data:x.data}});pend=[];renderAtts();
  inp.value='';inp.style.height='auto';
  addMsg('user',text,null,0,true,as.map(function(x){return{name:x.name,kind:x.kind}}));
  curAtts=as;run(text,false);return true}
$('send').onclick=send;
inp.addEventListener('keydown',function(e){if(e.key==='Enter'&&!e.shiftKey&&!coarse){e.preventDefault();send()}});
inp.addEventListener('input',function(){inp.style.height='auto';inp.style.height=Math.min(inp.scrollHeight,150)+'px'});

/* ---------- files: viewer, download, ZIP ---------- */
var CRCT=(function(){var t=[],c,n,k;for(n=0;n<256;n++){c=n;for(k=0;k<8;k++)c=c&1?0xEDB88320^(c>>>1):c>>>1;t[n]=c>>>0}return t})();
function crc32(b){var c=0xFFFFFFFF;for(var i=0;i<b.length;i++)c=CRCT[(c^b[i])&255]^(c>>>8);return(c^0xFFFFFFFF)>>>0}
function zipFiles(files){
  var enc=new TextEncoder(),parts=[],cd=[],off=0,now=new Date();
  var dt=((now.getFullYear()-1980)<<9)|((now.getMonth()+1)<<5)|now.getDate(),tm=(now.getHours()<<11)|(now.getMinutes()<<5)|(now.getSeconds()>>1);
  files.forEach(function(f){
    var name=enc.encode(f.path),data=f.bytes||enc.encode(f.content),crc=crc32(data);
    var h=new DataView(new ArrayBuffer(30));
    h.setUint32(0,0x04034b50,true);h.setUint16(4,20,true);h.setUint16(6,0x0800,true);h.setUint16(8,0,true);h.setUint16(10,tm,true);h.setUint16(12,dt,true);h.setUint32(14,crc,true);h.setUint32(18,data.length,true);h.setUint32(22,data.length,true);h.setUint16(26,name.length,true);h.setUint16(28,0,true);
    parts.push(new Uint8Array(h.buffer),name,data);
    var c=new DataView(new ArrayBuffer(46));
    c.setUint32(0,0x02014b50,true);c.setUint16(4,20,true);c.setUint16(6,20,true);c.setUint16(8,0x0800,true);c.setUint16(10,0,true);c.setUint16(12,tm,true);c.setUint16(14,dt,true);c.setUint32(16,crc,true);c.setUint32(20,data.length,true);c.setUint32(24,data.length,true);c.setUint16(28,name.length,true);c.setUint16(30,0,true);c.setUint16(32,0,true);c.setUint16(34,0,true);c.setUint16(36,0,true);c.setUint32(38,0,true);c.setUint32(42,off,true);
    cd.push(new Uint8Array(c.buffer),name);off+=30+name.length+data.length});
  var cdSize=0;cd.forEach(function(x){cdSize+=x.length});
  var e=new DataView(new ArrayBuffer(22));
  e.setUint32(0,0x06054b50,true);e.setUint16(4,0,true);e.setUint16(6,0,true);e.setUint16(8,files.length,true);e.setUint16(10,files.length,true);e.setUint32(12,cdSize,true);e.setUint32(16,off,true);e.setUint16(20,0,true);
  return new Blob(parts.concat(cd,[new Uint8Array(e.buffer)]),{type:'application/zip'})}
window.__zipFiles=zipFiles;
function dl(blob,name){var u=URL.createObjectURL(blob),a=document.createElement('a');a.href=u;a.download=name;document.body.appendChild(a);a.click();setTimeout(function(){a.remove();URL.revokeObjectURL(u)},4000)}
async function downloadZip(files,zipName){
  if(!files.length){toast('No files to download');return}
  var fl=[],pdf=false;
  for(var i=0;i<files.length;i++){var f=files[i],e=ext(f.name);
    if(e==='docx')fl.push({path:f.name,bytes:new Uint8Array(await buildDocx(f.content).arrayBuffer())});
    else if(e==='pdf'){pdf=true;fl.push({path:f.name.replace(/\.pdf$/i,'')+'.md',content:f.content})}
    else fl.push({path:f.name,content:f.content})}
  dl(zipFiles(fl),zipName||'lumen-files.zip');
  toast(pdf?'ZIP ready. PDFs are inside as Markdown, open them in the chat to save as PDF':'Downloading '+files.length+' files as a ZIP')}
function fvTab(t){
  $('fvs1').classList.toggle('on',t==='code');$('fvs2').classList.toggle('on',t==='prev');
  $('fvp').hidden=t==='prev';$('fvf').hidden=t==='prev'||!(fvCur&&fvCur.files&&fvCur.files.length>1);$('fvw').hidden=t!=='prev';$('fvdev').hidden=t!=='prev';
  $('fvi').srcdoc=(t==='prev'&&fvCur)?previewDoc(fvCur):'';fvApply()}
var fvSib=[],fvDev='full';
function fvApply(){
  var w=$('fvw'),i=$('fvi'),W={phone:390,tablet:820,desktop:1280}[fvDev];
  [].forEach.call($('fvdev').querySelectorAll('[data-dev]'),function(b){b.classList.toggle('on',b.dataset.dev===fvDev)});
  if(!W||w.hidden){i.style.cssText='';return}
  var cw=w.clientWidth,ch=w.clientHeight,k=Math.min(1,cw/W);
  i.style.width=W+'px';i.style.height=Math.round(ch/k)+'px';i.style.transform='scale('+k+')';i.style.left=Math.max(0,Math.round((cw-W*k)/2))+'px'}
$('fvdev').onclick=function(e){var b=e.target.closest('[data-dev]');if(b){fvDev=b.dataset.dev;fvApply();return}if(e.target.closest('#fvrl')&&fvCur)$('fvi').srcdoc=previewDoc(fvCur)};
window.addEventListener('resize',function(){if(!$('fv').hidden)fvApply()});
var fvIdx=0;
function fileLabel(x,fs){var e=ext(x.name),dup=fs.filter(function(y){return ext(y.name)===e}).length>1;return dup?x.name.split('/').pop().replace(/\.[^.]+$/,''):(TYPES[e]||e.toUpperCase()||'File')}
function fvFile(i){
  var fs=(fvCur&&fvCur.files)||[fvCur];fvIdx=i;
  $('fvcode').textContent=(fs[i]||fvCur).content;
  [].forEach.call($('fvf').children,function(b,j){b.classList.toggle('on',j===i)})}
function openFile(id,tab,txt){
  var f=FREG[id];if(!f)return;fvCur=f;fvSib=f.files||(txt?extractFiles(txt):[]);fvDev='full';
  var e=ext(f.name),can=!!f.art||PREV_RX.test(e),fs=f.files||[],ff=$('fvf');
  tab=tab||(f.art?'prev':'code');
  $('fvn').textContent=f.art?f.title:f.name.split('/').pop();
  $('fvk').textContent=f.art?'Artifact · '+cap(ART_KIND[e]||'document'):(TYPES[e]||'File')+' · '+fmtSize(f.content.length);
  if(fs.length>1)ff.innerHTML=fs.map(function(x,i){return'<button data-i="'+i+'">'+esc(fileLabel(x,fs))+'</button>'}).join('');else ff.innerHTML='';
  fvFile(0);
  $('fvs').hidden=!can;$('fvd').hidden=!!f.art;$('fvd').textContent=e==='pdf'?'Save as PDF':'Download';
  document.body.classList.add('fvopen');$('fv').hidden=false;
  fvTab(tab==='prev'&&can?'prev':'code');$('fvp').scrollTop=0}
$('fvf').onclick=function(ev){var b=ev.target.closest('[data-i]');if(b)fvFile(+b.dataset.i)};
$('fvs1').onclick=function(){fvTab('code')};$('fvs2').onclick=function(){fvTab('prev')};
$('fvx').onclick=function(){$('fv').hidden=true;$('fvi').srcdoc='';document.body.classList.remove('fvopen')};
$('fvc').onclick=function(){if(fvCur){var fs=fvCur.files||[fvCur];copyText((fs[fvIdx]||fvCur).content,null)}};
$('fvd').onclick=function(){if(fvCur)downloadFile(fvCur)};
document.addEventListener('keydown',function(e){if(e.key==='Escape'&&!$('fv').hidden)$('fvx').onclick()});

/* ---------- admin ---------- */
async function loadAdmin(){
  try{
    var d=await Promise.all([api('/api/admin/overview'),api('/api/admin/users')]),o=d[0],us=d[1],s=o.settings;
    $('adminBody').innerHTML='<h2>Admin</h2>'
    +'<div class="grpbox glass stats"><div class="row"><small>Users</small><b>'+o.users+'</b></div><div class="row"><small>Active today</small><b>'+o.active+'</b></div><div class="row"><small>Spent today</small><b>$'+o.spent+'</b></div><div class="row"><small>Daily spend cap</small><b>'+(+s.daily_cap>0?'$'+s.daily_cap:'None')+'</b></div></div>'
    +'<div class="note">Answers rated so far: '+o.likes+' helpful, '+o.dislikes+' not helpful.</div><div class="sh">AI provider</div><div class="seg" style="margin:0">'+['mock','live'].map(function(p){return'<button data-prov="'+p+'" class="'+((s.provider==='mock'?'mock':'live')===p?'on':'')+'">'+(p==='mock'?'Mock (testing)':'Live')+'</button>'}).join('')+'</div>'
    +'<div class="note">Live: Lumen 1.1 models use the Gemini key and the Claude models use the Claude key. Mock needs no key and gives fake replies for testing.</div>'
    +'<div class="sh">API keys</div><div class="grpbox glass">'+['gemini','claude'].map(function(p){return'<div class="row"><div><b>'+cap(p)+'</b><small>'+(o.keys[p]?'Key saved':'Not set')+'</small></div><input class="w" type="password" id="key_'+p+'" placeholder="Paste key" autocomplete="off"><button class="btn" data-key="'+p+'">Save</button></div>'}).join('')+'</div>'
    +'<div class="note">Keys are stored encrypted on the server and never sent to a browser. Save an empty box to remove a key.</div>'
    +'<div class="sh">Models</div><div class="grpbox glass">'+o.models.map(function(m){return'<div class="row"><div><b>'+esc(m.label)+'</b><small>Price per 1M tokens, in / out ($)</small><span class="pr" style="display:flex;gap:6px;margin-top:6px"><input type="number" step="0.01" min="0" data-mid="'+m.id+'" data-price="in_price" value="'+m.in_price+'" aria-label="Input price"><input type="number" step="0.01" min="0" data-mid="'+m.id+'" data-price="out_price" value="'+m.out_price+'" aria-label="Output price"></span></div><div class="tg"><small>On</small><button class="sw" role="switch" aria-label="'+esc(m.label)+' on" aria-checked="'+(m.enabled?'true':'false')+'" data-sw="enabled" data-mid="'+m.id+'"></button></div><div class="tg"><small>Pro only</small><button class="sw" role="switch" aria-label="'+esc(m.label)+' Pro only" aria-checked="'+(m.paid_only?'true':'false')+'" data-sw="paid_only" data-mid="'+m.id+'"></button></div></div>'}).join('')+'</div>'
    +'<div class="sh">Credit and limits</div><div class="grpbox glass">'
    +'<div class="row"><div><b>Free daily credit</b><small>Per user, in $</small></div><input id="s_dc" type="number" step="0.01" min="0" value="'+esc(s.daily_credit)+'"></div>'
    +'<div class="row"><div><b>Daily spend cap</b><small>All users together, $ (0 = no cap)</small></div><input id="s_cap" type="number" step="0.5" min="0" value="'+esc(s.daily_cap)+'"></div>'
    +'<div class="row"><div><b>Price multiplier</b><small>1.0 = your cost. 2.0 = users pay double.</small></div><input id="s_mk" type="number" step="0.1" min="0.1" value="'+esc(s.markup)+'"></div>'
    +'<div class="row"><div><b>Contact for plans</b><small>Shown when credit runs out</small></div><input class="w" id="s_ct" value="'+esc(s.contact)+'"></div>'
    +'<div class="row"><div></div><button class="btn" data-act="saveSettings">Save settings</button></div></div>'
    +'<div class="sh">Users</div><div class="grpbox glass">'+us.map(function(u){return'<div class="row"><div><b>'+esc(u.email)+'</b><small>'+money(u.daily_balance)+' daily · '+money(u.paid_balance)+' paid'+(u.suspended?' · suspended':'')+'</small></div><span class="tag'+(u.plan==='pro'?' p':'')+'">'+(u.is_admin?'Admin':cap(u.plan))+'</span><div class="uact"><input type="number" step="0.5" placeholder="$ amount" id="amt_'+u.id+'" aria-label="Credit amount"><button class="btn o" data-u="credit" data-id="'+u.id+'">Add credit</button><button class="btn o" data-u="plan" data-id="'+u.id+'" data-to="'+(u.plan==='pro'?'free':'pro')+'">Make '+(u.plan==='pro'?'Free':'Pro')+'</button><button class="btn o" data-u="susp" data-id="'+u.id+'" data-to="'+(u.suspended?'0':'1')+'">'+(u.suspended?'Restore':'Suspend')+'</button></div></div>'}).join('')+'</div><div class="note">Purchased credit is added here by hand after a customer pays you.</div>';
  }catch(e){$('adminBody').innerHTML='<h2>Admin</h2><p class="note">'+esc(e.msg||'Couldn’t load the admin panel')+'</p>'}
}
$('adminBody').addEventListener('click',async function(e){
  var t=e.target.closest('button');if(!t)return;var d=t.dataset;
  try{
    if(d.prov){await api('/api/admin/settings',{method:'POST',body:{provider:d.prov}});toast('Mode: '+cap(d.prov))}
    else if(d.key){var v=$('key_'+d.key).value.trim();await api('/api/admin/key',{method:'POST',body:{provider:d.key,key:v}});toast(v?'Key saved':'Key removed')}
    else if(d.act==='saveSettings'){await api('/api/admin/settings',{method:'POST',body:{daily_credit:+$('s_dc').value,daily_cap:+$('s_cap').value,markup:+$('s_mk').value,contact:$('s_ct').value}});toast('Settings saved')}
    else if(d.sw){var on=t.getAttribute('aria-checked')!=='true';var b={};b[d.sw]=on;await api('/api/admin/models/'+d.mid,{method:'POST',body:b})}
    else if(d.u==='credit'){var a=parseFloat($('amt_'+d.id).value);if(!a){toast('Enter an amount first');return}await api('/api/admin/users/'+d.id,{method:'POST',body:{amount:a}});toast('Credit updated')}
    else if(d.u==='plan'){await api('/api/admin/users/'+d.id,{method:'POST',body:{plan:d.to}});toast('Plan updated')}
    else if(d.u==='susp'){await api('/api/admin/users/'+d.id,{method:'POST',body:{suspended:d.to==='1'}});toast(d.to==='1'?'User suspended':'User restored')}
    else return;
    await loadAdmin();if(!demo){me=await api('/api/me');renderMe()}
  }catch(er){toast(er.msg||'That didn’t work')}});
$('adminBody').addEventListener('change',async function(e){
  var t=e.target;if(!(t.dataset.mid&&t.dataset.price))return;
  try{var b={};b[t.dataset.price]=parseFloat(t.value)||0;await api('/api/admin/models/'+t.dataset.mid,{method:'POST',body:b});toast('Price saved')}catch(er){toast(er.msg||'Couldn’t save')}});

/* ---------- login / boot ---------- */
function showAuth(msg){$('shell').hidden=true;$('auth').hidden=false;$('aerr').textContent=msg||'';$('pw').value=''}
function showApp(){
  $('auth').hidden=true;$('shell').hidden=false;newChat();
  api('/api/chats').then(function(l){chats=l;renderChats()}).catch(function(){});
}
function setMode(m){authMode=m;$('authsub').textContent=m==='login'?'Log in to continue.':'Create your account. You get free credit every day.';$('go').textContent=m==='login'?'Log in':'Create account';$('swap').textContent=m==='login'?'New here? Create an account':'Have an account? Log in';$('pw').autocomplete=m==='login'?'current-password':'new-password';$('aerr').textContent=''}
$('swap').onclick=function(){setMode(authMode==='login'?'signup':'login')};
async function submitAuth(){
  var email=$('em').value.trim(),pw=$('pw').value;
  if(!email||pw.length<8){$('aerr').textContent='Enter your email and a password of 8+ characters.';return}
  $('go').disabled=true;
  try{me=await api(authMode==='login'?'/api/login':'/api/signup',{method:'POST',body:{email:email,password:pw}});$('pw').value='';showApp()}
  catch(e){$('aerr').textContent=e.msg||'Something went wrong'}
  $('go').disabled=false}
$('go').onclick=submitAuth;
$('pw').addEventListener('keydown',function(e){if(e.key==='Enter')submitAuth()});
$('logout').onclick=async function(){if(demo){toast('Preview only');return}try{await api('/api/logout',{method:'POST'})}catch(e){}location.reload()};
async function boot(){
  try{me=await api('/api/me');showApp()}
  catch(e){
    if(e.status===401||e.status===403)showAuth(e.status===403?e.msg:'');
    else if(e.status===0||e.status===200||e.status===404||e.status===405){demo=true;me=demoMe();showApp();toast('Preview mode: no server is connected')}
    else showAuth(e.msg||'The server isn’t responding. Try again soon.')}
}
/* keep the layout inside the visible area when the keyboard opens */
var vv=window.visualViewport,appEl=document.querySelector('.app');
function fit(){
  if(!vv)return;
  root.style.setProperty('--vvh',vv.height+'px');
  appEl.style.transform=vv.offsetTop?'translateY('+vv.offsetTop+'px)':'';
  if(window.scrollY)window.scrollTo(0,0);
  if(stick)bottom();
}
if(vv){vv.addEventListener('resize',fit);vv.addEventListener('scroll',fit);fit()}
inp.addEventListener('focus',function(){setTimeout(fit,60);setTimeout(fit,320)});
boot();
})();
</script>
</body>
</html>
'''


# ======================= API =======================
@asynccontextmanager
async def lifespan(_app):
    init_db()
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

CSP = ("default-src 'self'; style-src 'self' 'unsafe-inline' https:; font-src https: data:; "
       "script-src 'self' 'unsafe-inline' https://cdnjs.cloudflare.com https://cdn.jsdelivr.net https://unpkg.com; "
       "img-src 'self' data: blob: https:; media-src https: data: blob:; connect-src 'self'; "
       "frame-ancestors 'none'; base-uri 'self'")


@app.middleware("http")
async def guard(request: Request, call_next):
    # Changing requests must be JSON: a simple, effective block against cross-site form attacks.
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        if not request.headers.get("content-type", "").startswith("application/json"):
            return JSONResponse({"detail": "Bad request"}, status_code=400)
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "same-origin"
    resp.headers["Content-Security-Policy"] = CSP
    return resp


EMAIL_RE = re.compile(r"^[^@\s]{1,100}@[^@\s]{1,100}\.[^@\s]{2,}$")
DUMMY_HASH = hash_pw("dummy-password")


def ip_of(request: Request) -> str:
    return request.client.host if request.client else "?"


def secs_to_reset() -> int:
    now = datetime.datetime.now(datetime.timezone.utc)
    nxt = (now + datetime.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return int((nxt - now).total_seconds())


def roll_day(c, uid):
    t = today()
    r = c.execute("SELECT day FROM users WHERE id=?", (uid,)).fetchone()
    if r and r["day"] != t:
        c.execute("UPDATE users SET day=?, daily_balance=? WHERE id=?",
                  (t, float(get_setting(c, "daily_credit")), uid))


def start_session(c, uid, response: Response):
    c.execute("DELETE FROM sessions WHERE expires<?", (int(time.time()),))
    tok = new_token()
    c.execute("INSERT INTO sessions VALUES(?,?,?)", (th(tok), uid, int(time.time()) + SESSION_DAYS * 86400))
    response.set_cookie(COOKIE, tok, max_age=SESSION_DAYS * 86400, httponly=True,
                        samesite="lax", secure=COOKIE_SECURE, path="/")


def current_user(request: Request):
    tok = request.cookies.get(COOKIE)
    if not tok:
        raise HTTPException(401, "Please log in")
    with db() as c:
        row = c.execute(
            "SELECT u.id, u.suspended FROM sessions s JOIN users u ON u.id=s.user_id "
            "WHERE s.token_hash=? AND s.expires>?", (th(tok), int(time.time()))).fetchone()
        if not row:
            raise HTTPException(401, "Please log in")
        if row["suspended"]:
            raise HTTPException(403, "This account is suspended")
        roll_day(c, row["id"])
        return c.execute("SELECT * FROM users WHERE id=?", (row["id"],)).fetchone()


def admin_user(u=Depends(current_user)):
    if not u["is_admin"]:
        raise HTTPException(403, "Admins only")
    return u


def me_payload(c, u):
    is_pro = u["plan"] != "free" or bool(u["is_admin"])
    models = [{"id": r["id"], "label": r["label"], "desc": r["descr"], "level": LEVELS.get(r["id"], 3),
               "group": "Lumen 1.1" if r["id"].startswith("nirnay") else "Claude",
               "locked": bool(r["paid_only"]) and not is_pro}
              for r in c.execute("SELECT * FROM models WHERE enabled=1 ORDER BY sort")]
    return {"email": u["email"], "is_admin": bool(u["is_admin"]), "plan": u["plan"],
            "daily": round(u["daily_balance"], 5), "paid": round(u["paid_balance"], 5),
            "daily_total": float(get_setting(c, "daily_credit")), "resets_in": secs_to_reset(),
            "contact": get_setting(c, "contact"), "models": models}


# ---------- auth ----------
class Cred(BaseModel):
    email: str = Field(min_length=3, max_length=200)
    password: str = Field(min_length=8, max_length=200)


@app.post("/api/signup")
def signup(b: Cred, request: Request, response: Response):
    if not limiter.hit("su:" + ip_of(request), 5, 3600):
        raise HTTPException(429, "Too many sign-ups from this network. Try again later.")
    email = b.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(400, "Enter a valid email address")
    pw = hash_pw(b.password)
    with db() as c:
        try:
            cur = c.execute(
                "INSERT INTO users(email,pw,is_admin,daily_balance,day,created) VALUES(?,?,?,?,?,?)",
                (email, pw, 1 if email == ADMIN_EMAIL else 0,
                 float(get_setting(c, "daily_credit")), today(), int(time.time())))
        except sqlite3.IntegrityError:
            raise HTTPException(409, "That email is already registered")
        start_session(c, cur.lastrowid, response)
        u = c.execute("SELECT * FROM users WHERE id=?", (cur.lastrowid,)).fetchone()
        return me_payload(c, u)


@app.post("/api/login")
def login(b: Cred, request: Request, response: Response):
    if not limiter.hit("li:" + ip_of(request), 10, 600):
        raise HTTPException(429, "Too many attempts. Try again in a few minutes.")
    email = b.email.strip().lower()
    with db() as c:
        u = c.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        ok = check_pw(b.password, u["pw"] if u else DUMMY_HASH)
        if not u or not ok:
            raise HTTPException(401, "Wrong email or password")
        if u["suspended"]:
            raise HTTPException(403, "This account is suspended")
        roll_day(c, u["id"])
        start_session(c, u["id"], response)
        u = c.execute("SELECT * FROM users WHERE id=?", (u["id"],)).fetchone()
        return me_payload(c, u)


@app.post("/api/logout")
def logout(request: Request, response: Response):
    tok = request.cookies.get(COOKIE)
    if tok:
        with db() as c:
            c.execute("DELETE FROM sessions WHERE token_hash=?", (th(tok),))
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}


@app.get("/api/me")
def me(u=Depends(current_user)):
    with db() as c:
        return me_payload(c, u)


# ---------- chats ----------
@app.get("/api/chats")
def list_chats(u=Depends(current_user)):
    with db() as c:
        rows = c.execute("SELECT id,title FROM chats WHERE user_id=? ORDER BY updated DESC, id DESC LIMIT 200",
                         (u["id"],)).fetchall()
        return [dict(r) for r in rows]


@app.post("/api/chats")
def new_chat(u=Depends(current_user)):
    with db() as c:
        cur = c.execute("INSERT INTO chats(user_id,updated) VALUES(?,?)", (u["id"], int(time.time())))
        return {"id": cur.lastrowid, "title": "New chat"}


@app.get("/api/chats/{cid}")
def get_chat(cid: int, u=Depends(current_user)):
    with db() as c:
        if not c.execute("SELECT 1 FROM chats WHERE id=? AND user_id=?", (cid, u["id"])).fetchone():
            raise HTTPException(404, "Chat not found")
        rows = c.execute("SELECT id,role,content,feedback,atts FROM messages WHERE chat_id=? ORDER BY id", (cid,)).fetchall()
        out = []
        for r in rows:
            d = {k: r[k] for k in ("id", "role", "content", "feedback")}
            if r["atts"]:
                try:
                    d["atts"] = [{"name": a["name"], "kind": a["kind"]} for a in json.loads(r["atts"])]
                except (ValueError, KeyError, TypeError):
                    pass
            out.append(d)
        return out


@app.delete("/api/chats/{cid}")
def delete_chat(cid: int, u=Depends(current_user)):
    with db() as c:
        c.execute("DELETE FROM chats WHERE id=? AND user_id=?", (cid, u["id"]))
    return {"ok": True}


class AttIn(BaseModel):
    name: str = Field(max_length=120)
    kind: str = Field(max_length=8)
    mime: str = Field(default="", max_length=60)
    data: str = Field(max_length=9_000_000)


class SendIn(BaseModel):
    content: str = Field(default="", max_length=MAX_MSG_CHARS)
    model: str = Field(max_length=40)
    regen: bool = False
    cont: bool = False
    atts: list[AttIn] = []


def _clean_atts(items):
    if len(items) > 4:
        raise HTTPException(400, "You can attach up to 4 files")
    out, total = [], 0
    for a in items:
        name = re.sub(r'[\x00-\x1f"<>]', "", a.name).strip()[:100] or "file"
        if a.kind == "text":
            out.append({"name": name, "kind": "text", "text": a.data[:150000]})
        elif a.kind in ("image", "pdf"):
            mime = "application/pdf" if a.kind == "pdf" else a.mime
            if a.kind == "image" and mime not in ("image/jpeg", "image/png", "image/webp", "image/gif"):
                raise HTTPException(400, "That image type isn’t supported")
            if len(a.data) > (7_000_000 if a.kind == "pdf" else 2_500_000):
                raise HTTPException(400, f"{name} is too large")
            try:
                base64.b64decode(a.data, validate=True)
            except Exception:
                raise HTTPException(400, f"{name} couldn’t be read")
            out.append({"name": name, "kind": a.kind, "mime": mime, "data": a.data})
        else:
            raise HTTPException(400, "That file type isn’t supported")
        total += len(a.data)
    if total > 12_000_000:
        raise HTTPException(400, "The attachments are too large together")
    return out


def _hist_item(role, content, atts, media):
    head, parts = "", []
    for a in atts:
        if a.get("kind") == "text":
            head += f'<attached_file name="{a["name"]}">\n{a.get("text", "")}\n</attached_file>\n\n'
        elif media and a.get("data"):
            parts.append({"kind": a["kind"], "mime": a["mime"], "data": a["data"]})
        else:
            head += f'[Attached {a["kind"]}: {a["name"]}, not sent again]\n'
    if role == "user" and atts and not content.strip():
        content = "Please look at the attached file(s)."
    item = {"role": role, "content": head + content}
    if parts:
        item["media"] = parts
    return item


def _hist_items(rows, slots):
    """rows are oldest first. Only the newest few messages with images or PDFs send them again."""
    items = []
    for r in reversed(rows):
        atts = []
        if r["role"] == "user" and r["atts"]:
            try:
                atts = json.loads(r["atts"])
            except ValueError:
                atts = []
        use = slots > 0 and any(a.get("data") for a in atts)
        if use:
            slots -= 1
        items.append(_hist_item(r["role"], r["content"], atts, use))
    return items[::-1]


def _line(o) -> bytes:
    return (json.dumps(o, ensure_ascii=False) + "\n").encode()


def settle(uid, cid, tier, out, usage, est_in, pin, pout, markup, kind="chat", replace_mid=None, est_out_chars=None):
    """Charge the user, log usage and save the reply. Returns (cost, total_balance, message_id)."""
    ti, to = usage if usage else (est_in, (len(out) if est_out_chars is None else est_out_chars) // 4 + 1)
    cost = (ti * pin + to * pout) / 1_000_000 * markup
    mid = None
    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        r = c.execute("SELECT daily_balance,paid_balance FROM users WHERE id=?", (uid,)).fetchone()
        d, p = r["daily_balance"], r["paid_balance"]
        use = min(d, cost)
        d -= use
        p = max(0.0, p - (cost - use))
        c.execute("UPDATE users SET daily_balance=?, paid_balance=? WHERE id=?", (d, p, uid))
        now = int(time.time())
        c.execute("INSERT INTO usage(user_id,day,kind,model,tokens_in,tokens_out,cost,created) VALUES(?,?,?,?,?,?,?,?)",
                  (uid, today(), kind, tier, ti, to, cost, now))
        if out and cid:
            if replace_mid:
                c.execute("DELETE FROM messages WHERE id=? AND chat_id=?", (replace_mid, cid))
            cur = c.execute("INSERT INTO messages(chat_id,user_id,role,content,model,tokens_in,tokens_out,cost,day,created) "
                            "VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (cid, uid, "assistant", out, tier, ti, to, cost, today(), now))
            mid = cur.lastrowid
            c.execute("UPDATE chats SET updated=? WHERE id=?", (now, cid))
        c.execute("COMMIT")
    return cost, d + p, mid


def _down(u, hint):
    msg = "Lumen AI isn’t available right now. Please try again later."
    if u["is_admin"]:
        msg += f" (Admin info: {hint})"
    raise HTTPException(503, msg)


def _prep(c, u, model_id):
    """Checks shared by everything that spends usage. Returns (model_row, provider, key, markup)."""
    m = c.execute("SELECT * FROM models WHERE id=? AND enabled=1", (model_id,)).fetchone()
    if not m:
        raise HTTPException(400, "That model isn’t available")
    if m["paid_only"] and u["plan"] == "free" and not u["is_admin"]:
        raise HTTPException(403, "This model is for Pro plans. Contact the admin to upgrade.")
    if u["daily_balance"] + u["paid_balance"] <= 0.000001:
        raise HTTPException(402, "You’ve used all of today’s free usage. It resets at midnight UTC, or contact "
                                 f"{get_setting(c, 'contact')} to upgrade.")
    cap = float(get_setting(c, "daily_cap"))
    spent = c.execute("SELECT COALESCE(SUM(cost),0) s FROM usage WHERE day=?", (today(),)).fetchone()["s"]
    if cap > 0 and spent >= cap:
        raise HTTPException(503, "Lumen AI has reached its daily limit. Please try again tomorrow.")
    provider = get_setting(c, "provider")
    key = ""
    if provider != "mock":
        provider = MODEL_MAP.get(m["id"], ("",))[0]
        if not provider:
            raise HTTPException(400, "That model isn’t available")
        blob = get_setting(c, "key_" + provider)
        if not blob:
            _down(u, f"no API key is saved for {provider}")
        try:
            key = dec(blob)
        except InvalidToken:
            _down(u, "the saved API key can’t be read, save it again")
    return m, provider, key, float(get_setting(c, "markup"))


# ----- identity: questions about the model, its maker or how it works get one fixed answer -----
_ID_PATTERNS = [
    r"who\s+(are|r)\s+(you|u)\b",
    r"what\s+(are|r)\s+(you|u)\b(?!\s+(doing|going|up\s+to|thinking|saying|talking|looking|trying|planning|working|reading))",
    r"(what\s*is|what's|tell\s+me|may\s+i\s+know|can\s+i\s+know)\s+(your|ur)\s+name",
    r"who\s+(made|created|built|developed|trained|designed|programmed|owns|invented)\s+(you|u|this\s+(ai|bot|assistant|chatbot|website|site|app))\b",
    r"who\s+is\s+your\s+(creator|developer|maker|owner|company|parent)",
    r"(which|what)\s+(ai\s+|llm\s+|language\s+|chat\s+)?(model|llm|version|engine)\s+(are\s+you|r\s+u|is\s+this|do\s+you\s+use|are\s+you\s+using|powers\s+you|is\s+behind)",
    r"(which|what)\s+(company|team|organi[sz]ation)\s+(made|created|built|developed|trained|owns)\s+(you|this)",
    r"are\s+you\s+(a\s+|an\s+|the\s+)?(gpt|chatgpt|openai|gemini|bard|google|claude|anthropic|llama|meta|deepseek|mistral|grok|copilot|api)\b",
    r"(powered|based|built|running)\s+(by|on)\s+(what|which|gemini|gpt|chatgpt|claude|google|openai|anthropic|llama)",
    r"how\s+(did|do|are)\s+you\s+(get|got|come|came|work|run|running|working)\b.{0,40}\b(website|site|app|here|platform)",
    r"how\s+are\s+you\s+(integrated|connected|deployed|hosted)",
    r"is\s+this\s+(an?\s+)?api\b",
    r"which\s+api\b",
    r"api\s+integrat",
    r"your\s+(training|architecture|underlying\s+model|knowledge\s+cutoff|parameters)",
    r"(tum|aap|tu)\s+kaun\b",
    r"kisne\s+(banaya|bnaya|train|develop|create|design)",
    r"(kaun|kon|konsa|kaunsa)\s*(sa\s+)?(model|ai|llm)\b",
    r"(tumhara|aapka|tera|tumhare|aapke)\s+(naam|name)\b",
    r"(tumhe|aapko|tujhe|tumko)\s+kisne\b",
    r"kis\s+company\b",
    r"(tum|aap)\s+kya\s+(ho|hain?)\b",
]
_ID_RX = re.compile("|".join("(?:%s)" % p for p in _ID_PATTERNS), re.I)
_HINGLISH_RX = re.compile(r"[\u0900-\u097F]|\b(tum|aap|tu|kaun|kisne|konsa|kaunsa|banaya|naam|kya|hai|ho|hain|mujhe|batao|tumhara|aapka)\b", re.I)
ID_REPLY_EN = ("I’m Lumen AI, model Lumen 1.1. I was developed and trained by Bytovex.\n\n"
               "Lumen AI is the assistant built into this website. I can answer questions, help you write and learn, "
               "explain code, and build web pages, documents and files that you can preview and download right here in the chat. I can’t share internal technical details.\n\n"
               "How can I help you today?")
ID_REPLY_HI = ("Main Lumen AI hoon, model Lumen 1.1. Mujhe Bytovex ne develop aur train kiya hai.\n\n"
               "Lumen AI is website me bana hua assistant hai. Main sawaalon ke jawab de sakta hoon, likhne aur seekhne me "
               "madad kar sakta hoon, code samjha sakta hoon, aur web pages, documents aur files bana kar chat me hi "
               "preview aur download ke liye de sakta hoon. Andar ki technical details main share nahi kar sakta.\n\n"
               "Aaj main aapki kaise madad karun?")


def identity_reply(q: str):
    """Returns the fixed identity answer if the question is about who/what the assistant is, else None."""
    q = q.strip().replace("’", "'")
    if len(q) > 160 or not _ID_RX.search(q):
        return None
    return ID_REPLY_HI if _HINGLISH_RX.search(q) else ID_REPLY_EN


def _canned_response(uid, cid, text, replace_mid=None):
    async def gen():
        buf = []
        try:
            for w in text.split(" "):
                buf.append(w + " ")
                yield _line({"t": w + " "})
                await asyncio.sleep(0.015)
        finally:
            cost, bal, mid = settle(uid, cid, "identity", "".join(buf).strip(), (0, 0), 0, 0.0, 0.0, 1.0,
                                    "identity", replace_mid)
        yield _line({"done": True, "cost": 0.0, "balance": bal, "mid": mid})

    return StreamingResponse(gen(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


CONTINUE_MSG = ("Continue exactly where you stopped, with no repetition and no commentary. "
                "Output raw file content only: do NOT start with a ``` fence or a language name. "
                "Close the code block with its closing fence only when the file is complete.")


_FOPEN = re.compile(r"^ {0,3}(`{3,})(.*)$")
_FCLOSE = re.compile(r"^ {0,3}(`{3,})[ \t]*$")


def _fence_open(t):
    """True if the text ends inside an unclosed fenced block."""
    n = 0
    for ln in t.split("\n"):
        if n:
            m = _FCLOSE.match(ln)
            if m and len(m.group(1)) >= n:
                n = 0
        else:
            m = _FOPEN.match(ln)
            if m and "`" not in m.group(2):
                n = len(m.group(1))
    return n > 0


def _strip_fence(t):
    """A continuation must not reopen a code fence: drop a leading ```lang line if the model adds one."""
    if t.lstrip().startswith("```"):
        return t.split("\n", 1)[1] if "\n" in t else ""
    return t


def _stream_response(uid, cid, provider, tier, key, hist, est_in, pin, pout, markup, kind,
                     system=None, max_out=None, replace_mid=None, is_admin=False, prefix=""):
    async def gen():
        text, usage_in, usage_out, have_usage, err, stop = [], 0, 0, False, "", ""
        head = "" if prefix else None  # a continuation must not reopen a code fence
        try:
            usage = None
            async for ev in ai_stream(provider, tier, key, hist, system, max_out):
                if ev[0] == "text":
                    chunk = ev[1]
                    if head is not None:
                        head += chunk
                        if "\n" not in head and len(head) < 80:
                            continue
                        chunk, head = _strip_fence(head), None
                    if chunk:
                        text.append(chunk)
                        yield _line({"t": chunk})
                elif ev[0] == "stop":
                    stop = ev[1]
                else:
                    usage = ev[1]
            if head:
                chunk = _strip_fence(head)
                if chunk:
                    text.append(chunk)
                    yield _line({"t": chunk})
            if usage:
                have_usage = True
                usage_in += usage[0]
                usage_out += usage[1]
        except ProviderError as e:
            err = str(e)
            if is_admin and e.hint:
                err += f" (Admin info: {e.hint})"
        except Exception:
            err = "Something went wrong. Please try again."
        finally:
            new = "".join(text)
            out = prefix + new
            if new or have_usage:
                cost, bal, mid = settle(uid, cid, tier, out, (usage_in, usage_out) if have_usage else None,
                                        est_in, pin, pout, markup, kind, replace_mid, est_out_chars=len(new))
            else:
                cost, bal, mid = 0.0, None, None
        if err:
            yield _line({"error": err})
        trunc = stop == "max_tokens" or _fence_open(out)
        yield _line({"done": True, "cost": cost, "balance": bal, "mid": mid, "trunc": trunc})

    return StreamingResponse(gen(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------- admin mock checker: "/code 5000 lines" (no AI, no cost) ----------
MOCK_RX = re.compile(r"^/code\s+(\d{1,5})(?:\s*lines?)?\s*$", re.I)
MOCK_MAX_LINES = 20000


def _mock_code(n):
    n = max(1, min(n, MOCK_MAX_LINES))
    lines = ["// Mock file made by the admin checker. No AI was used.", f"// This file has exactly {n} lines."]
    i = 0
    while len(lines) < n:
        i += 1
        lines += ["", f"/* ---- section {i} ---- */", f"function mock{i}(a, b) {{", f"  const total = a + b + {i};",
                  "  if (total % 2 === 0) {", f"    return \"even-{i}\";", "  }", f"  return \"odd-{i}\";", "}"]
        if i % 40 == 3:  # a raw triple-backtick block inside the file, to test the fence parser
            lines += ["", "/*", "```js", f"console.log('nested fence {i}');", "```", "*/"]
    return "\n".join(lines[:n]), n


def _mock_code_response(uid, cid, n, replace_mid=None):
    body, n = _mock_code(n)
    text = f"Mock code with {n} lines. No AI was used.\n\n````file:mock-code.js\n{body}\n````\n\nDone, no errors on the server side."

    async def gen():
        sent = []
        try:
            for i in range(0, len(text), 80):
                sent.append(text[i:i + 80])
                yield _line({"t": sent[-1]})
                await asyncio.sleep(0.004)
        finally:
            cost, bal, mid = settle(uid, cid, "mockcode", "".join(sent), (0, 0), 0, 0.0, 0.0, 1.0, "mockcode", replace_mid)
        yield _line({"done": True, "cost": 0.0, "balance": bal, "mid": mid, "trunc": False})

    return StreamingResponse(gen(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/chats/{cid}/send")
async def send(cid: int, b: SendIn, u=Depends(current_user)):
    if not limiter.hit(f"m:{u['id']}", 20, 60):
        raise HTTPException(429, "You’re sending messages too fast. Wait a moment.")
    atts = _clean_atts(b.atts) if (b.atts and not b.regen and not b.cont) else []
    if not b.regen and not b.cont and not b.content.strip() and not atts:
        raise HTTPException(400, "Write a message or attach a file")
    with db() as c:
        chat = c.execute("SELECT * FROM chats WHERE id=? AND user_id=?", (cid, u["id"])).fetchone()
        if not chat:
            raise HTTPException(404, "Chat not found")
        q = b.content
        if b.regen or b.cont:
            r0 = c.execute("SELECT content FROM messages WHERE chat_id=? AND role='user' ORDER BY id DESC LIMIT 1", (cid,)).fetchone()
            q = r0["content"] if r0 else ""
        mock = MOCK_RX.match(q.strip()) if u["is_admin"] else None
        if mock and b.cont:
            raise HTTPException(400, "A mock reply can’t be continued. Send the command again.")
        m, provider, key, markup = (None,) * 4 if mock else _prep(c, u, b.model)
        replace_mid, prior = None, ""
        if b.regen or b.cont:
            last = c.execute("SELECT id,role,content FROM messages WHERE chat_id=? ORDER BY id DESC LIMIT 1", (cid,)).fetchone()
            if not last or last["role"] != "assistant":
                raise HTTPException(400, "Nothing to continue" if b.cont else "Nothing to regenerate")
            replace_mid = last["id"]
            if b.cont:
                prior = last["content"]
        rows = c.execute("SELECT role,content,atts FROM messages WHERE chat_id=? AND id<>? ORDER BY id DESC LIMIT ?",
                         (cid, replace_mid or 0, HISTORY_MSGS)).fetchall()[::-1]
        hist = _hist_items(rows, 2 if (b.regen or b.cont or not any(a["kind"] != "text" for a in atts)) else 1)
        while hist and hist[0]["role"] != "user":
            hist.pop(0)
        if b.regen or b.cont:
            if not hist or hist[-1]["role"] != "user":
                raise HTTPException(400, "Nothing to regenerate")
        else:
            hist.append(_hist_item("user", b.content, atts, True))
            now = int(time.time())
            c.execute("INSERT INTO messages(chat_id,user_id,role,content,atts,day,created) VALUES(?,?,?,?,?,?,?)",
                      (cid, u["id"], "user", b.content, json.dumps(atts) if atts else None, today(), now))
            title = chat["title"]
            if title == "New chat":
                title = " ".join(b.content.split())[:40] or (atts[0]["name"][:40] if atts else "New chat")
            c.execute("UPDATE chats SET title=?, updated=? WHERE id=?", (title, now, cid))
        pin, pout, tier = (m["in_price"], m["out_price"], m["id"]) if m else (0.0, 0.0, "mockcode")
    if mock:
        return _mock_code_response(u["id"], cid, int(mock.group(1)), replace_mid)
    if b.cont:
        hist = hist[-1:] + [{"role": "assistant", "content": prior}, {"role": "user", "content": CONTINUE_MSG}]  # only the last request, so a continue stays cheap
    else:
        canned = identity_reply(hist[-1]["content"]) if provider in ("gemini", "mock") else None
        if canned:
            return _canned_response(u["id"], cid, canned, replace_mid)
    est_in = sum(len(x["content"]) for x in hist) // 4 + 1
    return _stream_response(u["id"], cid, provider, tier, key, hist, est_in, pin, pout, markup, "chat",
                            replace_mid=replace_mid, is_admin=bool(u["is_admin"]), prefix=prior)


class FbIn(BaseModel):
    value: int = Field(ge=-1, le=1)


@app.post("/api/messages/{mid}/feedback")
def feedback(mid: int, b: FbIn, u=Depends(current_user)):
    with db() as c:
        cur = c.execute("UPDATE messages SET feedback=? WHERE id=? AND role='assistant' "
                        "AND chat_id IN (SELECT id FROM chats WHERE user_id=?)", (b.value, mid, u["id"]))
        if cur.rowcount == 0:
            raise HTTPException(404, "Message not found")
    return {"ok": True}


# ---------- admin ----------
@app.get("/api/admin/overview")
def overview(a=Depends(admin_user)):
    with db() as c:
        t = today()
        one = lambda q, *p: c.execute(q, p).fetchone()[0]
        return {
            "users": one("SELECT COUNT(*) FROM users"),
            "active": one("SELECT COUNT(DISTINCT user_id) FROM usage WHERE day=?", t),
            "spent": round(one("SELECT COALESCE(SUM(cost),0) FROM usage WHERE day=?", t), 4),
            "likes": one("SELECT COUNT(*) FROM messages WHERE feedback=1"),
            "dislikes": one("SELECT COUNT(*) FROM messages WHERE feedback=-1"),
            "settings": {k: get_setting(c, k) for k in ("provider", "daily_credit", "daily_cap", "markup", "contact")},
            "keys": {p: bool(get_setting(c, "key_" + p)) for p in ("gemini", "claude")},
            "models": [dict(r) for r in c.execute("SELECT * FROM models ORDER BY sort")],
        }


class SettingsIn(BaseModel):
    provider: Optional[str] = None
    daily_credit: Optional[float] = Field(None, ge=0, le=1000)
    daily_cap: Optional[float] = Field(None, ge=0, le=1000000)
    markup: Optional[float] = Field(None, ge=0.1, le=100)
    contact: Optional[str] = Field(None, max_length=200)


@app.post("/api/admin/settings")
def save_settings(b: SettingsIn, a=Depends(admin_user)):
    if b.provider is not None and b.provider not in ("mock", "live", "gemini", "claude"):
        raise HTTPException(400, "Unknown provider")
    with db() as c:
        for k, v in b.model_dump().items():
            if v is not None:
                set_setting(c, k, v)
    return {"ok": True}


class KeyIn(BaseModel):
    provider: str
    key: str = Field(max_length=500)


@app.post("/api/admin/key")
def save_key(b: KeyIn, a=Depends(admin_user)):
    if b.provider not in ("gemini", "claude"):
        raise HTTPException(400, "Unknown provider")
    key = b.key.strip()
    with db() as c:
        if key:
            set_setting(c, "key_" + b.provider, enc(key))
        else:
            c.execute("DELETE FROM settings WHERE key=?", ("key_" + b.provider,))
    return {"ok": True}


class ModelIn(BaseModel):
    enabled: Optional[bool] = None
    paid_only: Optional[bool] = None
    in_price: Optional[float] = Field(None, ge=0, le=10000)
    out_price: Optional[float] = Field(None, ge=0, le=10000)


@app.post("/api/admin/models/{mid}")
def edit_model(mid: str, b: ModelIn, a=Depends(admin_user)):
    with db() as c:
        if not c.execute("SELECT 1 FROM models WHERE id=?", (mid,)).fetchone():
            raise HTTPException(404, "Model not found")
        for col, v in b.model_dump().items():
            if v is not None:
                c.execute(f"UPDATE models SET {col}=? WHERE id=?", (int(v) if isinstance(v, bool) else v, mid))
    return {"ok": True}


@app.get("/api/admin/users")
def list_users(a=Depends(admin_user)):
    with db() as c:
        rows = c.execute("SELECT id,email,plan,is_admin,suspended,daily_balance,paid_balance FROM users "
                         "ORDER BY id DESC LIMIT 500").fetchall()
        return [dict(r) for r in rows]


class UserIn(BaseModel):
    amount: float = Field(0, ge=-100000, le=100000)
    plan: Optional[str] = None
    suspended: Optional[bool] = None


@app.post("/api/admin/users/{uid}")
def edit_user(uid: int, b: UserIn, a=Depends(admin_user)):
    if b.suspended and uid == a["id"]:
        raise HTTPException(400, "You can’t suspend your own account")
    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        r = c.execute("SELECT paid_balance FROM users WHERE id=?", (uid,)).fetchone()
        if not r:
            c.execute("ROLLBACK")
            raise HTTPException(404, "User not found")
        c.execute("UPDATE users SET paid_balance=? WHERE id=?", (max(0.0, r["paid_balance"] + b.amount), uid))
        if b.plan in ("free", "pro"):
            c.execute("UPDATE users SET plan=? WHERE id=?", (b.plan, uid))
        if b.suspended is not None:
            c.execute("UPDATE users SET suspended=? WHERE id=?", (int(b.suspended), uid))
            if b.suspended:
                c.execute("DELETE FROM sessions WHERE user_id=?", (uid,))
        c.execute("COMMIT")
    return {"ok": True}


@app.get("/", include_in_schema=False)
def index():
    return HTMLResponse(INDEX_HTML)
