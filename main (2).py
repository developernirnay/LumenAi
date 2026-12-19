"""
Nirnay AI - a multi-user AI chat website in ONE file (backend + website).

Run locally:   pip install -r requirements.txt
               uvicorn main:app --host 127.0.0.1 --port 8000
Render start:  uvicorn main:app --host 0.0.0.0 --port $PORT --proxy-headers

Environment variables (set them on your host; a local .env file also works):
  ADMIN_EMAIL    the email that becomes admin when it signs up (required)
  SECRET_KEY     encrypts saved API keys. Create once and keep it forever:
                 python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
  COOKIE_SECURE  set to 1 on https sites (recommended online)
  DB_PATH        where the SQLite database lives (use a persistent disk)
  GEMINI_FAST / GEMINI_BALANCED / GEMINI_ADVANCED, CLAUDE_FAST / CLAUDE_BALANCED / CLAUDE_ADVANCED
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
MAX_OUT_TOKENS = 1500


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
  day TEXT, created INTEGER);
CREATE INDEX IF NOT EXISTS i_msg_chat ON messages(chat_id, id);
CREATE INDEX IF NOT EXISTS i_msg_day ON messages(day);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS models(
  id TEXT PRIMARY KEY, label TEXT, descr TEXT, enabled INTEGER, paid_only INTEGER,
  in_price REAL, out_price REAL, sort INTEGER);
"""

# id, label, description, enabled, paid_only, in_price, out_price (USD per 1M tokens), sort
DEFAULT_MODELS = [
    ("fast", "Fast", "Quick answers, lowest credit use", 1, 0, 0.10, 0.40, 1),
    ("balanced", "Balanced", "Best mix of quality and cost", 1, 0, 0.30, 2.50, 2),
    ("advanced", "Advanced", "Most capable, uses more credit", 1, 1, 1.25, 10.0, 3),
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
        for k, v in DEFAULT_SETTINGS.items():
            c.execute("INSERT OR IGNORE INTO settings(key,value) VALUES(?,?)", (k, v))
        for m in DEFAULT_MODELS:
            c.execute("INSERT OR IGNORE INTO models VALUES(?,?,?,?,?,?,?,?)", m)


# ======================= AI providers =======================
TIERS = {
    "gemini": {
        "fast": os.environ.get("GEMINI_FAST", "gemini-flash-lite-latest"),
        "balanced": os.environ.get("GEMINI_BALANCED", "gemini-flash-latest"),
        "advanced": os.environ.get("GEMINI_ADVANCED", "gemini-pro-latest"),
    },
    "claude": {
        "fast": os.environ.get("CLAUDE_FAST", "claude-haiku-5-5"),
        "balanced": os.environ.get("CLAUDE_BALANCED", "claude-sonnet-5-5"),
        "advanced": os.environ.get("CLAUDE_ADVANCED", "claude-opus-5-5"),
    },
}
SYSTEM = ("You are Nirnay AI, a thoughtful and honest assistant. Reply in the same language the user writes in, including Hinglish. "
          "Lead with the answer and keep paragraphs short. Use Markdown only when it helps: short lists, tables for comparisons, "
          "and fenced code blocks with a language name for code. Avoid filler and do not repeat the question.")


class ProviderError(Exception):
    pass


def _status_msg(code: int) -> str:
    if code in (401, 403):
        return "The AI service rejected the API key. Please tell the admin."
    if code == 429:
        return "The AI service is busy or its free limit was reached. Try again in a minute."
    if code == 404:
        return "That AI model name isn’t available any more (error 404). Please tell the admin to update it."
    if code == 400:
        return "The AI service couldn’t process that request (error 400)."
    return f"The AI service is unavailable right now (error {code}). Please try again."


async def ai_stream(provider, tier, key, history):
    if provider == "mock":
        gen = _mock(history)
    elif provider == "gemini":
        gen = _gemini(TIERS["gemini"][tier], key, history)
    elif provider == "claude":
        gen = _claude(TIERS["claude"][tier], key, history)
    else:
        raise ProviderError("Unknown AI provider.")
    try:
        async for ev in gen:
            yield ev
    except httpx.HTTPError:
        raise ProviderError("Couldn’t reach the AI service. Please try again.")


async def _mock(history):
    last = history[-1]["content"].strip().replace("\n", " ")[:160]
    reply = ("This is a test reply from mock mode, so no real AI is used and no API key is needed. "
             f"You said: {last}\n\nHere is a tiny example:\n\n```python\nprint('Nirnay AI works')\n```\n")
    for w in reply.split(" "):
        yield ("text", w + " ")
        await asyncio.sleep(0.03)
    # Fixed fake usage so credits visibly go down while testing.
    yield ("usage", (2000, 4000))


def _client():
    return httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=120.0))


async def _gemini(model, key, history):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM}]},
        "contents": [{"role": "user" if m["role"] == "user" else "model",
                      "parts": [{"text": m["content"]}]} for m in history],
        "generationConfig": {"maxOutputTokens": MAX_OUT_TOKENS},
    }
    usage = (0, 0)
    async with _client() as cl:
        async with cl.stream("POST", url, json=body, headers={"x-goog-api-key": key}) as r:
            if r.status_code != 200:
                await r.aread()
                raise ProviderError(_status_msg(r.status_code))
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                try:
                    d = json.loads(line[5:].strip())
                except ValueError:
                    continue
                for cand in d.get("candidates", []):
                    for part in cand.get("content", {}).get("parts", []):
                        if part.get("text"):
                            yield ("text", part["text"])
                u = d.get("usageMetadata")
                if u:
                    usage = (u.get("promptTokenCount", 0),
                             u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0))
    yield ("usage", usage)


async def _claude(model, key, history):
    body = {
        "model": model, "max_tokens": MAX_OUT_TOKENS, "system": SYSTEM, "stream": True,
        "messages": [{"role": m["role"], "content": m["content"]} for m in history],
    }
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    tin = tout = 0
    async with _client() as cl:
        async with cl.stream("POST", "https://api.anthropic.com/v1/messages", json=body, headers=headers) as r:
            if r.status_code != 200:
                await r.aread()
                raise ProviderError(_status_msg(r.status_code))
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                try:
                    d = json.loads(line[5:].strip())
                except ValueError:
                    continue
                t = d.get("type")
                if t == "message_start":
                    tin = d.get("message", {}).get("usage", {}).get("input_tokens", 0)
                elif t == "content_block_delta" and d.get("delta", {}).get("type") == "text_delta":
                    yield ("text", d["delta"].get("text", ""))
                elif t == "message_delta":
                    tout = d.get("usage", {}).get("output_tokens", tout)
    yield ("usage", (tin, tout))


# ======================= website (HTML/JS/CSS) =======================
INDEX_HTML = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Nirnay AI</title>
<meta name="claude:search" content="Nirnay AI is a multi-user AI chat website in a black and white iOS 26 Liquid Glass style, with login, daily credit per user, an iOS-style model switcher, streaming replies, dark and light mode, and an admin panel for keys, models and users.">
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
.scroll{flex:1;overflow:auto;padding:calc(84px + env(safe-area-inset-top,0px)) 16px 130px}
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
.bd.live>:last-child::after{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--ink);margin-left:6px;vertical-align:1px;animation:bl 1s ease-in-out infinite}
.bd.live>pre:last-child::after{display:none}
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
</style>
</head>
<body>
<div class="app">
<div class="authw" id="auth" hidden>
  <div class="card glass">
    <h1>Nirnay AI</h1>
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
  <div class="brand">Nirnay AI</div>
  <div class="seg"><button id="tChat" class="on">Chat</button><button id="tAdmin" hidden>Admin</button></div>
  <button class="new" id="newchat">New chat</button>
  <div class="list" id="list"></div>
  <div class="sfoot"><span id="who"></span><button id="logout">Log out</button></div>
</aside>
<div class="scrim" id="scrim"></div>

<div class="top">
  <button class="circ glass menu" id="menu" aria-label="Menu">☰</button>
  <button class="pill glass" id="modelBtn" aria-haspopup="dialog"><span id="mbars"></span><span id="modelName">Model</span><span style="opacity:.5">⌄</span></button>
  <div class="sp"></div>
  <div class="pill glass" aria-label="Daily credit"><span class="ring" id="ring"></span><span id="left">$0.00</span><span class="t" style="color:var(--mut);font-weight:500">left</span></div>
  <button class="circ glass" id="theme" aria-label="Toggle theme">◐</button>
</div>

<div class="sheet glass" id="sheet" role="dialog" aria-label="Choose a model">
  <div class="grab"></div>
  <div class="sttl">Model</div>
  <div id="opts"></div>
  <div class="sfn">More bars means a stronger answer and faster credit use.</div>
</div>

<main>
<section class="view on" id="vChat">
  <div class="scroll" id="scroll"><div class="col" id="thread"></div></div>
  <div class="composer">
    <div class="banner glass" id="banner"></div>
    <div class="box glass">
      <button class="ib" id="attach" aria-label="Attach file">＋</button>
      <textarea id="inp" rows="1" placeholder="Message Nirnay AI" aria-label="Message"></textarea>
      <button class="ib send" id="send" aria-label="Send">↑</button>
    </div>
  </div>
</section>
<section class="view" id="vAdmin"><div class="admin"><div class="col" id="adminBody"></div></div></section>
</main>
</div>
</div>
<div class="toast glass" id="toast" role="status"></div>

<script>
(function(){
var $=function(i){return document.getElementById(i)},root=document.documentElement;
var demo=false,me=null,chats=[],cid=null,model='balanced',busy=false,stick=true,ctl=null,authMode='login';
try{var th=localStorage.getItem('nirnay-theme');if(th)root.setAttribute('data-theme',th);var sm=localStorage.getItem('nirnay-model');if(sm)model=sm}catch(e){}
function toast(t){var e=$('toast');e.textContent=t;e.classList.add('on');clearTimeout(toast.t);toast.t=setTimeout(function(){e.classList.remove('on')},2400)}
function esc(s){return String(s).replace(/[&<>"]/g,function(c){return{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]})}
function money(v){return '$'+(v>=0.1||v===0?v.toFixed(2):v.toFixed(3))}
function fmtT(s){return Math.floor(s/3600)+'h '+Math.floor(s%3600/60)+'m'}
function sleep(ms){return new Promise(function(r){setTimeout(r,ms)})}
function cap(s){return s.charAt(0).toUpperCase()+s.slice(1)}

/* ---------- preview data (used only when no server answers) ---------- */
var F='\x60\x60\x60';
var DEMO_TXT='Here’s a quick preview of how answers look.\n\n## Pricing basics\n\nStart small and keep it simple:\n\n- **Free daily credit** for every user\n- Price above your cost\n- Review usage weekly\n\n| Model | Speed | Cost |\n|---|---|---|\n| Fast | Quick | Low |\n| Balanced | Medium | Medium |\n\n'+F+'python\nprint("Nirnay AI works")\n'+F+'\n';
function demoMe(){return{email:'you@example.com',is_admin:true,plan:'free',daily:0.18,paid:0,daily_total:0.25,resets_in:22320,contact:'admin@yoursite.com',models:[
{id:'fast',label:'Fast',desc:'Quick answers, lowest credit use',level:1,locked:false},
{id:'balanced',label:'Balanced',desc:'Best mix of quality and cost',level:2,locked:false},
{id:'advanced',label:'Advanced',desc:'Most capable, uses more credit',level:3,locked:true}]}}
function demoApi(p,o){
  var m=(o&&o.method)||'GET',R=function(x){return Promise.resolve(x)};
  if(p==='/api/me')return R(me);
  if(p==='/api/chats')return R(m==='GET'?[{id:1,title:'Plan my launch pricing'},{id:2,title:'Fix my Python login bug'},{id:3,title:'Explain SQL joins simply'}]:{id:Date.now(),title:'New chat'});
  if(/^\/api\/chats\/\d+$/.test(p))return R(m==='GET'?[{role:'user',content:'How should I price my plans?'},{role:'assistant',content:'Start with a **free daily credit** and one paid plan:\n\n- Price above your cost\n- Keep Fast cheap\n- Review usage weekly'}]:{ok:true});
  if(p==='/api/admin/overview')return R({users:128,active:41,spent:6.82,settings:{provider:'mock',daily_credit:'0.25',daily_cap:'15',markup:'1.0',contact:'admin@yoursite.com'},keys:{gemini:false,claude:false},models:[{id:'fast',label:'Fast',enabled:1,paid_only:0,in_price:0.1,out_price:0.4},{id:'balanced',label:'Balanced',enabled:1,paid_only:0,in_price:0.3,out_price:2.5},{id:'advanced',label:'Advanced',enabled:1,paid_only:1,in_price:1.25,out_price:10}]});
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
function md(src){
  var parts=src.split(/```/),h='';
  parts.forEach(function(p,i){
    if(i%2){var nl=p.indexOf('\n'),lang=nl>-1?p.slice(0,nl).trim():'',code=nl>-1?p.slice(nl+1):p;
      h+='<pre><div class="ph"><span>'+esc(lang||'code')+'</span><button class="cp">Copy</button></div><code>'+esc(code.replace(/\n$/,''))+'</code></pre>'}
    else h+=blocks(p)});
  return h}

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
  $('opts').innerHTML=me.models.map(function(x){return'<button class="opt'+(x.id===model?' on':'')+(x.locked?' lk':'')+'" data-m="'+esc(x.id)+'"><span class="ic2">'+bars(x.level)+'</span><div><b>'+esc(x.label)+'</b><small>'+esc(x.desc)+'</small></div>'+(x.locked?'<span class="tag">Pro</span>':'<span class="lv">'+['','Low','Medium','High'][x.level]+' use</span>')+'</button>'}).join('');
}
$('opts').addEventListener('click',function(e){
  var b=e.target.closest('.opt');if(!b)return;
  var x=me.models.filter(function(y){return y.id===b.dataset.m})[0];
  if(x.locked){toast('This model is for Pro plans. Contact the admin to upgrade.');return}
  model=x.id;try{localStorage.setItem('nirnay-model',model)}catch(er){}
  renderSheet();setTimeout(closeAll,180)});
function renderMe(){
  var c=credit(),tot=Math.max(me.daily_total,0.0001);
  $('left').textContent=money(c);$('ring').style.setProperty('--p',Math.min(100,c/tot*100));
  var b=$('banner');b.classList.toggle('on',c<=0.00001);
  b.textContent='You’re out of credit for today. It resets in '+fmtT(me.resets_in)+', or contact '+me.contact+' to buy a plan.';
  var r=$('rst');if(r)r.textContent='Your daily credit resets in '+fmtT(me.resets_in)+'.';
  $('tAdmin').hidden=!me.is_admin;$('who').textContent=me.email;renderSheet();
}

/* ---------- chats ---------- */
var thread=$('thread'),scroll=$('scroll'),inp=$('inp');
scroll.addEventListener('scroll',function(){stick=scroll.scrollHeight-scroll.scrollTop-scroll.clientHeight<80});
function bottom(){if(stick)scroll.scrollTop=scroll.scrollHeight}
function emptyHtml(){return'<div class="empty" id="empty"><h1>What can I help with?</h1><p id="rst"></p><div class="chips"><button class="chip glass">Write a Python function</button><button class="chip glass">Explain something simply</button><button class="chip glass">Plan a small project</button></div></div>'}
function renderChats(){
  $('list').innerHTML=chats.length?'<div class="grp">Chats</div>'+chats.map(function(c){return'<div class="item'+(c.id===cid?' on':'')+'" data-id="'+c.id+'"><button class="tt">'+esc(c.title)+'</button><button class="del" aria-label="Delete chat">×</button></div>'}).join(''):'<div class="grp">No chats yet</div>';
}
function newChat(){cid=null;thread.innerHTML=emptyHtml();if(me)renderMe();renderChats();closeAll();show('chat')}
function addTools(a){if(a.querySelector('.tools'))return;a.insertAdjacentHTML('beforeend','<div class="tools"><button class="cpa">Copy</button></div>')}
function addMsg(role,text){var d=document.createElement('div');d.className='msg '+(role==='user'?'me':'ai');
  if(role==='user')d.textContent=text;
  else{d.innerHTML='<div class="tl"></div><div class="bd"></div>';d.querySelector('.bd').innerHTML=md(text);d._t=text;if(text)addTools(d)}
  thread.appendChild(d);return d}
async function openChat(id){
  try{var ms=await api('/api/chats/'+id);cid=id;thread.innerHTML='';stick=true;ms.forEach(function(m){addMsg(m.role,m.content)});renderChats();show('chat');bottom()}
  catch(e){toast(e.msg||'Couldn’t open that chat')}}
$('list').addEventListener('click',async function(e){
  var it=e.target.closest('.item');if(!it)return;var id=+it.dataset.id;
  if(e.target.closest('.del')){try{await api('/api/chats/'+id,{method:'DELETE'});chats=chats.filter(function(c){return c.id!==id});if(cid===id)newChat();else renderChats()}catch(er){toast(er.msg)}}
  else openChat(id)});
thread.addEventListener('click',function(e){
  var t=e.target;
  if(t.classList.contains('chip')){inp.value=t.textContent;send();return}
  var txt=null;
  if(t.classList.contains('cp'))txt=t.closest('pre').querySelector('code').textContent;
  else if(t.classList.contains('cpa')){var m=t.closest('.ai');txt=m&&m._t}
  if(txt!==null){try{navigator.clipboard.writeText(txt).then(function(){toast('Copied')},function(){toast('Couldn’t copy')})}catch(er){toast('Couldn’t copy')}}});
$('newchat').onclick=newChat;

async function send(){
  if(busy){if(ctl)ctl.abort();return}
  var text=inp.value.trim();if(!text)return;
  if(credit()<=0.00001){toast('Out of credit for today');return}
  busy=true;stick=true;ctl=new AbortController();$('send').textContent='■';
  var em=$('empty');if(em)em.remove();
  inp.value='';inp.style.height='auto';
  addMsg('user',text);
  var a=document.createElement('div');a.className='msg ai';
  a.innerHTML='<div class="tl"><span class="think">'+SPARK+'<span class="shim">Thinking…</span></span></div><div class="bd"></div>';
  thread.appendChild(a);bottom();
  var tl=a.querySelector('.tl'),bd=a.querySelector('.bd');
  var acc='',shown=0,err='',t0=Date.now(),first=true,fin=false,pumping=false;
  function paint(live){bd.innerHTML=md(acc.slice(0,shown));bd.classList.toggle('live',live)}
  function startPump(){
    if(pumping)return;pumping=true;
    (function step(){
      if(shown<acc.length){shown=Math.min(acc.length,shown+Math.max(2,Math.ceil((acc.length-shown)/10)));paint(true);bottom()}
      if(!fin||shown<acc.length)requestAnimationFrame(step);else pumping=false})()}
  function tok(t){
    if(first){first=false;tl.innerHTML='<span class="think done">'+SPARK+'Thought for '+Math.max(1,Math.round((Date.now()-t0)/1000))+'s</span>'}
    acc+=t;startPump()}
  try{
    if(!cid){var c=await api('/api/chats',{method:'POST'});cid=c.id;chats.unshift({id:c.id,title:text.slice(0,40)});renderChats()}
    if(demo){
      await sleep(1100);
      var ws=DEMO_TXT.split(' ');
      for(var i=0;i<ws.length;i++){if(ctl.signal.aborted)break;tok(ws[i]+' ');await sleep(35)}
      me.daily=Math.max(0,me.daily-0.012);
    }else{
      var r=await fetch('/api/chats/'+cid+'/send',{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json'},body:JSON.stringify({content:text,model:model}),signal:ctl.signal});
      if(!r.ok){var j=null;try{j=await r.json()}catch(x){}if(r.status===401){showAuth('Your session ended. Please log in again.')}throw{msg:(j&&typeof j.detail==='string')?j.detail:'Something went wrong. Please try again.'}}
      var rd=r.body.getReader(),dc=new TextDecoder(),buf='';
      for(;;){var x=await rd.read();if(x.done)break;buf+=dc.decode(x.value,{stream:true});var k;
        while((k=buf.indexOf('\n'))>=0){var ln=buf.slice(0,k).trim();buf=buf.slice(k+1);if(!ln)continue;var o;try{o=JSON.parse(ln)}catch(z){continue}
          if(o.t)tok(o.t);else if(o.error)err=o.error}}
    }
  }catch(e){if(!(e&&e.name==='AbortError'))err=(e&&e.msg)||'Connection lost. Please try again.'}
  fin=true;if(ctl&&ctl.signal.aborted)shown=acc.length;
  while(pumping)await sleep(16);
  shown=acc.length;paint(false);a._t=acc;
  if(!acc)tl.innerHTML='';
  if(err)bd.insertAdjacentHTML('beforeend','<p class="errnote">'+esc(err)+'</p>');
  if(acc)addTools(a);else if(!err)a.remove();
  busy=false;ctl=null;$('send').textContent='↑';
  if(!demo){try{me=await api('/api/me');chats=await api('/api/chats')}catch(e){}}
  renderMe();renderChats();bottom();
}
$('send').onclick=send;
inp.addEventListener('keydown',function(e){if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send()}});
inp.addEventListener('input',function(){inp.style.height='auto';inp.style.height=Math.min(inp.scrollHeight,150)+'px'});
$('attach').onclick=function(){toast('File upload comes in a later version')};

/* ---------- admin ---------- */
async function loadAdmin(){
  try{
    var d=await Promise.all([api('/api/admin/overview'),api('/api/admin/users')]),o=d[0],us=d[1],s=o.settings;
    $('adminBody').innerHTML='<h2>Admin</h2>'
    +'<div class="grpbox glass stats"><div class="row"><small>Users</small><b>'+o.users+'</b></div><div class="row"><small>Active today</small><b>'+o.active+'</b></div><div class="row"><small>Spent today</small><b>$'+o.spent+'</b></div><div class="row"><small>Daily spend cap</small><b>'+(+s.daily_cap>0?'$'+s.daily_cap:'None')+'</b></div></div>'
    +'<div class="sh">AI provider</div><div class="seg" style="margin:0">'+['mock','gemini','claude'].map(function(p){return'<button data-prov="'+p+'" class="'+(s.provider===p?'on':'')+'">'+cap(p)+'</button>'}).join('')+'</div>'
    +'<div class="note">Mock needs no key and gives fake replies for testing.</div>'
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
    if(d.prov){await api('/api/admin/settings',{method:'POST',body:{provider:d.prov}});toast('Provider: '+cap(d.prov))}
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

CSP = ("default-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
       "font-src https://fonts.gstatic.com; script-src 'self' 'unsafe-inline'; img-src 'self' data:; "
       "connect-src 'self'; frame-ancestors 'none'; base-uri 'self'")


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
    models = [{"id": r["id"], "label": r["label"], "desc": r["descr"], "level": r["sort"],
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
        rows = c.execute("SELECT role,content FROM messages WHERE chat_id=? ORDER BY id", (cid,)).fetchall()
        return [dict(r) for r in rows]


@app.delete("/api/chats/{cid}")
def delete_chat(cid: int, u=Depends(current_user)):
    with db() as c:
        c.execute("DELETE FROM chats WHERE id=? AND user_id=?", (cid, u["id"]))
    return {"ok": True}


class SendIn(BaseModel):
    content: str = Field(min_length=1, max_length=MAX_MSG_CHARS)
    model: str = Field(max_length=40)


def _line(o) -> bytes:
    return (json.dumps(o, ensure_ascii=False) + "\n").encode()


def settle(uid, cid, tier, out, usage, est_in, pin, pout, markup):
    """Charge the user and save the assistant reply. Returns (cost, total_balance)."""
    ti, to = usage if usage else (est_in, len(out) // 4 + 1)
    cost = (ti * pin + to * pout) / 1_000_000 * markup
    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        r = c.execute("SELECT daily_balance,paid_balance FROM users WHERE id=?", (uid,)).fetchone()
        d, p = r["daily_balance"], r["paid_balance"]
        use = min(d, cost)
        d -= use
        p = max(0.0, p - (cost - use))
        c.execute("UPDATE users SET daily_balance=?, paid_balance=? WHERE id=?", (d, p, uid))
        if out:
            c.execute("INSERT INTO messages(chat_id,user_id,role,content,model,tokens_in,tokens_out,cost,day,created) "
                      "VALUES(?,?,?,?,?,?,?,?,?,?)",
                      (cid, uid, "assistant", out, tier, ti, to, cost, today(), int(time.time())))
            c.execute("UPDATE chats SET updated=? WHERE id=?", (int(time.time()), cid))
        c.execute("COMMIT")
    return cost, d + p


@app.post("/api/chats/{cid}/send")
async def send(cid: int, b: SendIn, u=Depends(current_user)):
    if not limiter.hit(f"m:{u['id']}", 20, 60):
        raise HTTPException(429, "You’re sending messages too fast. Wait a moment.")
    with db() as c:
        chat = c.execute("SELECT * FROM chats WHERE id=? AND user_id=?", (cid, u["id"])).fetchone()
        if not chat:
            raise HTTPException(404, "Chat not found")
        m = c.execute("SELECT * FROM models WHERE id=? AND enabled=1", (b.model,)).fetchone()
        if not m:
            raise HTTPException(400, "That model isn’t available")
        if m["paid_only"] and u["plan"] == "free" and not u["is_admin"]:
            raise HTTPException(403, "This model is for Pro plans. Contact the admin to upgrade.")
        if u["daily_balance"] + u["paid_balance"] <= 0.000001:
            raise HTTPException(402, "You’re out of credit for today. It resets at midnight UTC, or contact "
                                     f"{get_setting(c, 'contact')} to buy a plan.")
        cap = float(get_setting(c, "daily_cap"))
        spent = c.execute("SELECT COALESCE(SUM(cost),0) s FROM messages WHERE day=?", (today(),)).fetchone()["s"]
        if cap > 0 and spent >= cap:
            raise HTTPException(503, "Nirnay AI has reached its daily limit. Please try again tomorrow.")
        provider = get_setting(c, "provider")
        key = ""
        if provider != "mock":
            blob = get_setting(c, "key_" + provider)
            if not blob:
                raise HTTPException(503, "The service isn’t set up yet. Please contact the admin.")
            try:
                key = dec(blob)
            except InvalidToken:
                raise HTTPException(503, "The saved API key can’t be read. The admin must save it again.")
        markup = float(get_setting(c, "markup"))
        rows = c.execute("SELECT role,content FROM messages WHERE chat_id=? ORDER BY id DESC LIMIT ?",
                         (cid, HISTORY_MSGS)).fetchall()[::-1]
        hist = [{"role": r["role"], "content": r["content"]} for r in rows]
        while hist and hist[0]["role"] != "user":
            hist.pop(0)
        hist.append({"role": "user", "content": b.content})
        now = int(time.time())
        c.execute("INSERT INTO messages(chat_id,user_id,role,content,day,created) VALUES(?,?,?,?,?,?)",
                  (cid, u["id"], "user", b.content, today(), now))
        title = chat["title"]
        if title == "New chat":
            title = " ".join(b.content.split())[:40]
        c.execute("UPDATE chats SET title=?, updated=? WHERE id=?", (title, now, cid))
        pin, pout, tier = m["in_price"], m["out_price"], m["id"]
    est_in = sum(len(x["content"]) for x in hist) // 4 + 1
    uid = u["id"]

    async def gen():
        text, usage, err = [], None, ""
        try:
            async for ev in ai_stream(provider, tier, key, hist):
                if ev[0] == "text":
                    text.append(ev[1])
                    yield _line({"t": ev[1]})
                else:
                    usage = ev[1]
        except ProviderError as e:
            err = str(e)
        except Exception:
            err = "Something went wrong. Please try again."
        finally:
            out = "".join(text)
            if out or usage:
                cost, bal = settle(uid, cid, tier, out, usage, est_in, pin, pout, markup)
            else:
                cost, bal = 0.0, None
        if err:
            yield _line({"error": err})
        yield _line({"done": True, "cost": cost, "balance": bal})

    return StreamingResponse(gen(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------- admin ----------
@app.get("/api/admin/overview")
def overview(a=Depends(admin_user)):
    with db() as c:
        t = today()
        one = lambda q, *p: c.execute(q, p).fetchone()[0]
        return {
            "users": one("SELECT COUNT(*) FROM users"),
            "active": one("SELECT COUNT(DISTINCT user_id) FROM messages WHERE day=?", t),
            "spent": round(one("SELECT COALESCE(SUM(cost),0) FROM messages WHERE day=?", t), 4),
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
    if b.provider is not None and b.provider not in ("mock", "gemini", "claude"):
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
