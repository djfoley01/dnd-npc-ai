import asyncio
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import wave
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import requests

# websockets 14+ rejects connections that reuse HTTP keep-alive sockets for the
# WebSocket upgrade (the browser retries instantly and succeeds). Demote those
# log entries from INFO to DEBUG so they don't clutter production output.
class _WsRejectFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if "connection rejected" in record.getMessage():
            record.levelno = logging.DEBUG
            record.levelname = "DEBUG"
        return True

logging.getLogger("uvicorn.error").addFilter(_WsRejectFilter())

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from pipeline import (
    MEMORY_DB, MODEL, NPC_PROFILES_DIR, OLLAMA_URL, PLAYBACK_LEAD_SILENCE_MS, VOICES_DIR,
    _prepend_silence,
)
from pipeline_service import PipelineService

_HERE = Path(__file__).parent

active_connections: set[WebSocket] = set()
pipeline_service = PipelineService()
_recent_events: list[dict] = []
_RECENT_EVENT_LIMIT = 60


# ─── DB helpers ────────────────────────────────────────────────────────────────

def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(MEMORY_DB)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.row_factory = sqlite3.Row
    return conn


def ensure_tables(conn: sqlite3.Connection):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            npc_name TEXT, role TEXT, content TEXT, timestamp TEXT, campaign_slug TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS campaign_settings (
            key TEXT PRIMARY KEY, value TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS campaigns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            slug TEXT UNIQUE NOT NULL,
            context TEXT DEFAULT ''
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS world_entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            campaign_id INTEGER,
            category TEXT, name TEXT, description TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS npc_summaries (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            npc_name          TEXT,
            campaign_slug     TEXT,
            summary           TEXT,
            covers_through_id INTEGER,
            created_at        TEXT
        )
    """)
    # Add columns that may be missing when upgrading from older schemas
    # Must run BEFORE the index below, since the index references campaign_slug
    for table, col, definition in [
        ("world_entries", "campaign_id", "INTEGER"),
        ("messages", "campaign_slug", "TEXT"),
    ]:
        cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]
        if col not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {definition}")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_messages_npc ON messages(npc_name, campaign_slug, id)"
    )
    conn.commit()


def _migrate(conn: sqlite3.Connection):
    """One-time and ongoing migration tasks run at startup."""
    # Seed Default Campaign if none exist
    count = conn.execute("SELECT COUNT(*) FROM campaigns").fetchone()[0]
    if count == 0:
        row = conn.execute("SELECT value FROM campaign_settings WHERE key='context'").fetchone()
        context = row[0] if row else ""
        conn.execute(
            "INSERT INTO campaigns (name, slug, context) VALUES ('Default Campaign', 'default_campaign', ?)",
            (context,),
        )
        campaign_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute(
            "INSERT OR REPLACE INTO campaign_settings (key, value) VALUES ('active_campaign', 'default_campaign')"
        )
        conn.execute("UPDATE world_entries SET campaign_id=? WHERE campaign_id IS NULL", (campaign_id,))

    # Move any root-level NPC JSON files into the active campaign's folder
    root_npcs = list(NPC_PROFILES_DIR.glob("*.json"))
    if root_npcs:
        active_row = conn.execute(
            "SELECT value FROM campaign_settings WHERE key='active_campaign'"
        ).fetchone()
        target_slug = active_row[0] if active_row and active_row[0] else "default_campaign"
        target_dir = NPC_PROFILES_DIR / target_slug
        target_dir.mkdir(parents=True, exist_ok=True)
        for npc_file in root_npcs:
            dest = target_dir / npc_file.name
            if not dest.exists():
                npc_file.rename(dest)
            else:
                npc_file.unlink()

    # Backfill campaign_slug on messages missing it
    active_row = conn.execute(
        "SELECT value FROM campaign_settings WHERE key='active_campaign'"
    ).fetchone()
    if active_row and active_row[0]:
        conn.execute(
            "UPDATE messages SET campaign_slug=? WHERE campaign_slug IS NULL",
            (active_row[0],),
        )

    # Migrate messages keyed by NPC display name → slug.
    # Scans NPC files to find matching display names and updates npc_name to the slug.
    for camp in conn.execute("SELECT slug FROM campaigns").fetchall():
        camp_slug = camp[0]
        npc_dir = NPC_PROFILES_DIR / camp_slug
        if not npc_dir.exists():
            continue
        for npc_file in npc_dir.glob("*.json"):
            try:
                with open(npc_file) as f:
                    npc_data = json.load(f)
                display_name = npc_data.get("name", "")
                file_slug = npc_file.stem
                if display_name and display_name != file_slug:
                    conn.execute(
                        "UPDATE messages SET npc_name=? WHERE npc_name=? AND campaign_slug=?",
                        (file_slug, display_name, camp_slug),
                    )
            except Exception:
                continue

    conn.commit()


def _slug_unique(conn: sqlite3.Connection, base: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", base.lower()).strip("_") or "campaign"
    candidate, n = slug, 2
    while conn.execute("SELECT 1 FROM campaigns WHERE slug=?", (candidate,)).fetchone():
        candidate = f"{slug}_{n}"
        n += 1
    return candidate


def _safe_npc_slug(raw: str) -> str:
    """Sanitize a string into a safe NPC slug (alphanumeric + underscore only)."""
    return re.sub(r"[^a-z0-9_]", "_", raw.lower()).strip("_") or "npc"


def _resolve_npc_path(campaign_slug: str, npc_slug: str) -> Path:
    """Resolve an NPC path and raise 400 if it escapes the campaign directory.
    Both slugs are sanitized inside this function."""
    safe_camp = re.sub(r"[^a-z0-9_]", "_", campaign_slug.lower()).strip("_") or "campaign"
    safe_slug = _safe_npc_slug(npc_slug)
    base = (NPC_PROFILES_DIR / safe_camp).resolve()
    path = (base / f"{safe_slug}.json").resolve()
    if not str(path).startswith(str(base) + os.sep):
        raise HTTPException(400, "Invalid NPC identifier")
    return path


def t(request: Request, name: str, context: dict | None = None):
    ctx = context or {}
    if "voices_empty" not in ctx:
        ctx["voices_empty"] = not any(VOICES_DIR.glob("*.onnx"))
    return templates.TemplateResponse(request, name, ctx)


def _active_campaign(conn: sqlite3.Connection) -> sqlite3.Row | None:
    row = conn.execute("SELECT value FROM campaign_settings WHERE key='active_campaign'").fetchone()
    if not row or not row[0]:
        return None
    return conn.execute("SELECT * FROM campaigns WHERE slug=?", (row[0],)).fetchone()


def _controls_ctx(conn: sqlite3.Connection | None = None) -> dict:
    close = conn is None
    if close:
        conn = get_db()
    try:
        active = _active_campaign(conn)
        npcs = []
        if active:
            npc_dir = NPC_PROFILES_DIR / active["slug"]
            if npc_dir.exists():
                for p in sorted(npc_dir.glob("*.json")):
                    try:
                        with open(p) as f:
                            data = json.load(f)
                        npcs.append({"slug": p.stem, "name": data.get("name", p.stem)})
                    except Exception:
                        npcs.append({"slug": p.stem, "name": p.stem})
    finally:
        if close:
            conn.close()
    return {
        "npcs": npcs,
        "npc_names": [n["slug"] for n in npcs],
        "is_running": pipeline_service.is_running,
        "active_npc": pipeline_service.active_npc,
        "active_npc_slug": pipeline_service.active_npc_slug,
        "ptt_mode": pipeline_service.ptt_mode,
        "mood": pipeline_service.mood,
        "active_campaign_name": active["name"] if active else None,
        "active_campaign_slug": active["slug"] if active else None,
    }


def _npc_dir(campaign_slug: str) -> Path:
    d = NPC_PROFILES_DIR / campaign_slug
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ok(msg: str) -> HTMLResponse:
    return HTMLResponse(f'<span class="saved-badge">{msg}</span>')


def _err(msg: str) -> HTMLResponse:
    return HTMLResponse(f'<span class="save-error">{msg}</span>')


# ─── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    MEMORY_DB.parent.mkdir(parents=True, exist_ok=True)
    NPC_PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    conn = get_db()
    ensure_tables(conn)
    _migrate(conn)
    rows = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM campaign_settings").fetchall()}
    if "streaming_tts" in rows:
        pipeline_service.set_streaming(rows["streaming_tts"] == "1")
    if "ollama_url" in rows or "model" in rows:
        pipeline_service.set_api(rows.get("ollama_url", OLLAMA_URL), rows.get("model", MODEL))
    if "memory_limit" in rows or "history_window" in rows or "auto_summarize" in rows:
        pipeline_service.set_memory(
            int(rows.get("memory_limit", "40")),
            int(rows.get("history_window", "20")),
            rows.get("auto_summarize", "1") == "1",
        )
    if "silence_threshold" in rows:
        try:
            pipeline_service.set_silence_threshold(float(rows["silence_threshold"]))
        except ValueError:
            pass
    if "lead_silence_ms" in rows:
        try:
            pipeline_service.set_lead_silence(int(rows["lead_silence_ms"]))
        except ValueError:
            pass
    if "provider" in rows:
        provider = rows.get("provider", "ollama")
        api_key = rows.get("gemini_api_key", "")
        # Don't activate Gemini at startup if the key was never saved
        if provider == "gemini" and not api_key:
            provider = "ollama"
        pipeline_service.set_provider(
            provider,
            api_key if api_key else None,
            rows.get("gemini_model") or None,
        )
    conn.close()
    broadcast_task = asyncio.create_task(_broadcast_events())
    whisper_task = asyncio.create_task(asyncio.to_thread(pipeline_service.preload_whisper))
    yield
    pipeline_service.stop()
    broadcast_task.cancel()
    # Don't cancel whisper_task — asyncio.to_thread can't interrupt a running OS thread.
    # Cancelling the Future while the thread holds ctranslate2 semaphores causes the
    # "leaked semaphore" warning at shutdown. Let it finish naturally instead.
    await asyncio.gather(broadcast_task, return_exceptions=True)
    try:
        await asyncio.wait_for(whisper_task, timeout=5.0)
    except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
        pass


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(_HERE / "static")), name="static")
templates = Jinja2Templates(directory=str(_HERE / "templates"))


async def _broadcast_events():
    while True:
        await asyncio.sleep(0.1)
        # Always drain to prevent unbounded queue growth, even with no clients
        events = pipeline_service.get_events()
        if events:
            _recent_events.extend(events)
            del _recent_events[:-_RECENT_EVENT_LIMIT]
        if not events or not active_connections:
            continue
        dead = set()
        for event in events:
            payload = json.dumps(event)
            for ws in list(active_connections):
                if ws in dead:
                    continue
                try:
                    await ws.send_text(payload)
                except Exception:
                    dead.add(ws)
        active_connections.difference_update(dead)


# ─── WebSocket ─────────────────────────────────────────────────────────────────

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    active_connections.add(ws)
    try:
        await ws.send_text(json.dumps({
            "type": "init",
            "is_running": pipeline_service.is_running,
            "active_npc": pipeline_service.active_npc,
        }))
        # Replay recent events so a reconnecting client catches up on the transcript
        for event in list(_recent_events):
            try:
                await ws.send_text(json.dumps(event))
            except Exception:
                active_connections.discard(ws)
                return
        while True:
            await ws.receive_text()
    except Exception:
        pass
    finally:
        active_connections.discard(ws)


# ─── Pages ─────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def session_page(request: Request):
    return t(request, "session.html", _controls_ctx())


@app.get("/npcs", response_class=HTMLResponse)
async def npcs_page(request: Request):
    conn = get_db()
    active = _active_campaign(conn)
    other_campaigns = []
    if active:
        npcs = []
        npc_dir = NPC_PROFILES_DIR / active["slug"]
        if npc_dir.exists():
            for path in sorted(npc_dir.glob("*.json")):
                try:
                    with open(path) as f:
                        npc = json.load(f)
                    npc["_slug"] = path.stem
                    npcs.append(npc)
                except Exception:
                    continue
        other_campaigns = [
            dict(c) for c in conn.execute(
                "SELECT name, slug FROM campaigns WHERE slug != ? ORDER BY name", (active["slug"],)
            ).fetchall()
        ]
    else:
        npcs = []
    voices = [p.stem for p in sorted(VOICES_DIR.glob("*.onnx"))]
    conn.close()
    return t(request, "npcs.html", {
        "npcs": npcs,
        "voices": voices,
        "active_campaign": dict(active) if active else None,
        "other_campaigns": other_campaigns,
    })


@app.get("/settings", response_class=HTMLResponse)
async def settings_page(request: Request):
    conn = get_db()
    rows = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM campaign_settings").fetchall()}
    conn.close()
    return t(request, "settings.html", {
        "ollama_url": rows.get("ollama_url", OLLAMA_URL),
        "model": rows.get("model", MODEL),
        "streaming_tts": rows.get("streaming_tts", "0") == "1",
        "auto_summarize": rows.get("auto_summarize", "1") == "1",
        "memory_limit": int(rows.get("memory_limit", "40")),
        "history_window": int(rows.get("history_window", "20")),
        "silence_threshold": float(rows.get("silence_threshold", "0.02")),
        "lead_silence_ms": int(rows.get("lead_silence_ms", str(PLAYBACK_LEAD_SILENCE_MS))),
        "provider": rows.get("provider", "ollama"),
        "gemini_key_set": bool(rows.get("gemini_api_key", "")),
        "gemini_model": rows.get("gemini_model", "gemini-2.0-flash"),
    })


@app.get("/faq", response_class=HTMLResponse)
async def faq_page(request: Request):
    return t(request, "faq.html")


@app.get("/campaign")
async def campaign_redirect():
    return RedirectResponse("/campaigns", status_code=301)


@app.get("/campaigns", response_class=HTMLResponse)
async def campaigns_page(request: Request):
    conn = get_db()
    active = _active_campaign(conn)
    active_slug = active["slug"] if active else None
    campaigns = []
    for c in conn.execute("SELECT * FROM campaigns ORDER BY name").fetchall():
        c = dict(c)
        c["world_count"] = conn.execute(
            "SELECT COUNT(*) FROM world_entries WHERE campaign_id=?", (c["id"],)
        ).fetchone()[0]
        npc_dir = NPC_PROFILES_DIR / c["slug"]
        c["npc_count"] = sum(1 for _ in npc_dir.glob("*.json")) if npc_dir.exists() else 0
        campaigns.append(c)
    conn.close()
    return t(request, "campaigns.html", {"campaigns": campaigns, "active_slug": active_slug})


@app.get("/campaigns/{slug}", response_class=HTMLResponse)
async def campaign_detail_page(request: Request, slug: str):
    conn = get_db()
    campaign = conn.execute("SELECT * FROM campaigns WHERE slug=?", (slug,)).fetchone()
    if not campaign:
        raise HTTPException(404)
    active = _active_campaign(conn)
    world_entries = [dict(r) for r in conn.execute(
        "SELECT * FROM world_entries WHERE campaign_id=? ORDER BY category, name",
        (campaign["id"],),
    ).fetchall()]
    conn.close()
    return t(request, "campaign.html", {
        "campaign": dict(campaign),
        "is_active": (active["slug"] if active else None) == slug,
        "world_entries": world_entries,
    })


# ─── NPC CRUD ──────────────────────────────────────────────────────────────────

@app.get("/npcs/new", response_class=HTMLResponse)
async def npc_new_form(request: Request):
    voices = [p.stem for p in sorted(VOICES_DIR.glob("*.onnx"))]
    return t(request, "partials/npc_form.html", {"npc": None, "voices": voices})


@app.get("/npcs/{slug}/edit", response_class=HTMLResponse)
async def npc_edit_form(request: Request, slug: str):
    conn = get_db()
    active = _active_campaign(conn)
    conn.close()
    if not active:
        raise HTTPException(400, "No active campaign")
    path = _resolve_npc_path(active["slug"], _safe_npc_slug(slug))
    if not path.exists():
        raise HTTPException(404)
    with open(path) as f:
        npc = json.load(f)
    npc["_slug"] = path.stem
    voices = [p.stem for p in sorted(VOICES_DIR.glob("*.onnx"))]
    return t(request, "partials/npc_form.html", {"npc": npc, "voices": voices})


@app.get("/npcs/{slug}/card", response_class=HTMLResponse)
async def npc_card_partial(request: Request, slug: str):
    conn = get_db()
    active = _active_campaign(conn)
    other_campaigns = [
        dict(c) for c in conn.execute(
            "SELECT name, slug FROM campaigns WHERE slug != ? ORDER BY name", (active["slug"],)
        ).fetchall()
    ] if active else []
    conn.close()
    if not active:
        raise HTTPException(400, "No active campaign")
    safe_slug = _safe_npc_slug(slug)
    path = _resolve_npc_path(active["slug"], safe_slug)
    if not path.exists():
        raise HTTPException(404)
    with open(path) as f:
        npc = json.load(f)
    npc["_slug"] = path.stem
    voices = [p.stem for p in sorted(VOICES_DIR.glob("*.onnx"))]
    return t(request, "partials/npc_card.html", {"npc": npc, "voices": voices, "other_campaigns": other_campaigns})


def _npc_from_form(form) -> tuple[dict, str]:
    """Parse and validate NPC form data. Returns (npc_dict, slug)."""
    name = str(form.get("name", "")).strip()
    voice = str(form.get("voice", "")).strip()
    greeting = str(form.get("greeting", "")).strip()
    system_prompt = str(form.get("system_prompt", "")).strip()
    speaker_raw = str(form.get("speaker", "")).strip()

    if not name:
        raise ValueError("Name is required")
    if not voice:
        raise ValueError("Voice is required")
    available_voices = {p.stem for p in VOICES_DIR.glob("*.onnx")}
    if voice not in available_voices:
        raise ValueError(f"Unknown voice: {voice!r}")
    if not greeting:
        raise ValueError("Greeting is required")
    if not system_prompt:
        raise ValueError("System prompt is required")

    npc: dict = {
        "name": name,
        "voice": f"voices/{voice}.onnx",
        "greeting": greeting,
        "system_prompt": system_prompt,
    }
    if speaker_raw:
        try:
            npc["speaker"] = int(speaker_raw)
        except ValueError:
            raise ValueError(f"Speaker must be a number, got: {speaker_raw!r}")

    slug = _safe_npc_slug(name)
    return npc, slug


@app.post("/api/npcs")
async def create_npc(request: Request):
    conn = get_db()
    active = _active_campaign(conn)
    conn.close()
    if not active:
        raise HTTPException(400, "No active campaign — set one first")
    form = await request.form()
    try:
        npc, slug = _npc_from_form(form)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    with open(_npc_dir(active["slug"]) / f"{slug}.json", "w") as f:
        json.dump(npc, f, indent=2)
    return RedirectResponse("/npcs", status_code=303)


@app.put("/api/npcs/{slug}", response_class=HTMLResponse)
async def update_npc(request: Request, slug: str):
    conn = get_db()
    active = _active_campaign(conn)
    conn.close()
    if not active:
        raise HTTPException(400, "No active campaign")
    other_campaigns = []
    conn2 = get_db()
    other_campaigns = [
        dict(c) for c in conn2.execute(
            "SELECT name, slug FROM campaigns WHERE slug != ? ORDER BY name", (active["slug"],)
        ).fetchall()
    ]
    conn2.close()
    safe_slug = _safe_npc_slug(slug)
    path = _resolve_npc_path(active["slug"], safe_slug)
    if not path.exists():
        raise HTTPException(404)
    form = await request.form()
    try:
        npc, _ = _npc_from_form(form)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    with open(path, "w") as f:
        json.dump(npc, f, indent=2)
    npc["_slug"] = safe_slug
    voices = [p.stem for p in sorted(VOICES_DIR.glob("*.onnx"))]
    return t(request, "partials/npc_card.html", {"npc": npc, "voices": voices, "other_campaigns": other_campaigns})


@app.delete("/api/npcs/{slug}")
async def delete_npc(slug: str):
    conn = get_db()
    active = _active_campaign(conn)
    if not active:
        conn.close()
        raise HTTPException(400, "No active campaign")
    safe_slug = _safe_npc_slug(slug)
    path = _resolve_npc_path(active["slug"], safe_slug)
    # DB commit first so history is always cleaned up even if file removal fails
    conn.execute(
        "DELETE FROM messages WHERE npc_name=? AND campaign_slug=?",
        (safe_slug, active["slug"]),
    )
    conn.execute(
        "DELETE FROM npc_summaries WHERE npc_name=? AND campaign_slug=?",
        (safe_slug, active["slug"]),
    )
    conn.commit()
    conn.close()
    if path.exists():
        path.unlink()
    return Response(status_code=200)


@app.post("/api/npcs/{slug}/copy", response_class=HTMLResponse)
async def copy_npc(request: Request, slug: str):
    form = await request.form()
    target_slug = str(form.get("campaign_slug", "")).strip()
    if not target_slug:
        return _err("No target campaign")
    conn = get_db()
    active = _active_campaign(conn)
    target_exists = conn.execute("SELECT 1 FROM campaigns WHERE slug=?", (target_slug,)).fetchone()
    conn.close()
    if not active or not target_exists:
        return _err("Invalid campaign")
    safe_slug = _safe_npc_slug(slug)
    src = _resolve_npc_path(active["slug"], safe_slug)
    if not src.exists():
        raise HTTPException(404)
    dest = _npc_dir(target_slug) / f"{safe_slug}.json"
    shutil.copy2(src, dest)
    return _ok("Copied")


@app.get("/api/voices/{stem}/info")
async def voice_info(stem: str):
    safe_stem = re.sub(r"[^a-zA-Z0-9_\-]", "", stem)
    json_path = (VOICES_DIR / f"{safe_stem}.onnx.json").resolve()
    if not str(json_path).startswith(str(VOICES_DIR.resolve()) + os.sep):
        raise HTTPException(400, "Invalid voice")
    if not json_path.exists():
        raise HTTPException(404, "Voice config not found")
    with open(json_path) as f:
        config = json.load(f)
    num_speakers = config.get("num_speakers", 1)
    speaker_id_map = config.get("speaker_id_map", {})
    if speaker_id_map:
        speakers = [
            {"id": v, "name": k}
            for k, v in sorted(speaker_id_map.items(), key=lambda x: x[1])
        ]
    elif num_speakers > 1:
        speakers = [{"id": i, "name": f"Speaker {i}"} for i in range(num_speakers)]
    else:
        speakers = []
    return {"num_speakers": num_speakers, "speakers": speakers}


@app.post("/api/npc/preview")
async def preview_voice(request: Request):
    data = await request.json()
    voice_stem = str(data.get("voice", "")).strip()
    text = data.get("text", "Greetings, traveller. What brings you here?")
    speaker = data.get("speaker")

    # Prevent path traversal: resolve and verify the path stays under VOICES_DIR
    voice_path = (VOICES_DIR / f"{voice_stem}.onnx").resolve()
    voices_root = VOICES_DIR.resolve()
    if not str(voice_path).startswith(str(voices_root) + os.sep):
        raise HTTPException(400, "Invalid voice")
    if not voice_path.exists():
        raise HTTPException(404, "Voice model not found")

    loop = asyncio.get_event_loop()
    wav_bytes = await loop.run_in_executor(None, _generate_wav, text, str(voice_path), speaker)
    if wav_bytes is None:
        raise HTTPException(500, "TTS generation failed")
    return Response(content=wav_bytes, media_type="audio/wav")


def _generate_wav(text: str, voice_model: str, speaker=None, lead_silence_ms: int | None = None) -> bytes | None:
    silence_ms = lead_silence_ms if lead_silence_ms is not None else pipeline_service.lead_silence_ms
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp_path = f.name
    try:
        cmd = [sys.executable, "-m", "piper", "--model", voice_model, "--output_file", tmp_path]
        if speaker is not None:
            cmd += ["--speaker", str(speaker)]
        try:
            result = subprocess.run(cmd, input=text.encode(), capture_output=True, timeout=30)
        except subprocess.TimeoutExpired:
            return None
        if result.returncode != 0:
            return None
        _prepend_silence(tmp_path, silence_ms)
        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ─── Campaign CRUD ─────────────────────────────────────────────────────────────

@app.post("/api/campaigns")
async def create_campaign(request: Request):
    form = await request.form()
    name = str(form.get("name", "")).strip()
    if not name:
        raise HTTPException(400, "Name is required")
    conn = get_db()
    slug = _slug_unique(conn, name)
    conn.execute("INSERT INTO campaigns (name, slug, context) VALUES (?, ?, '')", (name, slug))
    if _active_campaign(conn) is None:
        conn.execute(
            "INSERT OR REPLACE INTO campaign_settings (key, value) VALUES ('active_campaign', ?)", (slug,)
        )
    conn.commit()
    conn.close()
    return RedirectResponse(f"/campaigns/{slug}", status_code=303)


@app.delete("/api/campaigns/{slug}")
async def delete_campaign(slug: str):
    conn = get_db()
    campaign = conn.execute("SELECT * FROM campaigns WHERE slug=?", (slug,)).fetchone()
    if not campaign:
        conn.close()
        raise HTTPException(404)
    conn.execute("DELETE FROM world_entries WHERE campaign_id=?", (campaign["id"],))
    conn.execute("DELETE FROM messages WHERE campaign_slug=?", (slug,))
    conn.execute("DELETE FROM npc_summaries WHERE campaign_slug=?", (slug,))
    conn.execute("DELETE FROM campaigns WHERE slug=?", (slug,))
    active_row = conn.execute("SELECT value FROM campaign_settings WHERE key='active_campaign'").fetchone()
    if active_row and active_row[0] == slug:
        next_camp = conn.execute("SELECT slug FROM campaigns LIMIT 1").fetchone()
        conn.execute(
            "INSERT OR REPLACE INTO campaign_settings (key, value) VALUES ('active_campaign', ?)",
            (next_camp[0] if next_camp else "",),
        )
    conn.commit()
    conn.close()
    camp_dir = NPC_PROFILES_DIR / slug
    if camp_dir.exists():
        shutil.rmtree(camp_dir)
    return Response(status_code=200)


@app.post("/api/campaigns/{slug}/activate")
async def activate_campaign(slug: str):
    conn = get_db()
    if not conn.execute("SELECT 1 FROM campaigns WHERE slug=?", (slug,)).fetchone():
        raise HTTPException(404)
    conn.execute(
        "INSERT OR REPLACE INTO campaign_settings (key, value) VALUES ('active_campaign', ?)", (slug,)
    )
    conn.commit()
    conn.close()
    return Response(status_code=200, headers={"HX-Refresh": "true"})


@app.post("/api/campaigns/{slug}/rename", response_class=HTMLResponse)
async def rename_campaign(request: Request, slug: str):
    form = await request.form()
    name = str(form.get("name", "")).strip()
    if not name:
        return _err("Name is required")
    conn = get_db()
    conn.execute("UPDATE campaigns SET name=? WHERE slug=?", (name, slug))
    conn.commit()
    conn.close()
    return _ok("Saved")


@app.post("/api/campaigns/{slug}/context", response_class=HTMLResponse)
async def save_campaign_context(request: Request, slug: str):
    form = await request.form()
    context = str(form.get("context", ""))
    conn = get_db()
    conn.execute("UPDATE campaigns SET context=? WHERE slug=?", (context, slug))
    conn.commit()
    conn.close()
    return _ok("Saved")


@app.post("/api/campaigns/{slug}/world", response_class=HTMLResponse)
async def add_world_entry(request: Request, slug: str):
    form = await request.form()
    category = str(form.get("category", ""))
    name = str(form.get("name", "")).strip()
    description = str(form.get("description", "")).strip()
    if not name or not description:
        raise HTTPException(400, "Name and description are required")
    conn = get_db()
    campaign = conn.execute("SELECT * FROM campaigns WHERE slug=?", (slug,)).fetchone()
    if not campaign:
        raise HTTPException(404)
    cur = conn.execute(
        "INSERT INTO world_entries (campaign_id, category, name, description) VALUES (?, ?, ?, ?)",
        (campaign["id"], category, name, description),
    )
    entry = {
        "id": cur.lastrowid, "campaign_id": campaign["id"],
        "category": category, "name": name, "description": description,
    }
    conn.commit()
    conn.close()
    return t(request, "partials/world_entry_row.html", {"entry": entry})


@app.delete("/api/campaign/world/{entry_id}")
async def delete_world_entry(entry_id: int):
    conn = get_db()
    conn.execute("DELETE FROM world_entries WHERE id=?", (entry_id,))
    conn.commit()
    conn.close()
    return Response(status_code=200)


# ─── Settings API ──────────────────────────────────────────────────────────────

@app.post("/api/settings/api", response_class=HTMLResponse)
async def save_api_settings(request: Request):
    form = await request.form()
    ollama_url = str(form.get("ollama_url", "")).strip().rstrip("/")
    model = str(form.get("model", "")).strip()
    if not ollama_url or not model:
        return _err("URL and model are required")
    conn = get_db()
    conn.execute("INSERT OR REPLACE INTO campaign_settings (key, value) VALUES ('ollama_url', ?)", (ollama_url,))
    conn.execute("INSERT OR REPLACE INTO campaign_settings (key, value) VALUES ('model', ?)", (model,))
    conn.execute("INSERT OR REPLACE INTO campaign_settings (key, value) VALUES ('provider', 'ollama')")
    conn.commit()
    conn.close()
    pipeline_service.set_api(ollama_url, model)
    pipeline_service.set_provider("ollama")  # switches provider without touching Gemini creds
    return _ok("Saved")


@app.post("/api/settings/gemini", response_class=HTMLResponse)
async def save_gemini_settings(request: Request):
    form = await request.form()
    new_key = str(form.get("gemini_api_key", "")).strip()
    gemini_model = str(form.get("gemini_model", "gemini-2.0-flash")).strip() or "gemini-2.0-flash"
    conn = get_db()
    # Keep the existing stored key if the user left the field blank
    if not new_key:
        row = conn.execute(
            "SELECT value FROM campaign_settings WHERE key='gemini_api_key'"
        ).fetchone()
        new_key = row[0] if row else ""
    if not new_key:
        conn.close()
        return _err("API key is required")
    conn.execute("INSERT OR REPLACE INTO campaign_settings (key, value) VALUES ('provider', 'gemini')")
    conn.execute("INSERT OR REPLACE INTO campaign_settings (key, value) VALUES ('gemini_api_key', ?)", (new_key,))
    conn.execute("INSERT OR REPLACE INTO campaign_settings (key, value) VALUES ('gemini_model', ?)", (gemini_model,))
    conn.commit()
    conn.close()
    pipeline_service.set_provider("gemini", new_key, gemini_model)
    return _ok("Saved")


@app.post("/api/settings/test")
async def test_connection(request: Request):
    from urllib.parse import urlparse
    data = await request.json()
    provider = str(data.get("provider", "ollama"))
    if provider not in ("ollama", "gemini"):
        return {"ok": False, "message": "Unknown provider"}

    if provider == "gemini":
        api_key = str(data.get("api_key", "")).strip()
        # Fall back to stored key so Test works even before the user re-enters the key
        if not api_key:
            conn = get_db()
            row = conn.execute(
                "SELECT value FROM campaign_settings WHERE key='gemini_api_key'"
            ).fetchone()
            conn.close()
            api_key = row[0] if row else ""
        if not api_key:
            return {"ok": False, "message": "No API key configured — save one first"}
        try:
            resp = await asyncio.to_thread(
                lambda: requests.get(
                    "https://generativelanguage.googleapis.com/v1beta/openai/models",
                    headers={"Authorization": f"Bearer {api_key}"},
                    timeout=8,
                )
            )
            resp.raise_for_status()
            model_count = len(resp.json().get("data", []))
            return {"ok": True, "message": f"Connected to Gemini — {model_count} model(s) available"}
        except requests.HTTPError as exc:
            return {"ok": False, "message": f"Gemini returned {exc.response.status_code} — check your API key"}
        except Exception:
            return {"ok": False, "message": "Could not reach Gemini — check your network connection"}
    else:
        raw_url = str(data.get("url", "")).strip().rstrip("/") or pipeline_service.ollama_url
        parsed = urlparse(raw_url)
        if parsed.scheme not in ("http", "https"):
            return {"ok": False, "message": "URL must use http or https"}
        # Reconstruct base URL (scheme + host + port only) to avoid double-path if
        # the user pastes a full URL like http://host:11434/api/tags
        base_url = f"{parsed.scheme}://{parsed.netloc}"
        try:
            resp = await asyncio.to_thread(
                lambda: requests.get(f"{base_url}/api/tags", timeout=5)
            )
            resp.raise_for_status()
            model_count = len(resp.json().get("models", []))
            return {"ok": True, "message": f"Connected to Ollama — {model_count} model(s) found"}
        except requests.HTTPError as exc:
            return {"ok": False, "message": f"Ollama returned {exc.response.status_code}"}
        except Exception:
            return {"ok": False, "message": "Could not reach Ollama — check the URL"}


@app.get("/api/ollama/models")
async def fetch_ollama_models():
    try:
        resp = await asyncio.to_thread(
            lambda: requests.get(f"{pipeline_service.ollama_url}/api/tags", timeout=5)
        )
        resp.raise_for_status()
        names = [m["name"] for m in resp.json().get("models", [])]
        return {"models": names}
    except Exception:
        raise HTTPException(502, "Could not reach Ollama — check the URL in Settings")


@app.post("/api/settings/streaming_tts", response_class=HTMLResponse)
async def set_streaming_tts(request: Request):
    form = await request.form()
    enabled = str(form.get("enabled", "0")) == "1"
    conn = get_db()
    conn.execute(
        "INSERT OR REPLACE INTO campaign_settings (key, value) VALUES ('streaming_tts', ?)",
        ("1" if enabled else "0"),
    )
    conn.commit()
    conn.close()
    pipeline_service.set_streaming(enabled)
    return _ok("Saved")


@app.post("/api/settings/lead_silence", response_class=HTMLResponse)
async def save_lead_silence(request: Request):
    form = await request.form()
    try:
        ms = int(form.get("lead_silence_ms", str(PLAYBACK_LEAD_SILENCE_MS)))
        if not (0 <= ms <= 500):
            return _err("Value must be between 0 and 500 ms")
    except (ValueError, TypeError):
        return _err("Invalid value")
    conn = get_db()
    conn.execute(
        "INSERT OR REPLACE INTO campaign_settings (key, value) VALUES ('lead_silence_ms', ?)",
        (str(ms),),
    )
    conn.commit()
    conn.close()
    pipeline_service.set_lead_silence(ms)
    return _ok("Saved")


@app.post("/api/settings/audio", response_class=HTMLResponse)
async def save_audio_settings(request: Request):
    form = await request.form()
    try:
        threshold = float(form.get("silence_threshold", "0.02"))
        if not (0.001 <= threshold <= 0.5):
            return _err("Threshold must be between 0.001 and 0.5")
    except (ValueError, TypeError):
        return _err("Invalid value")
    conn = get_db()
    conn.execute(
        "INSERT OR REPLACE INTO campaign_settings (key, value) VALUES ('silence_threshold', ?)",
        (str(threshold),),
    )
    conn.commit()
    conn.close()
    pipeline_service.set_silence_threshold(threshold)
    return _ok("Saved")


@app.post("/api/settings/memory", response_class=HTMLResponse)
async def save_memory_settings(request: Request):
    form = await request.form()
    auto_summarize = "1" if form.get("auto_summarize") == "1" else "0"
    try:
        memory_limit = max(10, min(200, int(form.get("memory_limit", "40"))))
        history_window = max(4, min(50, int(form.get("history_window", "20"))))
        if history_window >= memory_limit - 1:
            return _err("History window must be at least 2 less than memory limit")
    except (ValueError, TypeError):
        return _err("Invalid values")
    conn = get_db()
    for key, val in [("auto_summarize", auto_summarize),
                     ("memory_limit", str(memory_limit)),
                     ("history_window", str(history_window))]:
        conn.execute("INSERT OR REPLACE INTO campaign_settings (key, value) VALUES (?, ?)", (key, val))
    conn.commit()
    conn.close()
    pipeline_service.set_memory(memory_limit, history_window, auto_summarize == "1")
    return _ok("Saved")


# ─── Reset DB ──────────────────────────────────────────────────────────────────

@app.post("/api/reset-db", response_class=HTMLResponse)
async def reset_db():
    pipeline_service.stop()
    conn = get_db()
    conn.execute("DELETE FROM messages")
    conn.execute("DELETE FROM npc_summaries")
    conn.execute("DELETE FROM world_entries")
    conn.execute("DELETE FROM campaigns")
    conn.execute("DELETE FROM campaign_settings")
    conn.commit()
    conn.close()
    if NPC_PROFILES_DIR.exists():
        shutil.rmtree(NPC_PROFILES_DIR)
    NPC_PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    # Re-seed default campaign
    conn2 = get_db()
    _migrate(conn2)
    conn2.close()
    return _ok("Database reset — please reload the page.")


# ─── Export / Import ───────────────────────────────────────────────────────────

@app.get("/api/export")
async def export_data():
    conn = get_db()
    rows = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM campaign_settings").fetchall()}
    settings = {
        "ollama_url": rows.get("ollama_url", OLLAMA_URL),
        "model": rows.get("model", MODEL),
        "streaming_tts": rows.get("streaming_tts", "0") == "1",
        "active_campaign": rows.get("active_campaign"),
        "provider": rows.get("provider", "ollama"),
        "gemini_model": rows.get("gemini_model", "gemini-2.0-flash"),
        "silence_threshold": float(rows.get("silence_threshold", "0.02")),
        "lead_silence_ms": int(rows.get("lead_silence_ms", str(PLAYBACK_LEAD_SILENCE_MS))),
        "memory_limit": int(rows.get("memory_limit", "40")),
        "history_window": int(rows.get("history_window", "20")),
        "auto_summarize": rows.get("auto_summarize", "1") == "1",
        # gemini_api_key intentionally omitted — never export secrets
    }
    campaigns = []
    for c in conn.execute("SELECT * FROM campaigns ORDER BY name").fetchall():
        c = dict(c)
        entries = [dict(e) for e in conn.execute(
            "SELECT category, name, description FROM world_entries WHERE campaign_id=? ORDER BY category, name",
            (c["id"],),
        ).fetchall()]
        npc_dir = NPC_PROFILES_DIR / c["slug"]
        npcs = []
        if npc_dir.exists():
            for path in sorted(npc_dir.glob("*.json")):
                try:
                    with open(path) as f:
                        npcs.append({"slug": path.stem, **json.load(f)})
                except Exception:
                    continue
        campaigns.append({
            "name": c["name"], "slug": c["slug"], "context": c["context"],
            "world_entries": entries, "npcs": npcs,
        })
    conn.close()
    payload = json.dumps({
        "version": 2,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "settings": settings,
        "campaigns": campaigns,
    }, indent=2)
    return Response(
        content=payload,
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=dnd-npc-backup.json"},
    )


@app.post("/api/import", response_class=HTMLResponse)
async def import_data(file: UploadFile = File(...)):
    MAX_BYTES = 10 * 1024 * 1024  # 10 MB
    content = await file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        return _err("File too large (max 10 MB)")
    try:
        data = json.loads(content)
    except Exception:
        return _err("Invalid JSON file")
    if not isinstance(data, dict):
        return _err("Invalid backup format")
    version = data.get("version", 1)
    if version not in (1, 2):
        return _err("Unsupported export version")
    for c in data.get("campaigns", []):
        if not isinstance(c, dict) or "name" not in c:
            return _err("Malformed campaign data in backup file")
        for npc in c.get("npcs", []):
            if not isinstance(npc, dict) or not npc.get("name"):
                return _err("Malformed NPC data in backup file")

    conn = get_db()
    try:
        if settings := data.get("settings"):
            for key in ("ollama_url", "model", "active_campaign", "provider", "gemini_model"):
                val = settings.get(key)
                if val:
                    conn.execute(
                        "INSERT OR REPLACE INTO campaign_settings (key, value) VALUES (?, ?)", (key, str(val))
                    )
            streaming = settings.get("streaming_tts", False)
            conn.execute(
                "INSERT OR REPLACE INTO campaign_settings (key, value) VALUES ('streaming_tts', ?)",
                ("1" if streaming else "0"),
            )
            auto_summarize = settings.get("auto_summarize", True)
            conn.execute(
                "INSERT OR REPLACE INTO campaign_settings (key, value) VALUES ('auto_summarize', ?)",
                ("1" if auto_summarize else "0"),
            )
            for key, default in [("silence_threshold", "0.02"),
                                  ("lead_silence_ms", str(PLAYBACK_LEAD_SILENCE_MS)),
                                  ("memory_limit", "40"),
                                  ("history_window", "20")]:
                val = settings.get(key)
                if val is not None:
                    conn.execute(
                        "INSERT OR REPLACE INTO campaign_settings (key, value) VALUES (?, ?)",
                        (key, str(val)),
                    )
            pipeline_service.set_api(
                settings.get("ollama_url") or OLLAMA_URL,
                settings.get("model") or MODEL,
            )
            pipeline_service.set_streaming(streaming)
            pipeline_service.set_memory(
                int(settings.get("memory_limit", 40)),
                int(settings.get("history_window", 20)),
                bool(auto_summarize),
            )
            if settings.get("provider"):
                pipeline_service.set_provider(
                    settings["provider"],
                    None,  # never import API keys
                    settings.get("gemini_model") or None,
                )
            if settings.get("silence_threshold") is not None:
                try:
                    pipeline_service.set_silence_threshold(float(settings["silence_threshold"]))
                except (ValueError, TypeError):
                    pass
            if settings.get("lead_silence_ms") is not None:
                try:
                    pipeline_service.set_lead_silence(int(settings["lead_silence_ms"]))
                except (ValueError, TypeError):
                    pass

        campaign_count, npc_count = 0, 0

        if version == 1:
            active = _active_campaign(conn)
            target_slug = active["slug"] if active else "default_campaign"
            npc_dir = _npc_dir(target_slug)
            for npc in data.get("npcs", []):
                npc = dict(npc)
                raw_slug = npc.pop("slug", None) or npc.get("name", "npc")
                slug = _safe_npc_slug(raw_slug)
                with open(npc_dir / f"{slug}.json", "w") as f:
                    json.dump(npc, f, indent=2)
                npc_count += 1

        for c in data.get("campaigns", []):
            camp_slug = _safe_npc_slug(c.get("slug", c.get("name", "campaign")))
            conn.execute(
                "INSERT INTO campaigns (name, slug, context) VALUES (?, ?, ?)"
                " ON CONFLICT(slug) DO UPDATE SET name=excluded.name, context=excluded.context",
                (c["name"], camp_slug, c.get("context", "")),
            )
            cid = conn.execute("SELECT id FROM campaigns WHERE slug=?", (camp_slug,)).fetchone()[0]
            conn.execute("DELETE FROM world_entries WHERE campaign_id=?", (cid,))
            for e in c.get("world_entries", []):
                conn.execute(
                    "INSERT INTO world_entries (campaign_id, category, name, description) VALUES (?, ?, ?, ?)",
                    (cid, e.get("category", "lore"), e["name"], e["description"]),
                )
            if version == 2:
                npc_dir = _npc_dir(camp_slug)
                for npc in c.get("npcs", []):
                    npc = dict(npc)
                    raw_slug = npc.pop("slug", None) or npc.get("name", "npc")
                    slug = _safe_npc_slug(raw_slug)
                    with open(npc_dir / f"{slug}.json", "w") as f:
                        json.dump(npc, f, indent=2)
                    npc_count += 1
            campaign_count += 1

        conn.commit()
        conn.close()
        return _ok(f"Imported {campaign_count} campaign(s) and {npc_count} NPC(s)")
    except Exception as exc:
        conn.close()
        return _err(f"Import failed: {exc}")


# ─── Session API ───────────────────────────────────────────────────────────────

@app.post("/api/session/start", response_class=HTMLResponse)
async def start_session(request: Request, npc_name: str = Form(...)):
    conn = get_db()
    campaign = _active_campaign(conn)
    if not campaign:
        conn.close()
        raise HTTPException(400, "No active campaign")
    safe_slug = _safe_npc_slug(npc_name)
    npc_path = _resolve_npc_path(campaign["slug"], safe_slug)
    if not npc_path.exists():
        conn.close()
        raise HTTPException(404, "NPC not found")
    campaign_context = campaign["context"]
    campaign_slug = campaign["slug"]
    world_entries = [dict(r) for r in conn.execute(
        "SELECT * FROM world_entries WHERE campaign_id=? ORDER BY category, name",
        (campaign["id"],),
    ).fetchall()]
    pipeline_service.start(safe_slug, campaign_context, world_entries, campaign_slug)
    ctx = _controls_ctx(conn)
    conn.close()
    return t(request, "partials/session_controls.html", ctx)


@app.post("/api/session/stop", response_class=HTMLResponse)
async def stop_session(request: Request):
    pipeline_service.stop()
    # Wait for the pipeline thread to clear is_running before rendering the
    # controls — without this the swap returns is_running=True and looks like
    # the button did nothing. Thread exits within ~100ms (one audio chunk).
    for _ in range(20):
        if not pipeline_service.is_running:
            break
        await asyncio.sleep(0.05)
    return t(request, "partials/session_controls.html", _controls_ctx())


MAX_INJECT_LEN = 2000

@app.post("/api/session/inject")
async def inject_dm_note(request: Request):
    data = await request.json()
    message = data.get("message", "").strip()[:MAX_INJECT_LEN]
    if not pipeline_service.is_running:
        return Response(status_code=409)
    if message:
        if not pipeline_service.inject(message):
            return Response(status_code=503)  # queue full
    return Response(status_code=200)


@app.post("/api/session/mode", response_class=HTMLResponse)
async def set_mode(request: Request, mode: str = Form(...)):
    pipeline_service.set_mode(mode)
    return t(request, "partials/session_controls.html", _controls_ctx())


@app.post("/api/session/mood", response_class=HTMLResponse)
async def set_mood(request: Request, mood: str = Form(...)):
    pipeline_service.set_mood(mood)
    return t(request, "partials/session_controls.html", _controls_ctx())


@app.post("/api/session/ptt/start")
async def ptt_start():
    pipeline_service.ptt_start()
    return Response(status_code=200)


@app.post("/api/session/ptt/stop")
async def ptt_stop():
    pipeline_service.ptt_stop()
    return Response(status_code=200)


# ─── NPC History ───────────────────────────────────────────────────────────────

@app.get("/npcs/{slug}/history", response_class=HTMLResponse)
async def npc_history_page(request: Request, slug: str):
    conn = get_db()
    active = _active_campaign(conn)
    if not active:
        conn.close()
        raise HTTPException(400, "No active campaign")
    safe_slug = _safe_npc_slug(slug)
    path = _resolve_npc_path(active["slug"], safe_slug)
    if not path.exists():
        conn.close()
        raise HTTPException(404)
    with open(path) as f:
        npc = json.load(f)
    summary_row = conn.execute(
        "SELECT summary, covers_through_id, created_at FROM npc_summaries"
        " WHERE npc_name=? AND campaign_slug=? ORDER BY id DESC LIMIT 1",
        (safe_slug, active["slug"]),
    ).fetchone()
    summary = dict(summary_row) if summary_row else None
    after_id = (summary["covers_through_id"] or 0) if summary else 0
    covered_count = 0
    if after_id:
        covered_count = conn.execute(
            "SELECT COUNT(*) FROM messages WHERE npc_name=? AND campaign_slug=? AND id <= ?",
            (safe_slug, active["slug"], after_id),
        ).fetchone()[0]
    messages = [dict(r) for r in conn.execute(
        "SELECT id, role, content, timestamp FROM messages"
        " WHERE npc_name=? AND campaign_slug=? ORDER BY id",
        (safe_slug, active["slug"]),
    ).fetchall()]
    conn.close()
    return t(request, "npc_history.html", {
        "npc": npc, "slug": safe_slug, "messages": messages,
        "campaign": dict(active), "summary": summary,
        "after_id": after_id, "covered_count": covered_count,
    })


@app.delete("/api/npcs/{slug}/history")
async def clear_npc_history(slug: str):
    conn = get_db()
    active = _active_campaign(conn)
    if not active:
        conn.close()
        raise HTTPException(400, "No active campaign")
    safe_slug = _safe_npc_slug(slug)
    path = _resolve_npc_path(active["slug"], safe_slug)
    if not path.exists():
        conn.close()
        raise HTTPException(404)
    conn.execute(
        "DELETE FROM messages WHERE npc_name=? AND campaign_slug=?",
        (safe_slug, active["slug"]),
    )
    conn.execute(
        "DELETE FROM npc_summaries WHERE npc_name=? AND campaign_slug=?",
        (safe_slug, active["slug"]),
    )
    conn.commit()
    conn.close()
    response = Response(status_code=200)
    response.headers["HX-Redirect"] = f"/npcs/{safe_slug}/history"
    return response
