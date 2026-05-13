# D&D NPC AI — Project Context

## Overview

A local AI voice assistant for tabletop D&D that brings NPCs to life through two-way voice conversation. Players speak, the system transcribes via faster-whisper, generates an in-character response via Ollama or Gemini, and speaks back using Piper TTS with a per-NPC voice. Conversation history and long-term memory summaries persist across sessions in SQLite.

The DM Console is a FastAPI + HTMX web app served from the Pi and accessed in-browser. All pipeline work (STT, TTS, LLM calls) runs in a background thread managed by `PipelineService`.

---

## Hardware

### Current Development Machine
- **MacBook Air M1** — development and testing
- Same ARM64 architecture as the Pi; code transfers cleanly

### Target Production Hardware
- **Raspberry Pi 5 8GB** — audio pipeline (STT + TTS + web server)
- **Fifine K669B USB Microphone**, **UGREEN USB Audio Adapter**, powered speaker
- **Raspberry Pi OS Lite 64-bit (Bookworm)** — headless, SSH only

### LLM Server
- Any machine on the same LAN running Ollama, or Google Gemini via API key
- Development uses a Windows laptop (GTX 1650 Ti, 4GB VRAM) running Ollama at `192.168.68.71:11434`
- `OLLAMA_KEEP_ALIVE=-1` keeps the model in VRAM permanently

---

## Architecture

```
[Player speaks]
      ↓
Silence detection (energy RMS threshold) or Push-to-Talk
      ↓
faster-whisper (STT) — Pi / MacBook CPU
      ↓
  ┌─────────────────────────────────────┐
  │  LLM Provider (runtime-switchable)  │
  │  • Ollama  POST /api/chat           │
  │  • Gemini  OpenAI-compat endpoint   │
  └─────────────────────────────────────┘
      ↓
Piper TTS subprocess → WAV file → aplay / afplay
      ↓
[NPC speaks through speaker]
      ↓
SQLite: messages + npc_summaries tables (WAL mode)
```

---

## Software Stack

| Component | Library / Tool |
|---|---|
| STT | `faster-whisper` (Whisper `base` model) |
| LLM | Ollama (`/api/chat`) **or** Gemini (OpenAI-compat) |
| TTS | `piper-tts` (subprocess) |
| Web server | `FastAPI` + `uvicorn` |
| Frontend | `HTMX` + Jinja2 templates + vanilla JS |
| Real-time events | WebSocket (FastAPI) |
| Audio I/O | `sounddevice` (stream in 100ms chunks) |
| Conversation memory | SQLite stdlib — WAL mode, `busy_timeout=5000` |
| Audio processing | `numpy` (RMS silence detection) |
| HTTP | `requests` (Ollama + Gemini API calls) |

---

## Project Structure

```
dnd-npc-ai/
├── pipeline.py            ← Audio, STT, LLM calls, TTS, SQLite helpers
├── pipeline_service.py    ← Background thread wrapper; manages state visible to server.py
├── server.py              ← FastAPI app: all routes, WebSocket, lifespan
├── setup_models.py        ← Pre-download Whisper + Piper voice files
├── run.sh                 ← uvicorn without --reload (required for correct WS behaviour)
├── npc_profiles/
│   └── {campaign_slug}/
│       └── {npc_slug}.json   ← NPC data (name, voice, greeting, system_prompt, speaker?)
├── voices/
│   ├── *.onnx              ← Piper voice models
│   └── *.onnx.json         ← Voice config (includes speaker_id_map for multi-speaker voices)
├── memory/
│   └── conversations.db    ← SQLite, auto-created; messages + npc_summaries + campaign tables
├── templates/              ← Jinja2 templates
│   ├── base.html
│   ├── session.html        ← Main session page (WS, transcript, PTT, NPC switcher)
│   ├── npcs.html           ← NPC list + create form
│   ├── campaigns.html
│   ├── campaign.html       ← Campaign detail (context, world knowledge)
│   ├── settings.html       ← All settings (provider, TTS, audio, memory, backup)
│   ├── faq.html            ← Best practices and FAQ
│   ├── npc_history.html    ← Per-NPC conversation history + memory summary
│   └── partials/
│       ├── session_controls.html
│       ├── npc_card.html
│       ├── npc_form.html
│       ├── campaign_card.html
│       └── world_entry_row.html
└── static/
    └── style.css
```

---

## Key Files in Detail

### `pipeline.py`

Core functions — all stateless, called by `PipelineService`:

- `record_until_silence(stop_event, silence_threshold)` — streams mic in 100ms chunks, stops after 1.5s of silence below threshold
- `record_ptt(ptt_stop, stop_event)` — records until ptt_stop event fires
- `speak(text, voice_model, speaker)` — Piper subprocess → WAV → aplay/afplay
- `speak_streaming(token_gen, voice, speaker, on_sentence, stop_event)` — producer/consumer: producer runs Piper on each sentence as tokens arrive; consumer plays each WAV; stop_event drains queue cleanly
- `ask_npc(system_prompt, history, user_message, ollama_url, model)` — Ollama `/api/chat`
- `ask_npc_streaming(...)` — Ollama streaming; yields tokens
- `ask_gemini(system_prompt, history, user_message, api_key, model)` — Gemini OpenAI-compat; guards `choices` key
- `ask_gemini_streaming(...)` — Gemini SSE streaming; breaks on `finish_reason`
- `build_summary(messages, existing_summary, npc_name, ...)` — LLM call to compress old history; dispatches to Gemini or Ollama; uses `_gemini_post_with_retry` for 429 backoff
- `init_db()` — creates DB + tables + WAL + busy_timeout=5000
- `load_history / save_message / load_summary / save_summary / count_messages_since / get_messages_for_summary`
- `load_npc(name, campaign_slug)` — reads `npc_profiles/{campaign_slug}/{name}.json`

Configuration constants (all overridable via env vars):
```python
OLLAMA_URL      = os.environ.get("OLLAMA_URL", "http://192.168.68.71:11434")
MODEL           = os.environ.get("OLLAMA_MODEL", "gemma2:2b")
WHISPER_MODEL   = os.environ.get("WHISPER_MODEL", "base")
GEMINI_BASE_URL = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
SILENCE_THRESHOLD     = 0.02
SILENCE_DURATION      = 1.5
MAX_RECORDING_SECONDS = 30
```

---

### `pipeline_service.py`

`PipelineService` runs the conversation loop in a daemon thread and exposes safe methods for `server.py` to call from async context.

**State fields (read by server.py for UI):**
- `is_running`, `active_npc`, `active_npc_slug`, `campaign_slug`
- `ptt_mode`, `mood`, `streaming_tts`, `provider`
- `ollama_url`, `model`, `gemini_api_key`, `gemini_model`
- `memory_limit`, `history_window`, `auto_summarize`, `silence_threshold`
- `_generation` — incremented on each `start()`; threads check this in `finally` before clearing shared state, preventing a lagging old thread from clobbering a new session

**Key methods:**
- `start(npc_name, campaign_context, world_entries, campaign_slug)` — stops any existing thread, increments generation, starts new thread
- `stop()` — sets `_stop` event; thread checks this in main loop
- `inject(message)` — puts message on `_inject` queue (maxsize=20); returns False if full
- `ptt_start() / ptt_stop()` — fire PTT events
- `set_provider(provider, api_key=None, model=None)` — `None` sentinels mean "keep existing value"
- `set_memory(limit, window, enabled)`
- `set_silence_threshold(value)` — clamps to [0.001, 0.5]
- `preload_whisper()` — loads Whisper model in background at startup

**Thread lifecycle:**
1. `_run()` called with `(npc_name, campaign_context, world_entries, campaign_slug, generation)`
2. Loads NPC, opens DB, loads memory summary, builds system prompt
3. Speaks greeting
4. Main loop: check inject queue → PTT or auto-detect → transcribe → generate response → save → maybe summarize
5. `finally`: only resets shared state if `self._generation == generation`

**Memory flow:**
- `load_summary()` → prepend to system prompt
- After each turn: `_run_summarize()` → `_maybe_summarize()` → `build_summary()` if count > memory_limit
- `save_summary()` stores compressed text + `covers_through_id`
- `load_history()` uses `after_id=summary_after_id` to skip summarized messages

---

### `server.py`

FastAPI app. Key sections:

**DB helpers:**
- `get_db()` — `sqlite3.connect` + WAL + `busy_timeout=5000` + `Row` factory
- `ensure_tables()` — creates all tables; adds missing columns for schema upgrades
- `_migrate()` — seeds default campaign; moves root-level NPC files into campaign dirs; backfills campaign_slug; migrates display-name → slug in messages

**Security helpers:**
- `_safe_npc_slug(raw)` — `re.sub(r"[^a-z0-9_]", "_", ...)` 
- `_resolve_npc_path(campaign_slug, npc_slug)` — sanitizes both slugs; resolves path; raises 400 if outside campaign dir
- `_npc_from_form(form)` — validates voice against installed `.onnx` files before accepting

**WebSocket / event streaming:**
- `_recent_events: list[dict]` — rolling buffer of last 60 events
- `_broadcast_events()` — async task; drains `pipeline_service.get_events()`; buffers to `_recent_events`; broadcasts to all connected WS clients
- `ws_endpoint()` — sends `init` message on connect, then replays `_recent_events` to catch up, then waits for messages

**Settings endpoints:**
- `POST /api/settings/api` — Ollama URL + model; switches provider to ollama
- `POST /api/settings/gemini` — Gemini key (keeps existing if blank) + model; switches to gemini
- `POST /api/settings/test` — tests connectivity; strips path from Ollama URL to avoid double-path
- `POST /api/settings/audio` — silence threshold; validates [0.001, 0.5]
- `POST /api/settings/memory` — memory limit, history window, auto-summarize
- `POST /api/settings/streaming_tts`

**NPC CRUD:**
- `POST /api/npcs` — creates NPC; writes JSON file
- `PUT /api/npcs/{slug}` — updates existing NPC file
- `DELETE /api/npcs/{slug}` — DB commit (messages + summaries) first, then file unlink
- `POST /api/npcs/{slug}/copy` — copies JSON to another campaign dir

**Voice API:**
- `GET /api/voices/{stem}/info` — reads `.onnx.json`; returns `{num_speakers, speakers: [{id, name}]}`; used by NPC form to auto-detect multi-speaker voices
- `POST /api/npc/preview` — runs Piper on the greeting text; returns WAV bytes

**Export / Import:**
- Export: JSON with version=2, settings (no API key), all campaigns + NPCs + world entries
- Import: validates structure before touching DB; restores all settings; applies to in-memory service

**Lifespan:**
- Runs `ensure_tables` + `_migrate`
- Loads all settings from DB into `pipeline_service`
- Starts `_broadcast_events` async task
- Starts `preload_whisper` in thread pool

---

## NPC Profile Schema

```json
{
  "name": "Gareth",
  "voice": "voices/en_US-ryan-high.onnx",
  "greeting": "Aye, what do ye want? I'm a busy dwarf.",
  "system_prompt": "You are Gareth, a grumpy dwarf innkeeper...",
  "speaker": 0
}
```

`speaker` is optional — only for multi-speaker voice models. The UI auto-detects and shows a dropdown.

---

## SQLite Schema

```sql
messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    npc_name TEXT,        -- NPC file slug (not display name)
    role TEXT,            -- 'user' | 'assistant'
    content TEXT,
    timestamp TEXT,       -- ISO8601 UTC
    campaign_slug TEXT
)

npc_summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    npc_name TEXT,
    campaign_slug TEXT,
    summary TEXT,
    covers_through_id INTEGER,   -- last messages.id included in this summary
    created_at TEXT
)

campaigns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    slug TEXT UNIQUE NOT NULL,
    context TEXT DEFAULT ''
)

world_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id INTEGER,
    category TEXT, name TEXT, description TEXT
)

campaign_settings (
    key TEXT PRIMARY KEY, value TEXT
)
-- keys: ollama_url, model, streaming_tts, active_campaign, provider,
--       gemini_api_key, gemini_model, silence_threshold,
--       memory_limit, history_window, auto_summarize
```

Index: `idx_messages_npc ON messages(npc_name, campaign_slug, id)`

---

## Configuration Constants

| Constant | Default | Notes |
|---|---|---|
| `OLLAMA_URL` | `http://192.168.68.71:11434` | env: `OLLAMA_URL` |
| `MODEL` | `gemma2:2b` | env: `OLLAMA_MODEL` |
| `WHISPER_MODEL` | `base` | env: `WHISPER_MODEL` |
| `GEMINI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai` | env: `GEMINI_BASE_URL` |
| `SILENCE_THRESHOLD` | `0.02` | configurable in Settings → Audio |
| `SILENCE_DURATION` | `1.5s` | hardcoded |
| `MAX_RECORDING_SECONDS` | `30` | hardcoded |
| `PLAYBACK_LEAD_SILENCE_MS` | `150` | prevents audio device wake clipping |

---

## Gemini Integration

Gemini uses its OpenAI-compatible endpoint at `{GEMINI_BASE_URL}/chat/completions`. The payload format is identical to OpenAI — `{"model": ..., "stream": false, "messages": [...]}`. Authorization is `Bearer {api_key}`.

`set_provider("ollama")` does not wipe stored Gemini credentials — `api_key=None` and `model=None` are sentinel values meaning "keep existing".

The API key is stored in the `campaign_settings` DB table but never exported in backups and never rendered in HTML (the settings page only shows a `gemini_key_set` boolean).

---

## Multi-Speaker Voice Support

When an NPC form loads (or voice changes), JS fetches `GET /api/voices/{stem}/info`. The endpoint reads the `.onnx.json` file:
- If `speaker_id_map` is present → returns named speakers
- If `num_speakers > 1` but no map → returns `Speaker 0`, `Speaker 1`, ...
- If single speaker → returns `{num_speakers: 1, speakers: []}`

The form replaces the speaker number input with a `<select>` (multi-speaker) or hidden input (single). The saved `speaker` value on the NPC JSON is an integer index.

---

## Known Tuning Notes

- **Silence threshold** — configurable in Settings → Audio (default 0.02). Raise to 0.03–0.05 in noisy rooms.
- **Ollama context size** — defaults to 2048 tokens; must be set in a Modelfile (`PARAMETER num_ctx 8192`). Not controlled by this app.
- **Whisper** — prints a float16→float32 warning on CPU; harmless
- **HF_TOKEN** warning on first Whisper download — harmless
- **WebSocket 400 errors** — always use `run.sh` (not `uvicorn --reload`) in production
- **piper-tts ARM64** — first `pip install` builds from source; takes 5–10 min on Pi
