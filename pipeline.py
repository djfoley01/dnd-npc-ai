#!/usr/bin/env python3
"""
D&D NPC AI Pipeline
Connects Whisper STT -> Ollama LLM -> Piper TTS into a voice conversation loop.
"""

import io
import json
import os
import platform
import queue as _queue
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
import sounddevice as sd
from faster_whisper import WhisperModel

# ─── Configuration ─────────────────────────────────────────────────────────────

OLLAMA_URL      = os.environ.get("OLLAMA_URL", "http://192.168.68.71:11434")
MODEL           = os.environ.get("OLLAMA_MODEL", "gemma2:2b")
WHISPER_MODEL   = os.environ.get("WHISPER_MODEL", "base")
GEMINI_BASE_URL = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")

SAMPLE_RATE           = 16000
SILENCE_THRESHOLD     = 0.02   # Raise if mic picks up too much background noise
SILENCE_DURATION      = 1.5    # Seconds of silence before stopping recording
MAX_RECORDING_SECONDS = 30     # Safety cap on recording length

# Use absolute paths so the server works regardless of CWD
_BASE            = Path(__file__).parent
NPC_PROFILES_DIR = _BASE / "npc_profiles"
VOICES_DIR       = _BASE / "voices"
MEMORY_DB        = _BASE / "memory" / "conversations.db"

# ─── Audio Recording ───────────────────────────────────────────────────────────

def check_microphone() -> str | None:
    """Return None if a default input device is available, else a human-readable error string."""
    try:
        device = sd.query_devices(kind="input")
        if device is None:
            return "No default input device found"
        return None
    except Exception as exc:
        msg = str(exc)
        if "Invalid device" in msg or "No default" in msg or "PortAudio" in msg:
            return (
                "No microphone available — ensure a microphone is connected and that "
                "this application has microphone permission "
                "(macOS: System Settings → Privacy & Security → Microphone)"
            )
        return f"Microphone check failed: {msg}"


def record_ptt(ptt_stop, stop_event=None, on_chunk=None):
    """Record until ptt_stop event is set (push-to-talk mode)."""
    chunks = []
    chunk_size = int(SAMPLE_RATE * 0.1)
    max_chunks = int(MAX_RECORDING_SECONDS / 0.1)

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as stream:
        for _ in range(max_chunks):
            if (stop_event and stop_event.is_set()) or ptt_stop.is_set():
                break
            chunk, _ = stream.read(chunk_size)
            chunks.append(chunk)
            if on_chunk:
                on_chunk(float(np.sqrt(np.mean(chunk ** 2))))

    if not chunks:
        return None
    return np.concatenate(chunks).flatten()


def record_until_silence(stop_event=None, silence_threshold=None, on_chunk=None, text_input_wake=None):
    """Record from mic until the speaker stops talking."""
    threshold         = silence_threshold if silence_threshold is not None else SILENCE_THRESHOLD
    chunks            = []
    silent_chunks     = 0
    speaking_started  = False
    chunk_size        = int(SAMPLE_RATE * 0.1)
    silence_needed    = int(SILENCE_DURATION / 0.1)
    max_chunks        = int(MAX_RECORDING_SECONDS / 0.1)

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as stream:
        for _ in range(max_chunks):
            if stop_event and stop_event.is_set():
                return None
            if text_input_wake and text_input_wake.is_set():
                return None
            chunk, _ = stream.read(chunk_size)
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            if on_chunk:
                on_chunk(rms)

            if rms > threshold:
                speaking_started = True
                silent_chunks    = 0
                chunks.append(chunk)
            elif speaking_started:
                chunks.append(chunk)
                silent_chunks += 1
                if silent_chunks >= silence_needed:
                    break

    if not chunks:
        return None

    return np.concatenate(chunks).flatten()


# ─── Text to Speech ────────────────────────────────────────────────────────────

PLAYBACK_LEAD_SILENCE_MS = 150  # Prevents audio device wake-up from clipping the first word


def _prepend_silence(wav_path, ms):
    """Prepend ms milliseconds of silence to a WAV file in-place."""
    with wave.open(wav_path, "rb") as w:
        params = w.getparams()
        frames = w.readframes(w.getnframes())

    silence_frames = int(params.framerate * ms / 1000)
    silence = b"\x00" * (silence_frames * params.nchannels * params.sampwidth)

    with wave.open(wav_path, "wb") as w:
        w.setparams(params)
        w.writeframes(silence + frames)


def speak(text, voice_model, speaker=None, lead_silence_ms=None, volume: float = 1.0) -> bytes | None:
    """Convert text to speech using Piper, play it, and return the WAV bytes."""
    silence_ms = lead_silence_ms if lead_silence_ms is not None else PLAYBACK_LEAD_SILENCE_MS
    wav = _generate_wav_bytes(text, voice_model, speaker, silence_ms)
    if wav:
        _play_wav_bytes(wav, volume)
    return wav


# ─── Streaming TTS ────────────────────────────────────────────────────────────

_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+')


def _extract_sentences(text: str) -> tuple[list[str], str]:
    """Split text into complete sentences and a trailing remainder."""
    parts = _SENT_SPLIT.split(text)
    if len(parts) <= 1:
        return [], text
    return [p.strip() for p in parts[:-1] if p.strip()], parts[-1]


def _generate_wav_bytes(text: str, voice_model: str, speaker=None, silence_ms: int = 0) -> bytes | None:
    """Run Piper on a single sentence, return WAV bytes."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp = f.name
    try:
        cmd = [sys.executable, "-m", "piper", "--model", voice_model, "--output_file", tmp]
        if speaker is not None:
            cmd += ["--speaker", str(speaker)]
        try:
            result = subprocess.run(cmd, input=text.encode(), capture_output=True, timeout=30)
        except subprocess.TimeoutExpired:
            return None
        if result.returncode != 0:
            return None
        if silence_ms > 0:
            _prepend_silence(tmp, silence_ms)
        with open(tmp, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _play_wav_bytes(wav_bytes: bytes, volume: float = 1.0):
    """Play WAV bytes directly via sounddevice (no subprocess, cross-platform)."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        rate = w.getframerate()
        n_ch = w.getnchannels()
        raw = w.readframes(w.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if volume != 1.0:
        samples = np.clip(samples * volume, -1.0, 1.0)
    if n_ch > 1:
        samples = samples.reshape(-1, n_ch)
    sd.play(samples, samplerate=rate, blocking=True)


def _concat_wav(chunks: list[bytes]) -> bytes | None:
    """Concatenate multiple WAV byte buffers into one."""
    if not chunks:
        return None
    if len(chunks) == 1:
        return chunks[0]
    all_frames: list[bytes] = []
    rate = n_ch = sampwidth = None
    for chunk in chunks:
        with wave.open(io.BytesIO(chunk), "rb") as w:
            if rate is None:
                rate, n_ch, sampwidth = w.getframerate(), w.getnchannels(), w.getsampwidth()
            all_frames.append(w.readframes(w.getnframes()))
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(n_ch)
        w.setsampwidth(sampwidth)
        w.setframerate(rate)
        w.writeframes(b"".join(all_frames))
    return out.getvalue()


def ask_npc_streaming(system_prompt: str, history: list, user_message: str,
                      ollama_url=None, model=None):
    """Call Ollama with stream=True, yield text tokens as they arrive."""
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})
    with requests.post(
        f"{ollama_url or OLLAMA_URL}/api/chat",
        json={"model": model or MODEL, "stream": True, "messages": messages},
        stream=True,
        timeout=60,
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if data.get("done"):
                break
            token = data.get("message", {}).get("content", "")
            if token:
                yield token


def speak_streaming(token_gen, voice: str, speaker=None, on_sentence=None, stop_event=None,
                    lead_silence_ms=None, volume: float = 1.0, on_audio=None) -> str:
    """Play TTS sentence-by-sentence while tokens stream in.

    Producer thread accumulates tokens → sentences → WAV bytes and puts them in a
    queue. Main thread plays each WAV as soon as it arrives, so audio starts before
    the full response is generated. Returns the complete response text.
    """
    play_q: _queue.Queue = _queue.Queue(maxsize=3)
    all_tokens: list[str] = []
    _lead_ms = lead_silence_ms if lead_silence_ms is not None else PLAYBACK_LEAD_SILENCE_MS

    _exc: list[BaseException] = []

    def producer():
        try:
            buffer = ""
            first = True
            for token in token_gen:
                if stop_event and stop_event.is_set():
                    return  # finally still runs
                all_tokens.append(token)
                buffer += token
                sentences, buffer = _extract_sentences(buffer)
                for sentence in sentences:
                    if stop_event and stop_event.is_set():
                        return
                    wav = _generate_wav_bytes(
                        sentence, voice, speaker,
                        silence_ms=_lead_ms if first else 0,
                    )
                    if wav:
                        play_q.put((wav, sentence))
                        first = False
            if not (stop_event and stop_event.is_set()) and buffer.strip():
                wav = _generate_wav_bytes(
                    buffer.strip(), voice, speaker,
                    silence_ms=_lead_ms if first else 0,
                )
                if wav:
                    play_q.put((wav, buffer.strip()))
        except Exception as exc:
            _exc.append(exc)
        finally:
            play_q.put(None)  # always signal consumer to stop

    prod = threading.Thread(target=producer, daemon=True)
    prod.start()

    cancelled = False
    audio_chunks: list[bytes] = [] if on_audio is not None else None
    while True:
        item = play_q.get()
        if item is None:
            break
        if stop_event and stop_event.is_set():
            cancelled = True
            break
        wav, sentence = item
        if on_sentence:
            on_sentence(sentence)
        if audio_chunks is not None:
            audio_chunks.append(wav)
        _play_wav_bytes(wav, volume)

    if on_audio is not None and audio_chunks:
        on_audio(_concat_wav(audio_chunks))

    if cancelled:
        # Drain remaining items so producer can unblock from play_q.put()
        while True:
            try:
                remaining = play_q.get(timeout=0.5)
                if remaining is None:
                    break
            except _queue.Empty:
                break

    prod.join(timeout=5)
    if _exc and not cancelled:
        raise _exc[0]
    return "".join(all_tokens)


# ─── Memory (SQLite) ───────────────────────────────────────────────────────────

def init_db():
    """Create the database and messages table if they don't exist."""
    MEMORY_DB.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(MEMORY_DB)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            npc_name     TEXT,
            role         TEXT,
            content      TEXT,
            timestamp    TEXT,
            campaign_slug TEXT,
            session_id   INTEGER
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
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            npc_name         TEXT,
            campaign_slug    TEXT,
            npc_display_name TEXT,
            started_at       TEXT,
            ended_at         TEXT
        )
    """)
    # Migrate: add session_id column to messages if it doesn't exist yet
    existing = [r[1] for r in conn.execute("PRAGMA table_info(messages)").fetchall()]
    if "session_id" not in existing:
        conn.execute("ALTER TABLE messages ADD COLUMN session_id INTEGER")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_messages_npc ON messages(npc_name, campaign_slug, id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id)"
    )
    conn.commit()
    return conn


def create_session(conn, npc_name: str, campaign_slug: str | None, npc_display_name: str) -> int:
    """Insert a new session row and return its id."""
    cur = conn.execute(
        "INSERT INTO sessions (npc_name, campaign_slug, npc_display_name, started_at) VALUES (?, ?, ?, ?)",
        (npc_name, campaign_slug, npc_display_name, datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    return cur.lastrowid


def end_session(conn, session_id: int):
    """Stamp the ended_at time on a session, or delete it if no messages were saved."""
    count = conn.execute(
        "SELECT COUNT(*) FROM messages WHERE session_id=?", (session_id,)
    ).fetchone()[0]
    if count == 0:
        conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))
    else:
        conn.execute(
            "UPDATE sessions SET ended_at=? WHERE id=?",
            (datetime.now(timezone.utc).isoformat(), session_id),
        )
    conn.commit()


def load_history(conn, npc_name, limit=10, campaign_slug=None, after_id=0, before_id=None):
    """Load the most recent conversation turns for an NPC, skipping summarized messages.

    before_id: if set, excludes the message with this id and any messages after it.
    """
    before_clause = f" AND id < {int(before_id)}" if before_id is not None else ""
    if campaign_slug:
        rows = conn.execute(
            f"SELECT role, content FROM messages"
            f" WHERE npc_name=? AND campaign_slug=? AND id > ?{before_clause} ORDER BY id DESC LIMIT ?",
            (npc_name, campaign_slug, after_id, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            f"SELECT role, content FROM messages WHERE npc_name=? AND id > ?{before_clause} ORDER BY id DESC LIMIT ?",
            (npc_name, after_id, limit),
        ).fetchall()
    return [{"role": row[0], "content": row[1]} for row in reversed(rows)]


def save_message(conn, npc_name, role, content, campaign_slug=None, session_id=None):
    """Persist a message to the database."""
    conn.execute(
        "INSERT INTO messages (npc_name, role, content, timestamp, campaign_slug, session_id)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        (npc_name, role, content, datetime.now(timezone.utc).isoformat(), campaign_slug, session_id),
    )
    conn.commit()


# ─── Long-term memory summarization ───────────────────────────────────────────

def load_summary(conn, npc_name: str, campaign_slug: str | None = None) -> dict | None:
    """Return the latest memory summary for an NPC, or None if none exists."""
    if campaign_slug:
        row = conn.execute(
            "SELECT summary, covers_through_id FROM npc_summaries"
            " WHERE npc_name=? AND campaign_slug=? ORDER BY id DESC LIMIT 1",
            (npc_name, campaign_slug),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT summary, covers_through_id FROM npc_summaries"
            " WHERE npc_name=? ORDER BY id DESC LIMIT 1",
            (npc_name,),
        ).fetchone()
    return {"summary": row[0], "covers_through_id": row[1]} if row else None


def save_summary(conn, npc_name: str, campaign_slug: str | None,
                 summary: str, covers_through_id: int):
    conn.execute(
        "INSERT INTO npc_summaries (npc_name, campaign_slug, summary, covers_through_id, created_at)"
        " VALUES (?, ?, ?, ?, ?)",
        (npc_name, campaign_slug, summary, covers_through_id,
         datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()


def count_messages_since(conn, npc_name: str, campaign_slug: str | None, after_id: int) -> int:
    if campaign_slug:
        return conn.execute(
            "SELECT COUNT(*) FROM messages WHERE npc_name=? AND campaign_slug=? AND id > ?",
            (npc_name, campaign_slug, after_id),
        ).fetchone()[0]
    return conn.execute(
        "SELECT COUNT(*) FROM messages WHERE npc_name=? AND id > ?",
        (npc_name, after_id),
    ).fetchone()[0]


def get_messages_for_summary(conn, npc_name: str, campaign_slug: str | None,
                              after_id: int, keep_last: int) -> tuple[list[dict], int]:
    """Return (messages_to_summarize, max_id_included). Keeps `keep_last` recent messages unsummarized."""
    if campaign_slug:
        rows = conn.execute(
            "SELECT id, role, content FROM messages"
            " WHERE npc_name=? AND campaign_slug=? AND id > ? ORDER BY id",
            (npc_name, campaign_slug, after_id),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT id, role, content FROM messages WHERE npc_name=? AND id > ? ORDER BY id",
            (npc_name, after_id),
        ).fetchall()
    if len(rows) <= keep_last:
        return [], 0
    to_summarize = rows[:-keep_last]
    return [{"role": r[1], "content": r[2]} for r in to_summarize], to_summarize[-1][0]


def _gemini_post_with_retry(url: str, headers: dict, payload: dict,
                             timeout: int = 60, retries: int = 2) -> requests.Response:
    """POST to a Gemini endpoint, retrying up to `retries` times on HTTP 429."""
    import time
    for attempt in range(retries + 1):
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code == 429 and attempt < retries:
            time.sleep(2.0 * (attempt + 1))
            continue
        resp.raise_for_status()
        return resp
    resp.raise_for_status()
    return resp


def build_summary(messages: list[dict], existing_summary: str | None,
                  npc_name: str, ollama_url: str, model: str,
                  provider: str = "ollama", gemini_api_key: str = "",
                  gemini_model: str = "gemini-2.0-flash") -> str:
    """Call the LLM to produce or update a memory summary for an NPC."""
    def _label(m):
        if m["role"] == "user":
            return "DM Note" if m["content"].startswith("[DM:") else "Player"
        return npc_name

    formatted = "\n".join(f"{_label(m)}: {m['content']}" for m in messages)
    if existing_summary:
        preamble = (
            f"You already have this prior memory:\n{existing_summary}\n\n"
            "Now incorporate the following additional conversation into an updated memory summary."
        )
    else:
        preamble = "Summarize the following conversation."

    prompt = (
        f"{preamble}\n\n"
        f"Write a concise factual memory (3-6 sentences) from {npc_name}'s perspective. "
        f"Note what the player told you, what was discussed, and any important events or decisions. "
        f"Use first-person past tense (e.g. 'A player told me...', 'I learned...'). "
        f"Be specific about names, places, and facts. "
        f"Do not roleplay — write only the memory summary.\n\n"
        f"CONVERSATION:\n{formatted}"
    )
    user_msg = [{"role": "user", "content": prompt}]
    if provider == "gemini" and gemini_api_key:
        response = _gemini_post_with_retry(
            f"{GEMINI_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {gemini_api_key}"},
            payload={"model": gemini_model, "stream": False, "messages": user_msg},
        )
        data = response.json()
        choices = data.get("choices")
        if not choices:
            raise ValueError(f"Unexpected Gemini response: {data}")
        return choices[0]["message"]["content"].strip()
    else:
        response = requests.post(
            f"{ollama_url}/api/chat",
            json={"model": model, "stream": False, "messages": user_msg},
            timeout=60,
        )
        response.raise_for_status()
        return response.json()["message"]["content"].strip()


def ask_gemini(system_prompt: str, history: list, user_message: str,
               api_key: str, model: str = "gemini-2.0-flash") -> str:
    """Call Gemini via its OpenAI-compatible endpoint and return the response text."""
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})
    response = requests.post(
        f"{GEMINI_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": model, "stream": False, "messages": messages},
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    choices = data.get("choices")
    if not choices:
        raise ValueError(f"Unexpected Gemini response: {data}")
    return choices[0]["message"]["content"].strip()


def ask_gemini_streaming(system_prompt: str, history: list, user_message: str,
                         api_key: str, model: str = "gemini-2.0-flash"):
    """Call Gemini streaming via its OpenAI-compatible endpoint, yield text tokens."""
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})
    with requests.post(
        f"{GEMINI_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": model, "stream": True, "messages": messages},
        stream=True,
        timeout=60,
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            text = line.decode("utf-8") if isinstance(line, bytes) else line
            if not text.startswith("data: "):
                continue
            text = text[6:]
            if text == "[DONE]":
                break
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                continue
            choice = data.get("choices", [{}])[0]
            if choice.get("finish_reason"):
                break
            token = choice.get("delta", {}).get("content", "")
            if token:
                yield token


# ─── Ollama ────────────────────────────────────────────────────────────────────

def ask_npc(system_prompt, history, user_message, ollama_url=None, model=None):
    """Send a message to the NPC and return the response text."""
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    response = requests.post(
        f"{ollama_url or OLLAMA_URL}/api/chat",
        json={"model": model or MODEL, "stream": False, "messages": messages},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


# ─── NPC Loader ────────────────────────────────────────────────────────────────

def load_npc(name, campaign_slug=None):
    """Load an NPC profile from its JSON file."""
    if campaign_slug:
        path = NPC_PROFILES_DIR / campaign_slug / f"{name}.json"
    else:
        path = NPC_PROFILES_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"No NPC profile found at {path}")
    with open(path) as f:
        return json.load(f)


# ─── Main Loop (CLI) ───────────────────────────────────────────────────────────

def run(npc_name):
    print(f"\nLoading {npc_name}...")

    npc    = load_npc(npc_name)
    conn   = init_db()
    whisper = WhisperModel(WHISPER_MODEL, device="cpu")

    print(f"\n{'─' * 40}")
    print(f"  {npc['name']} is ready")
    print(f"{'─' * 40}")
    print("Speak to begin. Press Ctrl+C to exit.\n")

    speak(npc["greeting"], npc["voice"])

    while True:
        try:
            audio = record_until_silence()
            if audio is None:
                continue

            print("🔄 Transcribing...")
            segments, _ = whisper.transcribe(audio, beam_size=5)
            user_text = " ".join(s.text for s in segments).strip()

            if not user_text:
                continue

            print(f"\nYou:       {user_text}")
            print(f"💭 {npc['name']} thinking...")
            history  = load_history(conn, npc_name)
            response = ask_npc(npc["system_prompt"], history, user_text)

            print(f"{npc['name']:10} {response}\n")

            save_message(conn, npc_name, "user",      user_text)
            save_message(conn, npc_name, "assistant", response)

            speak(response, npc["voice"])

        except KeyboardInterrupt:
            print("\nEnding session. Goodbye!")
            conn.close()
            break
        except requests.exceptions.ConnectionError:
            print("⚠️  Cannot reach Ollama. Is the Windows machine on and Ollama running?")
        except Exception as e:
            print(f"⚠️  Error: {e}")


if __name__ == "__main__":
    npc_name = sys.argv[1] if len(sys.argv) > 1 else "gareth"
    run(npc_name)
