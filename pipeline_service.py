import queue
import threading
import time

from faster_whisper import WhisperModel

from pipeline import (
    MODEL,
    OLLAMA_URL,
    PLAYBACK_LEAD_SILENCE_MS,
    SILENCE_THRESHOLD,
    WHISPER_MODEL,
    ask_gemini,
    ask_gemini_streaming,
    ask_npc,
    ask_npc_streaming,
    build_summary,
    check_microphone,
    count_messages_since,
    get_messages_for_summary,
    init_db,
    load_history,
    load_npc,
    load_summary,
    record_ptt,
    record_until_silence,
    save_message,
    save_summary,
    speak,
    speak_streaming,
)


def _audio_device_error(exc: Exception) -> str:
    msg = str(exc)
    if any(k in msg for k in ("PortAudio", "InputStream", "PaError", "Invalid device")):
        return (
            f"Microphone error: {msg} — "
            "check that a microphone is connected and that this application "
            "has microphone permission (macOS: System Settings → Privacy → Microphone)"
        )
    return f"Recording error: {msg}"


class PipelineService:
    def __init__(self):
        self._thread = None
        self._stop = threading.Event()
        self._events: queue.Queue = queue.Queue()
        self._inject: queue.Queue = queue.Queue(maxsize=20)
        self._ptt_start = threading.Event()
        self._ptt_stop = threading.Event()
        self._whisper = None
        self._whisper_lock = threading.Lock()
        self._generation = 0  # incremented each start(); threads check this before updating shared state
        self.active_npc: str | None = None
        self.active_npc_slug: str | None = None
        self.campaign_slug: str | None = None
        self.is_running = False
        self.ptt_mode = False
        self.mood = "neutral"
        self.streaming_tts = False
        self.ollama_url = OLLAMA_URL
        self.model = MODEL
        self.memory_limit = 40
        self.history_window = 20
        self.auto_summarize = True
        self.provider = "ollama"
        self.gemini_api_key = ""
        self.gemini_model = "gemini-2.0-flash"
        self.silence_threshold = SILENCE_THRESHOLD
        self.lead_silence_ms = PLAYBACK_LEAD_SILENCE_MS

    def preload_whisper(self):
        """Load the Whisper model in the background so the first session starts instantly."""
        with self._whisper_lock:
            if self._whisper is None:
                self._emit("status", "loading_whisper")
                self._whisper = WhisperModel(WHISPER_MODEL, device="cpu")
        self._emit("status", "idle")

    def start(self, npc_name: str, campaign_context: str = "",
              world_entries: list = None, campaign_slug: str | None = None):
        if self._thread and self._thread.is_alive():
            self.stop()
            self._thread.join(timeout=5)
        self._stop.clear()
        self._ptt_start.clear()
        self._ptt_stop.clear()
        self.campaign_slug = campaign_slug
        self._generation += 1
        gen = self._generation
        self._thread = threading.Thread(
            target=self._run,
            args=(npc_name, campaign_context, world_entries or [], campaign_slug, gen),
            daemon=True,
        )
        self._thread.start()
        self.is_running = True

    def stop(self):
        self._stop.set()
        self._ptt_start.set()
        self._ptt_stop.set()
        # is_running / active_npc are cleared by _run's finally clause once the
        # thread actually exits — do not clear them here or start() may skip the join.

    def inject(self, message: str) -> bool:
        try:
            self._inject.put_nowait(message)
            return True
        except queue.Full:
            return False

    def ptt_start(self):
        self._ptt_start.set()

    def ptt_stop(self):
        self._ptt_stop.set()

    def set_mode(self, mode: str):
        if mode not in ("ptt", "auto"):
            return
        self.ptt_mode = (mode == "ptt")
        if self.ptt_mode:
            self._ptt_start.clear()
            self._ptt_stop.clear()

    def set_mood(self, mood: str):
        self.mood = mood

    def set_streaming(self, enabled: bool):
        self.streaming_tts = enabled

    def set_api(self, ollama_url: str, model: str):
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model

    def set_silence_threshold(self, value: float):
        self.silence_threshold = max(0.001, min(0.5, value))

    def set_lead_silence(self, ms: int):
        self.lead_silence_ms = max(0, min(500, ms))

    def set_provider(self, provider: str, api_key: str | None = None, model: str | None = None):
        if provider not in ("ollama", "gemini"):
            raise ValueError(f"Unknown provider: {provider!r}")
        self.provider = provider
        if api_key is not None:
            self.gemini_api_key = api_key
        if model is not None:
            self.gemini_model = model or "gemini-2.0-flash"

    def set_memory(self, limit: int, window: int, enabled: bool):
        self.memory_limit = max(10, limit)
        self.history_window = max(4, min(window, self.memory_limit - 2))
        self.auto_summarize = enabled

    def get_events(self) -> list:
        events = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except queue.Empty:
                break
        return events

    def _emit(self, type_: str, data: str):
        self._events.put({"type": type_, "data": data})

    def _build_system_prompt(self, npc: dict, campaign_context: str,
                             world_entries: list, summary: str = "") -> str:
        prompt = npc["system_prompt"]
        if summary:
            prompt += f"\n\nMEMORY (things you remember from past conversations):\n{summary}"
        if campaign_context:
            prompt += f"\n\nCAMPAIGN CONTEXT:\n{campaign_context}"
        if world_entries:
            lines = "\n".join(
                f"- {e['category'].title()} '{e['name']}': {e['description']}"
                for e in world_entries
            )
            prompt += f"\n\nWORLD KNOWLEDGE (use when players ask for directions, locations, or items):\n{lines}"
        return prompt

    def _maybe_summarize(self, conn, npc_slug: str, campaign_slug: str | None,
                          npc_name: str, existing_summary: str, after_id: int) -> tuple[str, int]:
        """Summarize old history if the message count exceeds the memory limit.
        Returns (summary_text, covers_through_id) — unchanged if no summarization was needed."""
        count = count_messages_since(conn, npc_slug, campaign_slug, after_id)
        if count <= self.memory_limit:
            return existing_summary, after_id
        messages, max_id = get_messages_for_summary(
            conn, npc_slug, campaign_slug, after_id, self.history_window
        )
        if not messages:
            return existing_summary, after_id
        self._emit("status", "summarizing")
        try:
            new_summary = build_summary(
                messages, existing_summary or None, npc_name,
                self.ollama_url, self.model,
                provider=self.provider,
                gemini_api_key=self.gemini_api_key,
                gemini_model=self.gemini_model,
            )
            if not new_summary or len(new_summary.strip()) < 20:
                self._emit("error", "Memory summarization returned an empty response — skipping")
                return existing_summary, after_id
            save_summary(conn, npc_slug, campaign_slug, new_summary, max_id)
            return new_summary, max_id
        except Exception as exc:
            self._emit("error", f"Memory summarization failed: {exc}")
            return existing_summary, after_id

    def _apply_mood(self, base_prompt: str) -> str:
        if self.mood and self.mood != "neutral":
            return base_prompt + (
                f"\n\nCURRENT EMOTIONAL STATE: You are feeling {self.mood} right now. "
                "Let this noticeably colour your tone and word choice."
            )
        return base_prompt

    def _generate_response(self, system_prompt: str, history: list, user_text: str,
                           voice: str, speaker) -> str:
        prompt = self._apply_mood(system_prompt)
        self._emit("status", "thinking")
        if self.streaming_tts:
            parts: list[str] = []

            def on_sentence(s: str):
                parts.append(s)
                self._emit("npc", s)

            if self.provider == "gemini":
                token_gen = ask_gemini_streaming(
                    prompt, history, user_text,
                    api_key=self.gemini_api_key, model=self.gemini_model,
                )
            else:
                token_gen = ask_npc_streaming(
                    prompt, history, user_text,
                    ollama_url=self.ollama_url, model=self.model,
                )
            return speak_streaming(token_gen, voice, speaker, on_sentence=on_sentence,
                                   stop_event=self._stop, lead_silence_ms=self.lead_silence_ms)
        else:
            if self.provider == "gemini":
                response = ask_gemini(
                    prompt, history, user_text,
                    api_key=self.gemini_api_key, model=self.gemini_model,
                )
            else:
                response = ask_npc(
                    prompt, history, user_text,
                    ollama_url=self.ollama_url, model=self.model,
                )
            self._emit("npc", response)
            speak(response, voice, speaker, lead_silence_ms=self.lead_silence_ms)
            return response

    def _handle_inject(self, conn, npc: dict, npc_slug: str, system_prompt: str,
                       voice: str, speaker, campaign_slug: str | None,
                       after_id: int = 0) -> tuple[bool, str, int]:
        """Returns (handled, summary_text, summary_after_id) — summary values unchanged if no inject."""
        try:
            injected = self._inject.get_nowait()
        except queue.Empty:
            return False, "", after_id
        self._emit("dm", injected)
        hist_limit = self.history_window if after_id > 0 else self.memory_limit
        history = load_history(conn, npc_slug, limit=hist_limit,
                               campaign_slug=campaign_slug, after_id=after_id)
        user_text = f"[DM whispers to you: {injected}]"
        try:
            response = self._generate_response(system_prompt, history, user_text, voice, speaker)
        except Exception as exc:
            self._emit("error", str(exc))
            return True, "", after_id
        save_message(conn, npc_slug, "user", f"[DM: {injected}]", campaign_slug=campaign_slug)
        save_message(conn, npc_slug, "assistant", response, campaign_slug=campaign_slug)
        return True, "", after_id

    def _run_summarize(self, conn, npc_slug, campaign_slug, npc, campaign_context,
                       world_entries, summary_text, summary_after_id, system_prompt):
        """Run summarization if needed and rebuild the system prompt. Always safe to call."""
        if not self.auto_summarize:
            return summary_text, summary_after_id, system_prompt
        try:
            new_summary, new_after_id = self._maybe_summarize(
                conn, npc_slug, campaign_slug, npc["name"], summary_text, summary_after_id,
            )
            if new_after_id > summary_after_id:
                summary_text = new_summary
                summary_after_id = new_after_id
                system_prompt = self._build_system_prompt(
                    npc, campaign_context, world_entries, summary_text
                )
        except Exception as exc:
            self._emit("error", f"Summarization failed: {exc}")
        return summary_text, summary_after_id, system_prompt

    def _run(self, npc_name: str, campaign_context: str, world_entries: list,
             campaign_slug: str | None, generation: int = 0):
        # npc_name is the file slug (stem), not the display name.
        # All DB operations use npc_name (slug) so history survives display-name renames.
        conn = None
        try:
            npc = load_npc(npc_name, campaign_slug)
            self.active_npc = npc["name"]       # display name for UI only
            self.active_npc_slug = npc_name     # slug for DB and switching
            npc_slug = npc_name
            conn = init_db()
            voice = npc["voice"]
            speaker = npc.get("speaker")

            self._emit("started", npc["name"])
            self._emit("status", "loading")

            with self._whisper_lock:
                if self._whisper is None:
                    self._emit("status", "loading_whisper")
                    self._whisper = WhisperModel(WHISPER_MODEL, device="cpu")

            # Load any existing memory summary for this NPC
            summary_row = load_summary(conn, npc_slug, campaign_slug)
            summary_text = summary_row["summary"] if summary_row else ""
            summary_after_id = (summary_row["covers_through_id"] or 0) if summary_row else 0

            system_prompt = self._build_system_prompt(
                npc, campaign_context, world_entries, summary_text
            )

            mic_error = check_microphone()
            if mic_error:
                self._emit("error", mic_error)
                # Don't abort — user may plug in a mic mid-session; recording calls
                # will catch per-attempt failures and continue the loop.

            self._emit("status", "ready")
            self._emit("npc", npc["greeting"])
            speak(npc["greeting"], voice, speaker, lead_silence_ms=self.lead_silence_ms)

            while not self._stop.is_set():
                handled, _, _ = self._handle_inject(conn, npc, npc_slug, system_prompt, voice, speaker,
                                                    campaign_slug, after_id=summary_after_id)
                if handled:
                    summary_text, summary_after_id, system_prompt = self._run_summarize(
                        conn, npc_slug, campaign_slug, npc, campaign_context, world_entries,
                        summary_text, summary_after_id, system_prompt,
                    )
                    continue

                if self.ptt_mode:
                    self._emit("status", "ptt_ready")
                    while not self._stop.is_set() and not self._ptt_start.is_set():
                        handled, _, _ = self._handle_inject(conn, npc, npc_slug, system_prompt, voice, speaker,
                                                            campaign_slug, after_id=summary_after_id)
                        if handled:
                            summary_text, summary_after_id, system_prompt = self._run_summarize(
                                conn, npc_slug, campaign_slug, npc, campaign_context, world_entries,
                                summary_text, summary_after_id, system_prompt,
                            )
                            self._emit("status", "ptt_ready")
                        time.sleep(0.05)
                    if self._stop.is_set():
                        break
                    self._ptt_start.clear()
                    self._ptt_stop.clear()
                    self._emit("status", "recording")
                    try:
                        audio = record_ptt(self._ptt_stop, stop_event=self._stop)
                    except Exception as exc:
                        self._emit("error", _audio_device_error(exc))
                        time.sleep(1)
                        continue
                    self._ptt_stop.clear()
                else:
                    self._emit("status", "listening")
                    try:
                        audio = record_until_silence(stop_event=self._stop,
                                                     silence_threshold=self.silence_threshold)
                    except Exception as exc:
                        self._emit("error", _audio_device_error(exc))
                        time.sleep(1)
                        continue

                if audio is None or self._stop.is_set():
                    continue

                self._emit("status", "transcribing")
                try:
                    segments, _ = self._whisper.transcribe(audio, beam_size=5)
                    user_text = " ".join(s.text for s in segments).strip()
                except Exception as exc:
                    self._emit("error", f"Transcription failed: {exc}")
                    continue

                if not user_text:
                    continue

                self._emit("player", user_text)

                # Before any summary exists, show up to memory_limit messages so
                # nothing falls into a dead zone between the window and the threshold.
                hist_limit = self.history_window if summary_after_id > 0 else self.memory_limit
                history = load_history(conn, npc_slug, limit=hist_limit,
                                       campaign_slug=campaign_slug, after_id=summary_after_id)
                try:
                    response = self._generate_response(system_prompt, history, user_text, voice, speaker)
                except Exception as exc:
                    self._emit("error", str(exc))
                    continue

                save_message(conn, npc_slug, "user", user_text, campaign_slug=campaign_slug)
                save_message(conn, npc_slug, "assistant", response, campaign_slug=campaign_slug)

                summary_text, summary_after_id, system_prompt = self._run_summarize(
                    conn, npc_slug, campaign_slug, npc, campaign_context, world_entries,
                    summary_text, summary_after_id, system_prompt,
                )

        except Exception as exc:
            self._emit("error", str(exc))
        finally:
            # Only clear shared UI state if we're still the current session.
            # If a newer session was started while we were winding down, leave
            # its state intact.
            if self._generation == generation:
                self._emit("status", "idle")
                self.is_running = False
                self.active_npc = None
                self.active_npc_slug = None
                self.campaign_slug = None
                self.mood = "neutral"
                self.ptt_mode = False
            if conn:
                conn.close()
