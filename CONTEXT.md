# D&D NPC AI — Project Context

## Overview

A fully offline (or local network) AI system that brings D&D NPCs to life through two-way voice conversation. Players speak to NPCs, the system transcribes their speech, generates an in-character response via an LLM, and speaks the response back using a unique voice per NPC. The system maintains persistent conversation memory across sessions.

---

## Hardware Setup

### Current Development Machine
- **MacBook Air M1** — used for development and testing
- Same ARM64 architecture as the Pi, so code transfers cleanly

### Target Production Hardware (not yet set up)
- **Raspberry Pi 5 8GB** — runs the audio pipeline (STT + TTS + pipeline logic)
- **Official Pi 5 Active Cooler** — mandatory, clips to board directly
- **Official Pi 5 USB-C 27W PSU**
- **128GB A2 microSD** (Samsung Pro Endurance or SanDisk Extreme)
- **Official Pi 5 Case**
- **Fifine K669B USB Microphone**
- **UGREEN USB Audio Adapter** (Pi's built-in 3.5mm is noisy)
- **Small powered speaker**
- OS: **Raspberry Pi OS Lite 64-bit (Bookworm)** — no desktop, SSH only

### LLM Server
- **Windows laptop** — Intel i7-10750H, 16GB RAM, NVIDIA GTX 1650 Ti (4GB VRAM)
- Runs **Ollama** listening on `0.0.0.0:11434`
- Connected on the same local WiFi network as the Pi
- Environment variables set on Windows:
  - `OLLAMA_HOST = 0.0.0.0:11434`
  - `OLLAMA_KEEP_ALIVE = -1` (model stays loaded permanently until Ollama restarts)

---

## Architecture

```
[Player speaks]
      ↓
Silence detection (energy threshold)
      ↓
faster-whisper (STT) — runs on Pi / MacBook
      ↓
HTTP POST → Ollama API on Windows machine (:11434)
      ↓
Piper TTS — runs on Pi / MacBook
      ↓
[NPC speaks through speaker]
      ↓
SQLite (conversation memory persisted per NPC)
```

The Pi handles all audio (microphone in, speaker out) and pipeline logic. The Windows machine handles all LLM inference. They communicate over local WiFi via the Ollama REST API.

---

## Software Stack

| Component | Library / Tool | Purpose |
|---|---|---|
| STT | `faster-whisper` (base model) | Speech to text |
| LLM | `Ollama` + `gemma2:2b` | NPC response generation |
| TTS | `piper-tts` | Text to speech |
| Audio I/O | `sounddevice` | Mic recording and playback |
| Memory | `sqlite3` (stdlib) | Persistent conversation history |
| HTTP | `requests` | Ollama API calls |
| Audio processing | `numpy` | RMS silence detection |

### Python Environment
- **Python 3.11** (3.14 is too new — packages lack wheels)
- Virtual environment at `venv/`
- Installed packages: `faster-whisper sounddevice numpy requests piper-tts`

### Model Choice
- **gemma2:2b** — chosen over phi3:mini because it fits entirely in the 1650 Ti's 4GB VRAM (phi3:mini partially offloads to CPU and runs slower)
- Benchmarked at ~80 tokens/sec on the Windows machine when model is warm
- Whisper `base` model used for STT — good accuracy/speed tradeoff

---

## Project Structure

```
dnd-npc-ai/
├── pipeline.py              ← Main voice conversation loop
├── npc_profiles/
│   └── gareth.json          ← Example NPC profile
├── voices/
│   ├── en_US-lessac-medium.onnx
│   ├── en_US-lessac-medium.onnx.json
│   ├── en_US-ryan-high.onnx
│   ├── en_US-ryan-high.onnx.json
│   ├── en_GB-alan-medium.onnx
│   └── en_GB-alan-medium.onnx.json
├── memory/
│   └── conversations.db     ← SQLite DB, auto-created on first run
└── venv/                    ← Python virtual environment
```

---

## NPC Profile Schema

```json
{
  "name": "Gareth",
  "voice": "voices/en_US-ryan-high.onnx",
  "greeting": "Aye, what do ye want? I'm a busy dwarf.",
  "system_prompt": "You are Gareth, a grumpy dwarf innkeeper at the Rusty Flagon tavern in the town of Millhaven. You are suspicious of strangers, obsessive about keeping your tavern orderly, and secretly very lonely. You have a soft spot for anyone who compliments your ale. You know local town gossip and rumours but don't give information up easily. Keep all responses to 1-2 short sentences. Speak in a gruff, colorful manner."
}
```

New NPCs are added by creating a new JSON file in `npc_profiles/` and running `python3 pipeline.py npcname`.

---

## Pipeline Logic (pipeline.py)

### Key Configuration Constants
```python
OLLAMA_URL        = "http://192.168.68.71:11434"  # Windows machine IP
MODEL             = "gemma2:2b"
WHISPER_MODEL     = "base"
SAMPLE_RATE       = 16000
SILENCE_THRESHOLD = 0.02    # RMS threshold — raise if background noise triggers it
SILENCE_DURATION  = 1.5     # Seconds of silence before stopping recording
MAX_RECORDING_SECONDS = 30
```

### How Recording Works
- Streams audio in 100ms chunks via `sounddevice`
- Calculates RMS of each chunk
- Waits for speech to start (RMS > threshold)
- Stops recording after 1.5 seconds of silence
- Caps at 30 seconds maximum

### Memory System
- SQLite table: `messages (id, npc_name, role, content, timestamp)`
- Loads last 10 messages per NPC and injects into every Ollama request
- Persists across sessions — NPCs remember past conversations

### Audio Playback
- macOS: `afplay` (auto-detected via `platform.system()`)
- Linux/Pi: `aplay`
- Piper called via subprocess with text piped to stdin

### Running the Pipeline
```bash
source venv/bin/activate
python3 pipeline.py gareth      # loads npc_profiles/gareth.json
python3 pipeline.py             # defaults to gareth if no argument given
```

---

## Platform Differences: MacBook vs Raspberry Pi

| Item | MacBook M1 | Raspberry Pi 5 |
|---|---|---|
| Audio playback | `afplay` | `aplay` |
| Python path | `/usr/local/bin/python3` | `/usr/bin/python3` |
| PortAudio | built in | `sudo apt install portaudio19-dev` |
| Mic device index | may differ | may differ |
| Ollama URL | same (`192.168.68.71:11434`) | same |

The `platform.system()` check in `speak()` handles `afplay` vs `aplay` automatically.

---

## Ollama API Reference

### Chat endpoint (what the pipeline uses)
```
POST http://192.168.68.71:11434/api/chat
{
  "model": "gemma2:2b",
  "stream": false,
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."},
    {"role": "user", "content": "...current message..."}
  ]
}
```

### Useful Ollama commands
```bash
ollama list                          # list pulled models
ollama ps                            # show loaded models (100% GPU = fully in VRAM)
ollama pull gemma2:2b                # pull a model
ollama rm modelname                  # remove a model

# Unload a model cleanly without stopping Ollama
curl http://localhost:11434/api/generate -d '{"model":"gemma2:2b","keep_alive":0,"prompt":""}'

# Pre-warm a model into VRAM
curl http://localhost:11434/api/generate -d '{"model":"gemma2:2b","keep_alive":-1,"prompt":""}'
```

### Windows Ollama service management
```powershell
Stop-Service ollama                  # stop the service
Get-Service ollama                   # check status
Get-Process | Where-Object {$_.Name -like "*ollama*"} | Stop-Process -Force
$env:OLLAMA_HOST = "0.0.0.0:11434"  # set in current session
ollama serve                         # start manually
netstat -ano | findstr 11434         # verify what address it's listening on
```

---

## Piper Voice Models

Downloaded to `voices/`. Each voice requires two files: `.onnx` and `.onnx.json`.

### Downloaded voices
| File | Description |
|---|---|
| `en_US-lessac-medium` | Neutral, slightly androgynous |
| `en_US-ryan-high` | Clearer male voice — current default for Gareth |
| `en_GB-alan-medium` | British accent — good for fantasy NPCs |

### Downloading additional voices
```bash
curl -L -o voices/VOICENAME.onnx \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/PATH/VOICENAME.onnx
curl -L -o voices/VOICENAME.onnx.json \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/PATH/VOICENAME.onnx.json
```

Full voice list: https://huggingface.co/rhasspy/piper-voices

### Testing a voice
```bash
echo "Some text here." | python3 -m piper \
  --model voices/en_US-ryan-high.onnx \
  --output_file test.wav && afplay test.wav   # use aplay on Pi
```

---

## Known Issues / Tuning Notes

- **SILENCE_THRESHOLD** may need raising (0.03–0.05) in noisy table environments
- **Whisper** prints a float16→float32 warning on CPU — harmless, expected behaviour
- **HF_TOKEN** warning from Hugging Face on first Whisper model download — harmless
- **Ollama on Windows** requires full process kill (not just taskkill) if running as a service — use `Stop-Service ollama` or kill via system tray
- **gemma2:2b** preferred over phi3:mini on the 1650 Ti — fits entirely in 4GB VRAM

---

## Future Plans

### Short term
- Add more NPC profiles
- Add a DM control interface (switch NPCs, inject context, override responses)
- Add long-term memory summarisation (compress old conversations into a summary injected into the system prompt)

### Raspberry Pi AI HAT+ Upgrade (Plan B)
- Hailo-8L NPU (13 TOPS) connects via Pi 5's PCIe FFC connector
- Offloads Whisper STT to NPU — reduces STT latency from 4–8s to 1–2s
- Frees CPU cores for pipeline logic
- No software rewrite needed — just reroute STT call to Hailo-accelerated Whisper
- Install: HailoRT runtime + recompile Whisper for Hailo Model Zoo

### Wake word detection
- OpenWakeWord — passive listening, near-zero CPU
- Alternatively: GPIO push-to-talk button (more reliable at noisy tables)

### Streaming TTS
- Stream tokens from Ollama as they generate
- Detect sentence boundaries
- Feed completed sentences to Piper immediately
- Reduces time-to-first-word significantly

---

## Latency Reference

| Setup | Time to first spoken word |
|---|---|
| Pi CPU only, Gemma 2 2B | ~6–10s |
| Windows 1650 Ti + Pi audio, Gemma 2 2B (warm) | ~5–8s |
| With streaming TTS pipeline | ~3–5s |
| With AI HAT+ (Plan B) | ~3–4s |
