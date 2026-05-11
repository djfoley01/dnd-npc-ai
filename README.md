# D&D NPC AI — DM Console

A fully offline AI voice assistant system that brings tabletop RPG NPCs to life. Players speak to NPCs naturally; the system transcribes their speech, generates an in-character response using a local LLM, and plays it back through a character-specific voice. Conversation history persists across sessions so NPCs remember past interactions.

---

## Architecture

```
[Player speaks into mic]
        ↓
Silence detection (energy threshold)
        ↓
faster-whisper (STT)  ←── runs on Raspberry Pi
        ↓
HTTP POST → Ollama API  ←── runs on separate LLM server (PC/laptop)
        ↓
Piper TTS  ←── runs on Raspberry Pi
        ↓
[NPC speaks through speaker]
        ↓
SQLite  ←── conversation memory persisted per NPC
```

The Raspberry Pi handles all audio (microphone in, speaker out) and pipeline logic. The LLM server handles all inference. They communicate over local WiFi via the Ollama REST API.

The web UI (DM Console) runs on the Pi and is accessible from any browser on the same network — laptop, tablet, or phone at the table.

---

## Hardware

### Raspberry Pi (Audio + Pipeline)

| Component | Recommended |
|---|---|
| **Board** | Raspberry Pi 5 **8GB** |
| **Cooler** | Official Pi 5 Active Cooler (mandatory — clips to board) |
| **PSU** | Official Pi 5 USB-C 27W PSU |
| **Storage** | 128GB A2 microSD — Samsung Pro Endurance or SanDisk Extreme |
| **Case** | Official Pi 5 Case |
| **Microphone** | Fifine K669B USB Microphone |
| **Audio adapter** | UGREEN USB Audio Adapter (Pi's built-in 3.5mm is noisy) |
| **Speaker** | Any small powered speaker with 3.5mm input |
| **OS** | Raspberry Pi OS Lite 64-bit (Bookworm) — headless, SSH only |

> **Why 8GB?** The faster-whisper STT model loads into RAM. 4GB is tight when combined with the OS, pipeline service, and web server. 8GB gives comfortable headroom.

> **Why active cooling?** Sustained STT + TTS workloads on all 4 cores will thermal-throttle a passively cooled Pi 5 within minutes. The official active cooler clips directly to the board without a separate bracket.

### LLM Server (Inference)

The Pi does not run the LLM — it offloads inference to a separate machine on the same local network. Any machine capable of running Ollama works. Recommended minimum:

| Component | Recommended | Minimum |
|---|---|---|
| GPU | NVIDIA GTX 1650 Ti 4GB VRAM | Any NVIDIA GPU ≥4GB VRAM |
| RAM | 16GB | 8GB (CPU inference, slower) |
| OS | Windows or Linux | — |

> **Model choice:** `gemma2:2b` fits entirely in 4GB VRAM and benchmarks at ~80 tokens/sec warm. `phi3:mini` partially offloads to CPU on 4GB cards and runs significantly slower.

> **CPU-only fallback:** Ollama can run without a GPU. Expect 5–15 tokens/sec on a modern laptop CPU — usable but slower.

---

## Software Stack

| Component | Library / Tool |
|---|---|
| STT | `faster-whisper` (Whisper `base` model) |
| LLM | Ollama + `gemma2:2b` |
| TTS | `piper-tts` |
| Web UI | FastAPI + HTMX |
| Audio I/O | `sounddevice` |
| Conversation memory | SQLite (stdlib) |
| Audio processing | `numpy` |

---

## Fresh Raspberry Pi Deployment

### 1. Flash the OS

1. Download **Raspberry Pi Imager** from [raspberrypi.com/software](https://www.raspberrypi.com/software/)
2. Select **Raspberry Pi OS Lite (64-bit)** — Bookworm release
3. Before writing, open Advanced Settings (gear icon) and configure:
   - Hostname: `npcai` (or your preference)
   - Enable SSH with password authentication
   - Set username and password
   - Configure WiFi SSID and password
4. Write to microSD, insert into Pi, power on
5. SSH in: `ssh pi@npcai.local`

### 2. System Dependencies

```bash
sudo apt update && sudo apt upgrade -y

# Audio and build tools
sudo apt install -y \
  portaudio19-dev \
  alsa-utils \
  python3-pip \
  python3-venv \
  git \
  curl
```

Verify your USB audio devices are visible:

```bash
aplay -l    # list playback devices
arecord -l  # list recording devices
```

You should see the UGREEN USB adapter and Fifine USB microphone listed.

### 3. Set Default Audio Device

```bash
# Find card numbers from aplay -l / arecord -l output, then:
sudo nano /etc/asound.conf
```

Paste (adjust card numbers to match your output):

```
defaults.pcm.card 1   # UGREEN USB adapter for playback
defaults.ctl.card 1

pcm.!default {
    type asym
    playback.pcm {
        type plug
        slave.pcm "hw:1,0"
    }
    capture.pcm {
        type plug
        slave.pcm "hw:2,0"    # Fifine USB mic
    }
}
```

Test playback: `speaker-test -t wav -c 2`

### 4. Clone the Repository

```bash
cd ~
git clone https://github.com/YOUR_USERNAME/dnd-npc-ai.git
cd dnd-npc-ai
```

### 5. Python Environment

```bash
python3 -m venv venv
source venv/bin/activate

pip install --upgrade pip
pip install \
  fastapi \
  uvicorn \
  jinja2 \
  python-multipart \
  requests \
  faster-whisper \
  piper-tts \
  sounddevice \
  numpy
```

> **Note:** `piper-tts` on ARM64 builds from source. The first install takes 5–10 minutes on the Pi. Be patient.

### 6. Configure the LLM Server

Edit the Ollama URL in `pipeline.py` (or set environment variables):

```bash
export OLLAMA_URL="http://192.168.1.X:11434"   # replace with your server's IP
export OLLAMA_MODEL="gemma2:2b"                # or whichever model you've pulled
export WHISPER_MODEL="base"                    # base | small | medium
```

To make these permanent, add them to `~/.bashrc`:

```bash
echo 'export OLLAMA_URL="http://192.168.1.X:11434"' >> ~/.bashrc
echo 'export OLLAMA_MODEL="gemma2:2b"' >> ~/.bashrc
echo 'export WHISPER_MODEL="base"' >> ~/.bashrc
source ~/.bashrc
```

### 7. Download Models

Pre-download all models so the first launch is instant:

```bash
source venv/bin/activate
python setup_models.py
```

This downloads the Whisper STT model from Hugging Face and verifies all Piper voice files are present. It shows progress per file and skips anything already up to date.

Options:
```bash
python setup_models.py --whisper   # Whisper STT only
python setup_models.py --voices    # Piper voices only
```

### 8. Add Voice Files

Voice `.onnx` files live in the `voices/` directory. Each voice needs two files:

```
voices/en_US-ryan-high.onnx
voices/en_US-ryan-high.onnx.json
```

Copy your voice files from development:

```bash
scp voices/*.onnx voices/*.onnx.json pi@npcai.local:~/dnd-npc-ai/voices/
```

Or download directly on the Pi using the setup script after placing the `.onnx` files:

```bash
python setup_models.py --voices
```

Available voices: [huggingface.co/rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices)

### 9. Start the DM Console

```bash
./run.sh
```

The web UI is now available at `http://npcai.local:8000` from any browser on your local network.

> **Important:** Use `run.sh` rather than running uvicorn directly with `--reload`. The `--reload` flag uses multiprocessing which causes semaphore leaks and WebSocket 400 errors.

### 10. Configure Autostart (Optional)

To start the DM Console automatically on boot:

```bash
sudo nano /etc/systemd/system/dnd-npc-ai.service
```

Paste:

```ini
[Unit]
Description=D&D NPC AI DM Console
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/dnd-npc-ai
ExecStart=/home/pi/dnd-npc-ai/run.sh
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Enable and start:

```bash
sudo systemctl daemon-reload
sudo systemctl enable dnd-npc-ai
sudo systemctl start dnd-npc-ai
sudo systemctl status dnd-npc-ai
```

View logs:

```bash
sudo journalctl -u dnd-npc-ai -f
```

---

## Ollama Server Setup (Windows)

On your LLM server machine:

1. Download and install Ollama from [ollama.com](https://ollama.com)

2. Set environment variables so Ollama listens on all interfaces:

   **Windows (System Properties → Environment Variables):**
   ```
   OLLAMA_HOST = 0.0.0.0:11434
   OLLAMA_KEEP_ALIVE = -1
   ```
   `OLLAMA_KEEP_ALIVE = -1` keeps the model loaded in VRAM permanently (until Ollama restarts), eliminating cold-start latency.

3. Restart Ollama (right-click system tray → Quit, then relaunch)

4. Pull a model:
   ```powershell
   ollama pull gemma2:2b
   ```

5. Verify it's accessible from the Pi:
   ```bash
   curl http://192.168.1.X:11434/api/tags
   ```

### Useful Ollama Commands

```powershell
ollama list                     # list pulled models
ollama ps                       # show loaded models (100% GPU = fully in VRAM)
ollama pull gemma2:2b           # pull a model
ollama rm modelname             # remove a model

# Pre-warm model into VRAM
curl http://localhost:11434/api/generate -d "{\"model\":\"gemma2:2b\",\"keep_alive\":-1,\"prompt\":\"\"}"

# Stop Ollama service
Stop-Service ollama
```

---

## Using the DM Console

Open `http://npcai.local:8000` in a browser.

### Campaigns

Create a campaign to group your NPCs and set shared world context. The active campaign's context is automatically injected into every NPC's system prompt.

- **Global Context** — describe the world, current quest, tone, factions, etc.
- **World Knowledge** — specific facts NPCs can reference: locations, items, people, factions, lore

### NPCs

Create NPCs within a campaign. Each NPC has:
- **Name** — display name used in conversation
- **Personality** — system prompt defining voice, mannerisms, knowledge, and constraints
- **Greeting** — first line spoken when a session starts
- **Voice** — Piper voice model (one per NPC)

### Session

Select an NPC and click **Start Session** to begin a voice conversation. The session page shows a live transcript. Use:
- **Push-to-Talk** — hold spacebar (or the PTT button) while speaking
- **Silence Detection** — speak naturally; recording stops automatically after 1.5s of silence
- **Inject DM Note** — silently add context the NPC will incorporate into their next response

---

## NPC Profile Format

NPCs are stored as JSON files at `npc_profiles/{campaign_slug}/{npc_slug}.json`:

```json
{
  "name": "Gareth",
  "system_prompt": "You are Gareth, a grumpy dwarf innkeeper at the Rusty Flagon tavern in the town of Millhaven. You are suspicious of strangers, obsessive about keeping your tavern orderly, and secretly very lonely. You have a soft spot for anyone who compliments your ale. You know local town gossip but don't give information up easily. Keep all responses to 1-2 short sentences. Speak in a gruff, colorful manner.",
  "greeting": "Aye, what do ye want? I'm a busy dwarf.",
  "voice": "voices/en_US-ryan-high.onnx"
}
```

---

## Project Structure

```
dnd-npc-ai/
├── server.py              ← FastAPI web server + WebSocket + all API routes
├── pipeline.py            ← Core pipeline: STT / LLM / TTS / audio / SQLite
├── pipeline_service.py    ← Background thread wrapper around pipeline
├── setup_models.py        ← Pre-download Whisper and Piper voice models
├── run.sh                 ← Production start script (no --reload)
├── npc_profiles/
│   └── {campaign_slug}/
│       └── {npc_slug}.json
├── voices/
│   ├── en_US-ryan-high.onnx
│   ├── en_US-ryan-high.onnx.json
│   └── ...
├── memory/
│   └── conversations.db   ← SQLite, auto-created on first run
├── templates/             ← Jinja2 HTML templates
├── static/                ← CSS and static assets
└── venv/                  ← Python virtual environment
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_URL` | `http://192.168.68.71:11434` | Ollama server address |
| `OLLAMA_MODEL` | `gemma2:2b` | LLM model name |
| `WHISPER_MODEL` | `base` | Whisper model size (`base`, `small`, `medium`) |

---

## Latency Reference

| Configuration | Time to first spoken word |
|---|---|
| Pi CPU only, Gemma 2 2B | ~6–10s |
| Windows GPU + Pi audio, Gemma 2 2B (model warm) | ~5–8s |
| With streaming TTS enabled | ~3–5s |
| With Raspberry Pi AI HAT+ (Hailo-8L NPU) | ~3–4s |

**Streaming TTS** (enabled in Settings) starts playing audio before the full LLM response is generated — the NPC speaks the first sentence while the rest is still being generated. Recommended for longer NPC responses.

---

## Tuning Notes

- **Silence threshold** — if the mic triggers on background noise (fan, chatter), raise `SILENCE_THRESHOLD` in `pipeline.py` from `0.02` to `0.03`–`0.05`
- **Whisper model size** — `base` is the default. `small` improves accuracy for accented speech at the cost of ~2× STT latency on the Pi
- **Model warm-up** — set `OLLAMA_KEEP_ALIVE=-1` on the server so the model stays in VRAM between sessions; first response after a cold start will be slow
- **WebSocket 400 errors** — always use `run.sh` (not `uvicorn ... --reload`) in production; the reload watcher interferes with WebSocket handshakes

---

## Upgrading

When pulling new code, restart the service:

```bash
cd ~/dnd-npc-ai
git pull
sudo systemctl restart dnd-npc-ai
```

The database schema auto-migrates on startup — no manual SQL needed.

---

## Backup and Restore

Use the **Settings → Backup & Restore** panel in the web UI to export all campaigns, NPCs, and settings as a single JSON file. Import restores from that file; existing records with matching slugs are overwritten.

For a full backup including voice files:

```bash
scp -r pi@npcai.local:~/dnd-npc-ai/memory ./backup-memory
scp -r pi@npcai.local:~/dnd-npc-ai/npc_profiles ./backup-profiles
```

---

## Roadmap

### Long-term Memory Summarization

**Problem:** NPCs only see the last 10 conversation turns. After a long session the oldest context is silently dropped, and NPCs lose memory of things players told them earlier.

**Plan:** A background job that runs after each session (or when the history for an NPC exceeds a threshold) compresses old conversation turns into a summary paragraph using the LLM. The summary is stored per-NPC and injected into the system prompt ahead of the recent turns. This gives NPCs effectively unlimited long-term memory without blowing up the context window.

**Storage:** Add a `summaries` table to the SQLite DB (`npc_name`, `campaign_slug`, `summary`, `covers_through_id`). The pipeline loader checks for an existing summary and prepends it to the system prompt.

---

### NPC-to-NPC Scene Awareness

**Problem:** When multiple NPCs are active in the same scene, each has no knowledge of what's being said to the others. A player can tell one NPC something and a different NPC at the same table will have no awareness of it.

**Plan:** A shared "scene context" object in `pipeline_service.py` that accumulates recent exchanges across all active NPCs in the same campaign. Each NPC's system prompt receives a short injected block — "Others present: Mira the herbalist, Gareth the innkeeper. Recent scene: [player] asked Mira about the missing shipment." — before their turn to respond.

**DM control:** The DM Console session page gets a "Scene Mode" toggle that activates cross-NPC awareness for the current campaign session.

---

### Wake Word Detection

**Problem:** Starting a session currently requires navigating the web UI. At the table this breaks immersion and requires someone to be at a screen.

**Plan:** Run [OpenWakeWord](https://github.com/dscripka/openWakeWord) passively on the Pi, listening for a per-NPC trigger phrase (e.g. "Hey Gareth"). On detection, the pipeline automatically starts a session for that NPC. A GPIO LED indicates listening/active state without needing a screen.

**Fallback:** A physical push-to-talk button wired to a Pi GPIO pin — more reliable in noisy environments and requires no always-on STT.

**Implementation notes:**
- OpenWakeWord runs near-zero CPU (~2–5%) in passive mode
- Custom wake words can be trained from ~20 audio samples per word
- GPIO button requires `RPi.GPIO` or `gpiozero` package

---

### Quick NPC Switcher

**Problem:** Switching between NPCs mid-scene requires navigating back to the NPC list, selecting a new NPC, and starting a new session — breaking the flow at the table.

**Plan:** A persistent switcher panel on the session page showing all NPCs in the active campaign as large tap targets. Selecting one ends the current session and immediately starts the new one, with the greeting playing automatically. Designed for touchscreen use (tablet on the table).

**Keyboard shortcut:** Number keys 1–9 map to the first 9 NPCs in the campaign for keyboard-driven switching.

---

### Mood and State Overrides

**Problem:** The pipeline has mood scaffolding (`neutral`, `friendly`, `hostile`, etc.) but there is no UI surface to push a mood change mid-conversation.

**Plan:** A DM panel on the session page with quick-tap mood buttons (Calm / Nervous / Angry / Frightened / Friendly / Suspicious). Selecting one injects a silent system-level note into the NPC's context — "You have just been threatened and are now visibly frightened" — without interrupting the conversation flow. The mood resets to neutral at session end unless the DM pins it.

**Extension:** Persistent state flags on the NPC profile (e.g. "has been bribed", "knows the players killed the mayor") that survive across sessions and are automatically injected into the system prompt.

---

### Session Transcript Export

**Problem:** After a good session, the conversation log lives only in the SQLite database with no easy way to review or share it.

**Plan:** A "Export Transcript" button on the session history page that generates a formatted PDF or plain-text file. Each entry shows the timestamp, speaker (player / NPC name), and content. Optional: include the campaign context and NPC system prompt as a header for archival purposes.

**Format options:** Plain text (`.txt`), Markdown (`.md`), or formatted PDF via `reportlab` or `weasyprint`.

---

### Raspberry Pi AI HAT+ Support

**Problem:** STT (Whisper `base`) takes 4–8 seconds on the Pi 5 CPU, which is the single largest source of latency in the pipeline.

**Plan:** The [Raspberry Pi AI HAT+](https://www.raspberrypi.com/products/ai-hat/) adds a Hailo-8L NPU (13 TOPS) via the Pi 5's PCIe FFC connector. Whisper compiled for the Hailo Model Zoo runs at ~1–2s per transcription, cutting pipeline latency roughly in half.

**Implementation notes:**
- Install HailoRT runtime on the Pi
- Recompile Whisper for Hailo using the Hailo Model Zoo toolchain
- No changes to `server.py` or the pipeline logic — only the STT call in `pipeline_service.py` needs to be rerouted
- Estimated latency with AI HAT+ + streaming TTS + warm GPU: **~2–3s** to first spoken word
