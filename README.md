# D&D NPC AI — DM Console

A local AI voice assistant that brings tabletop RPG NPCs to life. Players speak to NPCs naturally; the system transcribes their speech, generates an in-character response via a local or cloud LLM, and plays it back through a character-specific voice. Conversation history persists across sessions so NPCs remember past interactions.

The web-based DM Console runs on a Raspberry Pi (or any machine on the network) and is accessible from any browser — laptop, tablet, or phone at the table.

---

## Architecture

```
[Player speaks into mic]
        ↓
Silence detection (energy threshold) or Push-to-Talk
        ↓
faster-whisper (STT)  ←── runs on Raspberry Pi
        ↓
  ┌─────────────────────────────────┐
  │  LLM Provider (choose one)      │
  │  • Ollama (local network)       │
  │  • Gemini (Google, via API key) │
  └─────────────────────────────────┘
        ↓
Piper TTS  ←── runs on Raspberry Pi
        ↓
[NPC speaks through speaker]
        ↓
SQLite  ←── conversation memory persisted per NPC, per campaign
```

The Pi handles all audio (microphone in, speaker out), STT, TTS, and pipeline orchestration. The LLM can run locally on a separate machine (Ollama) or in the cloud (Gemini). Both communicate via HTTP.

The web UI (FastAPI + HTMX) runs on the Pi and is accessible from any device on the local network.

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

### LLM Server (Ollama, optional)

The Pi does not run the LLM — it offloads inference to a separate machine on the same local network. Any machine capable of running Ollama works. Alternatively use Gemini with an API key (no local server required).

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
| LLM | Ollama + `gemma2:2b` **or** Google Gemini API |
| TTS | `piper-tts` |
| Web server | `FastAPI` + `uvicorn` |
| Frontend | `HTMX` + Jinja2 templates |
| Real-time events | WebSocket (FastAPI) |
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

### 6. Download Models

Pre-download all models so the first launch is instant:

```bash
source venv/bin/activate
python setup_models.py
```

This downloads the Whisper STT model and a default set of Piper voice files. It shows progress per file and skips anything already present.

```bash
python setup_models.py --whisper   # Whisper STT model only
python setup_models.py --voices    # Piper voices only
```

### 7. Start the DM Console

```bash
./run.sh
```

The web UI is available at `http://npcai.local:8000` from any browser on your local network.

> **Important:** Use `run.sh` rather than running uvicorn directly with `--reload`. The `--reload` flag uses multiprocessing which causes semaphore leaks and WebSocket 400 errors.

### 8. Configure Your LLM Provider

Open **Settings → AI Provider** in the web UI. Choose either:

- **Ollama (local)** — enter the Ollama server URL and model name, then click Test Connection
- **Gemini (Google)** — enter your API key and select a model, then click Test Connection

See the sections below for server setup details.

### 9. Configure Autostart (Optional)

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

## LLM Provider Setup

### Option A: Ollama (Local Network)

Run Ollama on any machine on the same network as the Pi for fast, private inference.

**1. Install Ollama on your inference machine**

Download from [ollama.com](https://ollama.com) and install. Then allow connections from other devices by setting the bind address before starting:

- **Windows:** set `OLLAMA_HOST=0.0.0.0` in System Settings → Environment Variables, then restart Ollama. Also set `OLLAMA_KEEP_ALIVE=-1` to keep the model loaded in VRAM permanently.
- **Mac:** `launchctl setenv OLLAMA_HOST "0.0.0.0"`, then restart Ollama from the menu bar.
- **Linux:** edit `/etc/systemd/system/ollama.service`, add `Environment="OLLAMA_HOST=0.0.0.0"` under `[Service]`, then `sudo systemctl restart ollama`.

**2. Pull a model**

```bash
ollama pull gemma2:2b
```

**3. Allow port 11434 through the firewall**

- **Windows (PowerShell as Admin):** `New-NetFirewallRule -DisplayName "Ollama" -Direction Inbound -Protocol TCP -LocalPort 11434 -Action Allow`
- **Mac:** usually no change needed (macOS doesn't block outbound-initiated connections by default)
- **Linux (ufw):** `sudo ufw allow 11434/tcp`
- **Linux (firewalld):** `sudo firewall-cmd --permanent --add-port=11434/tcp && sudo firewall-cmd --reload`

**4. Find the machine's local IP**

- **Windows:** `ipconfig` → look for IPv4 address on your Wi-Fi or Ethernet adapter
- **Mac/Linux:** `ifconfig` or `ip addr`

**5. Configure in the app**

Open **Settings → AI Provider**, enter `http://<local-ip>:11434`, and click Test Connection.

**Recommended models for Ollama:**

| Model | Notes |
|---|---|
| `gemma2:2b` | Fastest, good character consistency — recommended default |
| `llama3.2:3b` | Richer responses, ~30% slower |
| `phi3:mini` | Good instruction following, reasonable speed |
| `mistral:7b-q4` | Best quality, 15–30s on Pi CPU; fine for slower-paced sessions |

> Avoid models above 7B on Pi CPU — response times will break immersion.

**Ollama context size:**

Ollama defaults to 2048 tokens, which is too small for sessions that include campaign context, world entries, and conversation history. Set it in a Modelfile:

```
PARAMETER num_ctx 8192
```

Recommended values: 8192 (default), 16384 (large world lore), 4096 (minimum for slow hardware). See the [Ollama Modelfile docs](https://github.com/ollama/ollama/blob/main/docs/modelfile.md).

**Useful Ollama commands:**

```bash
ollama list                     # list pulled models
ollama ps                       # show loaded models (100% GPU = fully in VRAM)
ollama pull gemma2:2b           # pull a model
ollama rm modelname             # remove a model

# Pre-warm model into VRAM
curl http://localhost:11434/api/generate \
  -d '{"model":"gemma2:2b","keep_alive":-1,"prompt":""}'
```

---

### Option B: Gemini (Google API)

Gemini manages context server-side with very large windows (up to 1M tokens), so context size is never a concern. It produces more nuanced roleplay than small local models. The tradeoff is network latency, API rate limits on the free tier, and your conversation data leaving your local network.

1. Get an API key from [Google AI Studio](https://aistudio.google.com/app/apikey)
2. Open **Settings → AI Provider → Gemini**
3. Paste your API key and select a model
4. Click Test Connection

**Recommended model:** `gemini-2.0-flash` — best speed/quality balance. The API key is stored locally and never exported in backups.

---

## Using the DM Console

Open `http://npcai.local:8000` in a browser.

### Campaigns

Create a campaign to group your NPCs and world context. One campaign is active at a time.

- **Campaign Context** — 3–6 sentences describing the setting, current era, and world mood. Injected into every NPC's prompt on every turn. Keep it brief — it counts against your context budget.
- **World Knowledge** — specific facts any NPC might know: locations, factions, items, lore. Each entry is a single short line (~20 words). Injected into every NPC's prompt.

### NPCs

Create NPCs within a campaign. Each NPC has:

- **Name** — display name in the UI and transcript
- **Voice** — Piper voice model; multi-speaker voices show a speaker dropdown
- **Greeting** — first line spoken when a session starts (also used for voice preview)
- **System Prompt** — personality, knowledge, speech style, and constraints. Aim for 100–250 words.

NPCs are stored as JSON files at `npc_profiles/{campaign_slug}/{npc_slug}.json`.

### Session

Select an NPC and click **Start Session** to begin a voice conversation.

**Input modes:**
- **Push-to-Talk (PTT)** — hold Spacebar or the on-screen button while speaking. More reliable in noisy rooms; prevents the mic from picking up side conversations.
- **Auto-detect** — speak naturally; recording stops after 1.5 seconds of silence. Best for solo play or quiet rooms.

**During a session:**
- **Mood control** — shifts the NPC's emotional tone without editing the prompt (Neutral / Friendly / Hostile / Nervous / Suspicious / Frightened)
- **DM Inject** — type a private note and press Send (or Ctrl+Enter); the NPC incorporates it naturally in their next response without the players hearing. Examples: *"You now recognise this person as an old enemy"* or *"The player just showed you a royal seal"*
- **NPC switcher** — click any NPC in the grid, or press number keys **1–9** to jump directly to an NPC. Each NPC maintains its own separate conversation history. Number key switching is blocked during recording/transcribing/thinking to prevent mid-turn races.
- **Transcript** — all turns (player, NPC, DM notes) are displayed in real time and reconnect automatically if the WebSocket drops

### Settings

| Section | Options |
|---|---|
| **AI Provider** | Switch between Ollama (local) and Gemini; configure URL/model/key; Test Connection button |
| **TTS** | Enable/disable streaming TTS |
| **Audio** | Silence threshold (0.005–0.15); raise if background noise triggers false starts |
| **Memory** | Memory Limit, History Window, Auto-summarize toggle |
| **Backup & Restore** | Export all campaigns/NPCs/settings as JSON; import from backup |

### Memory & Summarization

Once an NPC accumulates more than the **Memory Limit** (default: 40 messages), the app compresses the oldest exchanges into a short summary using the LLM and injects it into the system prompt. Only the most recent **History Window** (default: 20 messages) are sent verbatim. This gives NPCs indefinite memory without growing the context window unboundedly.

The summary is visible on each NPC's Memory page with a purple border at the top. Messages already covered by the summary are dimmed.

**Tuning memory:**
- Faster models or smaller context: lower Memory Limit to 20, History Window to 10
- Richer sessions: raise Memory Limit to 60, History Window to 30
- Disable Auto-summarize for manual control

### Streaming TTS

When enabled, the NPC begins speaking the first sentence while the rest of the response is still being generated. This cuts time-to-first-word from ~5–10s to ~3–5s. Enabled in **Settings → TTS**.

---

## NPC Profile Format

```json
{
  "name": "Gareth",
  "system_prompt": "You are Gareth, a grumpy dwarf innkeeper at the Rusty Flagon tavern in the town of Millhaven. You are suspicious of strangers, obsessive about keeping your tavern orderly, and secretly very lonely. You have a soft spot for anyone who compliments your ale. You know local town gossip but don't give information up easily. Keep all responses to 1-2 short sentences. Speak in a gruff, colorful manner.",
  "greeting": "Aye, what do ye want? I'm a busy dwarf.",
  "voice": "voices/en_US-ryan-high.onnx",
  "speaker": 0
}
```

The `speaker` field is only needed for multi-speaker voice models (e.g. `vctk`, `libritts`, `arctic`). The UI auto-detects multi-speaker voices and shows a named dropdown.

---

## Project Structure

```
dnd-npc-ai/
├── server.py              ← FastAPI web server, WebSocket, all API routes
├── pipeline.py            ← STT / LLM / TTS / audio recording / SQLite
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
│   └── conversations.db   ← SQLite (WAL mode), auto-created on first run
├── templates/             ← Jinja2 HTML templates
│   ├── base.html
│   ├── session.html
│   ├── npcs.html
│   ├── campaigns.html
│   ├── campaign.html
│   ├── settings.html
│   ├── faq.html
│   ├── npc_history.html
│   └── partials/
└── static/                ← CSS
```

---

## Environment Variables

These can be set in `~/.bashrc` for permanent configuration. All values can also be changed at runtime via the Settings UI.

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_URL` | `http://192.168.68.71:11434` | Ollama server address |
| `OLLAMA_MODEL` | `gemma2:2b` | LLM model name |
| `WHISPER_MODEL` | `base` | Whisper model size (`base`, `small`, `medium`) |
| `GEMINI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai` | Gemini OpenAI-compat endpoint (override for proxies) |

---

## Latency Reference

| Configuration | Time to first spoken word |
|---|---|
| Pi CPU only, Gemma 2 2B | ~6–10s |
| Windows/Mac GPU + Pi audio, Gemma 2 2B (model warm) | ~5–8s |
| Gemini 2.0 Flash + Pi audio | ~4–6s |
| Any of the above with streaming TTS | ~3–5s |
| With Raspberry Pi AI HAT+ (Hailo-8L NPU) | ~3–4s |

---

## Best Practices

The full FAQ is available at **Settings → FAQ** (or `/faq`) in the running app. Key highlights:

**NPC System Prompts**
- Aim for **100–250 words**. Cover: who they are, how they speak, what they want, what they know, and what they won't reveal.
- Lead with voice and personality, not backstory paragraphs.
- Include 2–3 speech quirks: *"You speak in rhetorical questions. You never curse."*
- Specify what the NPC does *not* know — this prevents confident hallucination.

**Campaign Context**
- Keep it to **3–6 sentences**: setting, current era, world mood. Think of it as the back-cover blurb.
- Do not put NPC-specific secrets or plot details here — it's sent to every NPC on every turn.

**World Knowledge**
- Keep each entry under **20 words**. Facts only — no essays.
- Aim for **under 30 entries** per campaign with a 7B or smaller model.
- NPC-specific lore goes in the **system prompt**, not world entries.

**Audio**
- Use **Push-to-Talk** in noisy rooms; **Auto-detect** for solo/quiet play.
- If auto-detect fires on background noise, raise the **Silence Threshold** in Settings → Audio.

---

## Backup and Restore

Use **Settings → Backup & Restore** to export all campaigns, NPCs, and settings as a JSON file. Import restores from that file; existing records with matching slugs are overwritten. API keys are never exported.

For a full backup including voice files:

```bash
scp -r pi@npcai.local:~/dnd-npc-ai/memory ./backup-memory
scp -r pi@npcai.local:~/dnd-npc-ai/npc_profiles ./backup-profiles
```

---

## Upgrading

```bash
cd ~/dnd-npc-ai
git pull
sudo systemctl restart dnd-npc-ai
```

The database schema auto-migrates on startup — no manual SQL needed.

---

## Roadmap

### Wake Word Detection

Run [OpenWakeWord](https://github.com/dscripka/openWakeWord) passively on the Pi, listening for a per-NPC trigger phrase (e.g. "Hey Gareth"). On detection, the pipeline automatically starts a session for that NPC. A GPIO LED indicates listening/active state without needing a screen.

- OpenWakeWord runs at ~2–5% CPU in passive mode
- Custom wake words can be trained from ~20 audio samples per word
- GPIO button fallback for noisy environments (`RPi.GPIO` or `gpiozero`)

---

### NPC-to-NPC Scene Awareness

When multiple NPCs are active, each has no knowledge of what's being said to the others. A "scene context" object would accumulate recent exchanges across all active NPCs in the same campaign and inject a short summary block into each NPC's context before their turn to respond.

---

### Session Transcript Export

A "Export Transcript" button on the session history page that generates a formatted plain-text or Markdown file, suitable for session notes or archival.

---

### Raspberry Pi AI HAT+ Support

The [Raspberry Pi AI HAT+](https://www.raspberrypi.com/products/ai-hat/) adds a Hailo-8L NPU (13 TOPS) via the Pi 5's PCIe FFC connector. Whisper compiled for the Hailo Model Zoo runs at ~1–2s per transcription, cutting pipeline latency roughly in half.

- Estimated latency with AI HAT+ + streaming TTS + warm GPU: **~2–3s** to first spoken word
- No changes to `server.py` or pipeline logic — only the STT call in `pipeline_service.py` needs rerouting
