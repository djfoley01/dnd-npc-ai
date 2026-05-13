#!/usr/bin/env python3
"""
Pre-download all models used by the DM Console so first launch is instant.

  python setup_models.py              # download Whisper STT + all voices
  python setup_models.py --whisper    # Whisper only
  python setup_models.py --voices     # voices only

Set WHISPER_MODEL env var to override the default (e.g. WHISPER_MODEL=small).
"""

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

_BASE = Path(__file__).parent
VOICES_DIR = _BASE / "voices"
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base")

PIPER_INDEX_URL = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/voices.json"
)
PIPER_BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"

# Voices downloaded on first setup. Add any Piper voice stem here to include it.
DEFAULT_VOICES = [
    "en_GB-cori-high",
    "en_GB-alba-medium",
    "en_GB-northern_english_male-medium",
    "en_GB-alan-medium",
    "en_US-lessac-high",
    "en_US-libritts-high",
    "en_US-ryan-high"
]


# ─── Whisper ──────────────────────────────────────────────────────────────────

def download_whisper():
    print(f"\n[Whisper] Downloading model '{WHISPER_MODEL}' (this may take a minute)...")
    try:
        from faster_whisper import WhisperModel
        WhisperModel(WHISPER_MODEL, device="cpu")
        print(f"[Whisper] ✓ '{WHISPER_MODEL}' ready.\n")
    except ImportError:
        print("[Whisper] faster-whisper not installed — run: pip install faster-whisper", file=sys.stderr)
        sys.exit(1)


# ─── Piper voices ─────────────────────────────────────────────────────────────

def _fetch_index() -> dict:
    print("[Voices] Fetching Piper voices index...")
    with urllib.request.urlopen(PIPER_INDEX_URL, timeout=30) as resp:
        return json.loads(resp.read())


def _download_file(url: str, dest: Path):
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        def _progress(block, block_size, total):
            if total > 0:
                pct = min(block * block_size * 100 // total, 100)
                print(f"\r    {pct:3d}%", end="", flush=True)

        urllib.request.urlretrieve(url, tmp, reporthook=_progress)
        print()
        tmp.rename(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def download_voices():
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    index = _fetch_index()

    # Build the full list: DEFAULT_VOICES + anything already installed
    installed_stems = {p.stem for p in VOICES_DIR.glob("*.onnx")}
    all_stems = list(dict.fromkeys(DEFAULT_VOICES + sorted(installed_stems)))

    print(f"[Voices] {len(all_stems)} voice(s) to check.\n")

    for stem in all_stems:
        print(f"  Voice: {stem}")

        if stem not in index:
            print(f"    ⚠  Not found in Piper index — skipping.\n")
            continue

        files = index[stem].get("files", {})
        wanted_exts = {".onnx", ".json"}  # .onnx and .onnx.json

        for rel_path, file_info in files.items():
            suffix = Path(rel_path).suffix
            name = Path(rel_path).name
            if suffix not in wanted_exts:
                continue

            dest = VOICES_DIR / name
            if dest.exists():
                # Quick size check — re-download if size doesn't match
                expected = file_info.get("size_bytes", 0)
                if expected and dest.stat().st_size == expected:
                    print(f"    ✓ {name} (already up to date)")
                    continue
                print(f"    ↻ {name} (size mismatch — re-downloading)")
            else:
                print(f"    ↓ {name}")

            url = f"{PIPER_BASE_URL}/{rel_path}"
            try:
                _download_file(url, dest)
                print(f"    ✓ {name}")
            except Exception as exc:
                print(f"    ✗ Failed: {exc}")

        print()


# ─── Entry point ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Pre-download DM Console models (Whisper STT + Piper voices)"
    )
    parser.add_argument("--whisper", action="store_true", help="Download Whisper model only")
    parser.add_argument("--voices", action="store_true", help="Download Piper voices only")
    args = parser.parse_args()

    do_all = not args.whisper and not args.voices

    if do_all or args.whisper:
        download_whisper()

    if do_all or args.voices:
        download_voices()

    print("Done.")


if __name__ == "__main__":
    main()
