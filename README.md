# hermes-voice-ui

A local voice assistant web UI for [Hermes Agent](https://github.com/NousResearch/hermes-agent), designed for tablet/touch devices. Browser-based mic-tap-to-talk with fast local STT (Whisper) and TTS (Piper), routed through a persistent Hermes agent session.

## Features

- Tap-to-talk web UI (works on Fire tablet, phone, any browser)
- Local STT via faster-whisper (~1.3s, base model)
- Local TTS via Piper (~0.8s, EN + FR voices)
- Persistent Hermes agent session (memory, tools, context across queries)
- ~2.5-3.5s round-trip latency on a mid-range home server (4-core CPU)
- Bilingual EN/FR voice support
- Cloudflare Tunnel compatible (no port forwarding needed)

## Architecture

Tablet browser -> FastAPI/uvicorn (:8766) -> faster-whisper (STT) -> Hermes agent -> Piper + ffmpeg (TTS -> MP3)

## Requirements

- Python 3.10+
- ffmpeg (`apt install ffmpeg`)
- Hermes Agent CLI (https://hermes-agent.nousresearch.com/docs)
- Piper voice models (see below)

## Installation

```
git clone https://github.com/chrisribe/hermes-voice-ui
cd hermes-voice-ui
pip install -r requirements.txt
```

### Piper voice models

Download from https://huggingface.co/rhasspy/piper-voices to `~/.local/share/piper-voices/`:
- `en_US-lessac-medium.onnx` + `.json`
- `fr_FR-siwis-medium.onnx` + `.json` (optional, for French)

## Configuration

Create a `.env` file (never commit it):

```
TABLET_PROVIDER=openrouter
TABLET_MODEL=google/gemini-flash-lite-1.5
OPENROUTER_API_KEY=sk-or-...
```

Hermes must also be configured via `hermes config` or `~/.hermes/config.yaml`.

## Running

```
uvicorn main:app --host 0.0.0.0 --port 8766
```

Or expose via Cloudflare Tunnel:
```
cloudflared tunnel --url http://localhost:8766
```

## Systemd service

Edit `hermes-tablet.service` (update paths + env vars), then:
```
cp hermes-tablet.service ~/.config/systemd/user/hermes-voice-ui.service
systemctl --user enable --now hermes-voice-ui
```

## Performance (4-core Intel i5)

| Component | Latency |
|-----------|---------|
| Whisper STT (base) | ~1.3s |
| Hermes + LLM (Gemini Flash / OpenRouter) | ~1.0-1.5s |
| Piper TTS + ffmpeg | ~0.8s |
| **Total round-trip** | **~2.5-3.5s** |

## License

MIT
