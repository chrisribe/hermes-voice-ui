"""
hermes-tablet — Voice UI server for Fire tablet
Tablet records audio → POST here → Whisper STT → Hermes → edge-tts → MP3 back
"""

import asyncio
import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager

from concurrent.futures import ProcessPoolExecutor as _PPE, ThreadPoolExecutor as _TPE
import re as _re

# Dedicated thread pool for CPU-bound tasks (Whisper, Piper, ffmpeg)
# max_workers = cpu_count so STT + TTS + ffmpeg don't starve each other
_cpu_executor = _TPE(max_workers=os.cpu_count() or 4, thread_name_prefix="hermes-cpu")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB hard limit on audio uploads
AUDIO_TMP_DIR = Path("/tmp/hermes-tablet")
AUDIO_TMP_DIR.mkdir(exist_ok=True)

def split_sentences(text: str) -> list:
    """Split response into sentences for streaming TTS."""
    parts = _re.split(r'(?<=[.!?…])\s+', text.strip())
    merged = []
    buf = ""
    for p in parts:
        if not p.strip():
            continue
        buf = (buf + " " + p).strip() if buf else p
        if len(buf.split()) >= 4:
            merged.append(buf)
            buf = ""
    if buf:
        if merged:
            merged[-1] += " " + buf
        else:
            merged.append(buf)
    return merged or [text]


async def tts_stream_sentences(text: str, lang: str = "en"):
    """Yield MP3 bytes sentence-by-sentence for low-latency streaming."""
    import edge_tts
    import tempfile
    voice = TTS_VOICE_FR if lang == "fr" else TTS_VOICE_EN
    for sentence in split_sentences(text):
        if not sentence.strip():
            continue
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            tmp = f.name
        try:
            await edge_tts.Communicate(sentence, voice).save(tmp)
            yield open(tmp, "rb").read()
        finally:
            from pathlib import Path as _P
            _P(tmp).unlink(missing_ok=True)

# Add hermes to path so we can import run_oneshot directly (no subprocess)
HERMES_VENV = "/home/cribe/.hermes/hermes-agent"
if HERMES_VENV not in sys.path:
    sys.path.insert(0, HERMES_VENV)

TTS_VOICE_EN = "en-US-BrianNeural"
TTS_VOICE_FR = "fr-FR-HenriNeural"
WHISPER_MODEL = "base"
WHISPER_WAKE_MODEL = "tiny"  # Faster model just for wake detection
ACK_MP3     = "/tmp/hermes_ack.mp3"

PIPER_VOICES_DIR = Path.home() / ".local/share/piper-voices"
PIPER_VOICE_EN = str(PIPER_VOICES_DIR / "en_US-lessac-medium.onnx")
PIPER_VOICE_FR = str(PIPER_VOICES_DIR / "fr_FR-siwis-medium.onnx")
_piper_en = None
_piper_fr = None

def get_piper(lang: str = "en"):
    global _piper_en, _piper_fr
    from piper.voice import PiperVoice
    if lang == "fr":
        if _piper_fr is None:
            _piper_fr = PiperVoice.load(PIPER_VOICE_FR)
        return _piper_fr
    else:
        if _piper_en is None:
            _piper_en = PiperVoice.load(PIPER_VOICE_EN)
        return _piper_en

FRENCH_WORDS = {"je","tu","il","elle","nous","vous","ils","elles","le","la","les",
                "un","une","des","est","sont","avec","pour","dans","sur","pas","que",
                "qui","quoi","comment","pourquoi","bonjour","merci","oui","non"}

def detect_lang(text: str) -> str:
    words = set(text.lower().split())
    return "fr" if len(words & FRENCH_WORDS) >= 2 else "en"


def _ffmpeg_to_wav(audio_path: str, wav_path: str, timeout: int = 30) -> subprocess.CompletedProcess:
    """Run ffmpeg to convert audio to 16kHz mono WAV. Always call from executor."""
    return subprocess.run(
        ["ffmpeg", "-y", "-i", audio_path, "-ar", "16000", "-ac", "1", "-f", "wav", wav_path],
        capture_output=True, timeout=timeout
    )

_whisper_model = None
_whisper_wake_model = None


def get_whisper():
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        _whisper_model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    return _whisper_model


def get_whisper_wake():
    global _whisper_wake_model
    if _whisper_wake_model is None:
        from faster_whisper import WhisperModel
        _whisper_wake_model = WhisperModel(WHISPER_WAKE_MODEL, device="cpu", compute_type="int8")
    return _whisper_wake_model


async def tts_to_file(text: str, out_path: str, lang: str = "en"):
    """Piper TTS -> MP3 via ffmpeg pipe (no temp WAV file). Falls back to edge-tts on error."""
    loop = asyncio.get_running_loop()
    try:
        def _piper_synth():
            import wave, io, numpy as np
            voice = get_piper(lang)
            buf = io.BytesIO()
            wf = None
            for chunk in voice.synthesize(text):
                pcm = (chunk.audio_float_array * 32767).astype(np.int16).tobytes()
                if wf is None:
                    wf = wave.open(buf, 'wb')
                    wf.setnchannels(chunk.sample_channels)
                    wf.setsampwidth(chunk.sample_width)
                    wf.setframerate(chunk.sample_rate)
                wf.writeframes(pcm)
            if wf: wf.close()
            # Pipe WAV bytes directly into ffmpeg stdin - no temp file needed
            proc = subprocess.run(
                ['ffmpeg', '-y', '-f', 'wav', '-i', 'pipe:0',
                 '-codec:a', 'libmp3lame', '-q:a', '4', out_path],
                input=buf.getvalue(), capture_output=True, timeout=8
            )
            if proc.returncode != 0:
                raise RuntimeError(f'ffmpeg failed: {proc.stderr.decode()}')
        await loop.run_in_executor(_cpu_executor, _piper_synth)
    except Exception as e:
        print(f"Piper failed ({e}), falling back to edge-tts", flush=True)
        import edge_tts
        voice_name = TTS_VOICE_FR if lang == "fr" else TTS_VOICE_EN
        await asyncio.wait_for(
            edge_tts.Communicate(text, voice_name).save(out_path),
            timeout=8.0
        )


# Add hermes source to path for in-process calls (no subprocess overhead)
import sys as _sys
_HERMES_SRC = "/home/cribe/GitRepos/hermes-agent"
if _HERMES_SRC not in _sys.path:
    _sys.path.insert(0, _HERMES_SRC)

# Persistent AIAgent instance — initialized once at startup, reused every request
# This mirrors how the gateway works: one long-lived agent loop, no startup cost per turn
_agent = None
_agent_lock = asyncio.Lock()  # module-level, no race condition

def _get_agent_sync():
    """Synchronous agent init — called from run_in_executor only."""
    global _agent
    if _agent is not None:
        return _agent
    import threading
    _init_lock = getattr(_get_agent_sync, '_lock', None)
    if _init_lock is None:
        _get_agent_sync._lock = threading.Lock()
        _init_lock = _get_agent_sync._lock
    with _init_lock:
        if _agent is not None:
            return _agent
        print("⚙️  Initializing persistent Hermes agent...", flush=True)
        from hermes_cli.config import load_config
        from hermes_cli.runtime_provider import resolve_runtime_provider
        from hermes_cli.fallback_config import get_fallback_chain
        from run_agent import AIAgent
        import os

        cfg = load_config()

        # Allow overriding provider via env (e.g. TABLET_PROVIDER=groq for low-latency)
        tablet_provider = os.environ.get("TABLET_PROVIDER", "").strip().lower()
        tablet_model   = os.environ.get("TABLET_MODEL", "").strip()

        if tablet_provider and tablet_provider in cfg.get("providers", {}):
            prov_cfg = cfg["providers"][tablet_provider]
            api_key  = os.environ.get(prov_cfg.get("key_env", ""), "")
            runtime  = {
                "provider": tablet_provider,
                "base_url": prov_cfg.get("base_url", ""),
                "api_key":  api_key,
                "api_mode": prov_cfg.get("api_mode", "openai"),
                "credential_pool": None,
            }
            cfg_model = tablet_model or prov_cfg.get("default_model", "")
            print(f"🔀  Tablet using provider override: {tablet_provider} / {cfg_model}", flush=True)
        else:
            model_cfg = cfg.get("model") or {}
            if isinstance(model_cfg, str):
                cfg_model = model_cfg
                cfg_provider = ""
            else:
                cfg_model = model_cfg.get("default") or model_cfg.get("model") or ""
                cfg_provider = str(model_cfg.get("provider") or "").strip().lower()
            runtime = resolve_runtime_provider(
                requested=cfg_provider or None,
                target_model=cfg_model or None,
            )

        _fb = get_fallback_chain(cfg)

        agent = AIAgent(
            api_key=runtime.get("api_key"),
            base_url=runtime.get("base_url"),
            provider=runtime.get("provider"),
            api_mode=runtime.get("api_mode"),
            model=cfg_model,
            quiet_mode=True,
            platform="cli",
            credential_pool=runtime.get("credential_pool"),
            fallback_model=_fb or None,
        )
        agent.suppress_status_output = True
        agent.stream_delta_callback = None
        agent.tool_gen_callback = None
        _agent = agent
        print("✅  Hermes agent ready (persistent)", flush=True)
        return _agent


def ask_hermes(text: str) -> str:
    """Send a message to the persistent AIAgent — called from run_in_executor."""
    VOICE_PREFIX = (
        "[Voice assistant mode: keep ALL replies under 80 words, "
        "plain conversational language, no markdown, no lists. "
        "If you need to give a long answer, summarize and offer to elaborate.] "
    )
    try:
        agent = _get_agent_sync()
        result = agent.run_conversation(VOICE_PREFIX + text)
        reply = (result.get("final_response") or "").strip() or "Sorry, no response."
        # Hard cap: never send more than 100 words to TTS regardless of model compliance
        words = reply.split()
        if len(words) > 100:
            reply = " ".join(words[:100]) + "…"
        return reply
    except Exception as e:
        print(f"❌ ask_hermes error: {e}", flush=True)
        return "Sorry, something went wrong."


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up Whisper at startup
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(_cpu_executor, get_whisper)
    print("✅  Whisper ready")
    await loop.run_in_executor(_cpu_executor, get_whisper_wake)
    print("✅  Whisper tiny (wake) ready")
    await loop.run_in_executor(_cpu_executor, lambda: get_piper("en"))
    print("✅  Piper EN ready")
    await loop.run_in_executor(_cpu_executor, lambda: get_piper("fr"))
    print("✅  Piper FR ready")
    # Pre-generate acknowledgment audio
    await tts_to_file("On it.", ACK_MP3)
    print("✅  Ack audio ready")
    yield


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/", response_class=HTMLResponse)
async def root():
    return (Path("static/index.html")).read_text()


@app.get("/ack.mp3")
async def serve_ack():
    """Instant acknowledgment audio — served immediately on voice submit."""
    return FileResponse(ACK_MP3, media_type="audio/mpeg")


WAKE_WORDS = {"hey bob", "allo bob", "allô bob", "bonjour bob", "salut bob", "a bob", "hé bob"}

@app.post("/wake")
async def wake(audio: UploadFile = File(...)):
    """Lightweight wake word check — STT only, no Hermes call."""
    audio_bytes = await audio.read()
    ct = audio.content_type or ""
    suffix = ".ogg" if "ogg" in ct else ".mp4" if "mp4" in ct else ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(audio_bytes)
        audio_path = f.name

    wav_path = audio_path + ".wav"
    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(_cpu_executor, lambda: _ffmpeg_to_wav(audio_path, wav_path, timeout=10))
        if result.returncode != 0:
            return {"transcript": "", "triggered": False}

        # Silence detection — skip Whisper if audio is too quiet
        audio_np = np.frombuffer(open(wav_path, "rb").read()[44:], dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(audio_np ** 2))) if len(audio_np) > 0 else 0
        if rms < 200:  # near-silence threshold
            return {"transcript": "", "triggered": False, "silent": True}

        loop = asyncio.get_running_loop()
        wm = get_whisper_wake()  # Use tiny model — ~4x faster
        # Try English first (prevents tiny model hallucinating Chinese/random languages)
        segments, _ = await loop.run_in_executor(_cpu_executor, lambda: wm.transcribe(wav_path, beam_size=1, language="en"))
        text = " ".join(s.text.strip() for s in segments).strip().lower()
        triggered = any(w in text for w in WAKE_WORDS)
        # If not triggered, try French (for "Allô Bob" etc.)
        if not triggered:
            segments_fr, _ = await loop.run_in_executor(_cpu_executor, lambda: wm.transcribe(wav_path, beam_size=1, language="fr"))
            text_fr = " ".join(s.text.strip() for s in segments_fr).strip().lower()
            if any(w in text_fr for w in WAKE_WORDS):
                triggered = True
                text = text_fr

        return {"transcript": text, "triggered": triggered}
    finally:
        for p in [audio_path, wav_path]:
            Path(p).unlink(missing_ok=True)


@app.post("/ask")
async def ask(audio: UploadFile = File(...)):
    """Receive WebM/OGG audio from browser, transcribe, ask Hermes, return MP3."""
    # Size guard
    audio_bytes = await audio.read(MAX_UPLOAD_BYTES + 1)
    if len(audio_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio file too large (max 10 MB)")

    ct = audio.content_type or ""
    suffix = ".ogg" if "ogg" in ct else ".mp4" if "mp4" in ct else ".webm"
    uid = uuid.uuid4().hex
    audio_path = str(AUDIO_TMP_DIR / f"{uid}{suffix}")
    wav_path   = str(AUDIO_TMP_DIR / f"{uid}.wav")
    mp3_path   = str(AUDIO_TMP_DIR / f"{uid}.mp3")

    with open(audio_path, "wb") as f:
        f.write(audio_bytes)

    try:
        # Convert to WAV via ffmpeg (in executor - non-blocking)
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(_cpu_executor, lambda: _ffmpeg_to_wav(audio_path, wav_path))
        if result.returncode != 0:
            raise HTTPException(status_code=500, detail=f"ffmpeg failed: {result.stderr.decode()}")

        wm = get_whisper()
        segments, _ = await loop.run_in_executor(_cpu_executor, lambda: wm.transcribe(wav_path, beam_size=5,
            initial_prompt="git-mem, Hermes, Zelda, skill, memory, tool, reminder"))
        text = " ".join(s.text.strip() for s in segments).strip()
        if not text:
            return {"transcript": "", "response": "I didn't catch that, try again.", "audio_url": None}

        # Ask Hermes
        import time as _time
        t0 = _time.time()
        response = await loop.run_in_executor(None, ask_hermes, text)
        t1 = _time.time()
        print(f"⏱  STT+hermes: {t1-t0:.2f}s | transcript={repr(text[:60])} | response={repr(response[:60])}", flush=True)

        # TTS → MP3
        lang = detect_lang(text)
        await tts_to_file(response, mp3_path, lang=lang)
        t2 = _time.time()
        print(f"⏱  TTS: {t2-t1:.2f}s | total: {t2-t0:.2f}s", flush=True)

        # Move to stable name for serving
        mp3_final = str(AUDIO_TMP_DIR / f"reply_{uid}.mp3")
        Path(mp3_path).rename(mp3_final)

        return {
            "transcript": text,
            "response": response,
            "audio_url": f"/audio/{Path(mp3_final).name}"
        }

    finally:
        for p in [audio_path, wav_path, mp3_path]:
            Path(p).unlink(missing_ok=True)




@app.post("/ask-stream")
async def ask_stream(audio: UploadFile = File(...)):
    """
    Streaming endpoint: returns JSON metadata line then raw MP3 chunks per sentence.
    First audio chunk arrives ~1s after STT, before full response is synthesized.
    Protocol: lines prefixed J: = JSON meta, A: + 4-byte big-endian length + MP3 bytes.
    """
    audio_bytes = await audio.read()
    ct = audio.content_type or ""
    suffix = ".ogg" if "ogg" in ct else ".mp4" if "mp4" in ct else ".webm"
    import tempfile as _tf
    with _tf.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(audio_bytes)
        audio_path = f.name

    wav_path = audio_path + ".wav"
    try:
        loop2 = asyncio.get_running_loop()
        result = await loop2.run_in_executor(_cpu_executor, lambda: _ffmpeg_to_wav(audio_path, wav_path))
        if result.returncode != 0:
            raise HTTPException(500, "ffmpeg failed")

        loop = asyncio.get_running_loop()
        wm = get_whisper()
        segments, _ = await loop.run_in_executor(None, lambda: wm.transcribe(wav_path, beam_size=1))
        text = " ".join(s.text.strip() for s in segments).strip()
        if not text:
            raise HTTPException(400, "No speech detected")

        response = await loop.run_in_executor(None, ask_hermes, text)
        lang = detect_lang(text)

        import json as _json
        async def _generate():
            meta = _json.dumps({"transcript": text, "response": response})
            yield b"J:" + meta.encode() + b"\n"
            async for chunk in tts_stream_sentences(response, lang=lang):
                size = len(chunk).to_bytes(4, "big")
                yield b"A:" + size + chunk

        return StreamingResponse(_generate(), media_type="application/octet-stream")
    finally:
        for p in [audio_path, wav_path]:
            from pathlib import Path as _P2
            _P2(p).unlink(missing_ok=True)

@app.post("/ask-text")
async def ask_text(body: dict):
    """Text-only path for typing queries."""
    text = (body.get("text") or "").strip()
    if not text:
        raise HTTPException(400, "No text")

    loop = asyncio.get_running_loop()
    response = await loop.run_in_executor(None, ask_hermes, text)

    lang = detect_lang(text)
    uid = uuid.uuid4().hex
    mp3_path = str(AUDIO_TMP_DIR / f"reply_{uid}.mp3")
    await tts_to_file(response, mp3_path, lang=lang)

    return {
        "transcript": text,
        "response": response,
        "audio_url": f"/audio/{Path(mp3_path).name}"
    }


@app.get("/audio/{filename}")
async def serve_audio(filename: str):
    # Sanitize: strip any directory components, enforce .mp3, must be within AUDIO_TMP_DIR
    safe_name = Path(filename).name  # strips ../../ etc.
    if not safe_name.endswith(".mp3"):
        raise HTTPException(404)
    path = AUDIO_TMP_DIR / safe_name
    # Resolve and verify it's still inside our dir (symlink safety)
    try:
        resolved = path.resolve()
        resolved.relative_to(AUDIO_TMP_DIR.resolve())
    except ValueError:
        raise HTTPException(404)
    if not resolved.exists():
        raise HTTPException(404)
    return FileResponse(resolved, media_type="audio/mpeg")
