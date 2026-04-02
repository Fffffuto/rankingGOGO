import asyncio
import json
import os
import random
import tempfile
import uuid
from pathlib import Path
from typing import AsyncGenerator

import librosa
import numpy as np
import soundfile as sf
import yt_dlp
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from scipy import signal

app = FastAPI(title="EDM Converter")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TEMP_DIR = Path(tempfile.gettempdir()) / "edm_converter"
TEMP_DIR.mkdir(exist_ok=True)

jobs: dict[str, dict] = {}

GENRES = {
    "house": {
        "name": "House",
        "emoji": "🏠",
        "bpm": 125,
        "description": "Warm bass, 4/4 beat",
        "color": "#ff6b35",
    },
    "techno": {
        "name": "Techno",
        "emoji": "⚙️",
        "bpm": 140,
        "description": "Industrial, hard kick",
        "color": "#7b2fff",
    },
    "dnb": {
        "name": "Drum & Bass",
        "emoji": "🥁",
        "bpm": 174,
        "description": "Fast breakbeat, heavy bass",
        "color": "#00d4ff",
    },
    "trance": {
        "name": "Trance",
        "emoji": "✨",
        "bpm": 138,
        "description": "Euphoric, melodic",
        "color": "#ff2d87",
    },
    "dubstep": {
        "name": "Dubstep",
        "emoji": "💥",
        "bpm": 140,
        "description": "Wobble bass, heavy drops",
        "color": "#39ff14",
    },
    "electro": {
        "name": "Electro",
        "emoji": "⚡",
        "bpm": 128,
        "description": "Synth leads, electro bass",
        "color": "#ffdd00",
    },
    "progressive": {
        "name": "Progressive",
        "emoji": "🌊",
        "bpm": 128,
        "description": "Deep, melodic journey",
        "color": "#00ffcc",
    },
    "random": {
        "name": "おまかせ",
        "emoji": "🎲",
        "bpm": None,
        "description": "AIが自動選択",
        "color": "#ffffff",
    },
}

GENRE_PARAMS = {
    "house": {
        "target_bpm": 125,
        "bass_boost_db": 4,
        "bass_freq": 200,
        "reverb_size": 0.4,
        "reverb_decay": 4.0,
        "high_pass_freq": None,
        "distortion": 0.0,
        "stereo_width": 1.2,
    },
    "techno": {
        "target_bpm": 140,
        "bass_boost_db": 6,
        "bass_freq": 150,
        "reverb_size": 0.2,
        "reverb_decay": 2.0,
        "high_pass_freq": 60,
        "distortion": 0.3,
        "stereo_width": 1.0,
    },
    "dnb": {
        "target_bpm": 174,
        "bass_boost_db": 8,
        "bass_freq": 180,
        "reverb_size": 0.15,
        "reverb_decay": 1.5,
        "high_pass_freq": None,
        "distortion": 0.1,
        "stereo_width": 1.3,
    },
    "trance": {
        "target_bpm": 138,
        "bass_boost_db": 3,
        "bass_freq": 120,
        "reverb_size": 0.8,
        "reverb_decay": 6.0,
        "high_pass_freq": 80,
        "distortion": 0.0,
        "stereo_width": 1.5,
    },
    "dubstep": {
        "target_bpm": 140,
        "bass_boost_db": 10,
        "bass_freq": 250,
        "reverb_size": 0.3,
        "reverb_decay": 3.0,
        "high_pass_freq": None,
        "distortion": 0.5,
        "stereo_width": 1.2,
    },
    "electro": {
        "target_bpm": 128,
        "bass_boost_db": 5,
        "bass_freq": 160,
        "reverb_size": 0.25,
        "reverb_decay": 2.5,
        "high_pass_freq": 70,
        "distortion": 0.2,
        "stereo_width": 1.1,
    },
    "progressive": {
        "target_bpm": 128,
        "bass_boost_db": 4,
        "bass_freq": 140,
        "reverb_size": 0.6,
        "reverb_decay": 5.0,
        "high_pass_freq": 60,
        "distortion": 0.0,
        "stereo_width": 1.6,
    },
}


class ConvertRequest(BaseModel):
    url: str
    genre: str


# ── Audio processing helpers ───────────────────────────────────────────────

def butter_filter(y: np.ndarray, sr: int, cutoff: float, btype: str, order: int = 4) -> np.ndarray:
    nyq = sr / 2
    normal_cutoff = float(np.clip(cutoff / nyq, 0.001, 0.999))
    b, a = signal.butter(order, normal_cutoff, btype=btype, analog=False)
    if y.ndim == 2:
        return np.array([signal.lfilter(b, a, y[i]) for i in range(y.shape[0])])
    return signal.lfilter(b, a, y)


def add_reverb(y: np.ndarray, sr: int, room_size: float = 0.3, decay: float = 4.0) -> np.ndarray:
    ir_length = int(sr * room_size)
    t = np.linspace(0, room_size, ir_length)
    rng = np.random.default_rng(42)
    ir = rng.standard_normal(ir_length) * np.exp(-t * (10.0 / max(decay, 0.1)))
    ir[0] = 1.0
    ir /= np.max(np.abs(ir)) + 1e-8

    wet_mix = 0.3
    if y.ndim == 2:
        wet = np.array([
            signal.fftconvolve(y[i], ir)[: y.shape[1]]
            for i in range(y.shape[0])
        ])
    else:
        wet = signal.fftconvolve(y, ir)[: len(y)]

    return (1.0 - wet_mix) * y + wet_mix * wet


def add_distortion(y: np.ndarray, amount: float = 0.3) -> np.ndarray:
    if amount <= 0:
        return y
    gain = 1.0 + amount * 10.0
    return np.tanh(y * gain) / np.tanh(gain)


def stereo_widen(y: np.ndarray, width: float = 1.2) -> np.ndarray:
    if y.ndim != 2 or y.shape[0] != 2:
        return y
    mid = (y[0] + y[1]) / 2.0
    side = (y[0] - y[1]) / 2.0 * width
    return np.array([mid + side, mid - side])


def normalize_audio(y: np.ndarray, target_db: float = -1.5) -> np.ndarray:
    peak = np.max(np.abs(y))
    if peak > 0:
        target_linear = 10 ** (target_db / 20.0)
        return y * (target_linear / peak)
    return y


# ── Conversion pipeline ────────────────────────────────────────────────────

async def convert_audio(job_id: str, url: str, genre: str) -> None:
    queue: asyncio.Queue = jobs[job_id]["queue"]
    output_dir = TEMP_DIR / job_id
    output_dir.mkdir(exist_ok=True)

    async def progress(step: str, percent: int, message: str) -> None:
        await queue.put({"step": step, "percent": percent, "message": message})

    try:
        # ── Step 1: Download ──────────────────────────────────────────────
        await progress("download", 5, "YouTubeから音声をダウンロード中...")

        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": str(output_dir / "raw.%(ext)s"),
            "postprocessors": [{
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }],
            "quiet": True,
            "no_warnings": True,
        }

        loop = asyncio.get_running_loop()

        def _download() -> str:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                return info.get("title", "Unknown") if info else "Unknown"

        title = await loop.run_in_executor(None, _download)

        wav_files = list(output_dir.glob("*.wav"))
        if not wav_files:
            raise RuntimeError("ダウンロード失敗：音声ファイルが見つかりません")
        raw_path = wav_files[0]

        await progress("download", 25, f"ダウンロード完了: {title[:50]}")

        # ── Resolve random genre ──────────────────────────────────────────
        if genre == "random":
            genre = random.choice(list(GENRE_PARAMS.keys()))
            await progress("analyze", 28, f"ジャンル自動選択: {GENRES[genre]['name']}")

        params = GENRE_PARAMS[genre]

        # ── Step 2: BPM analysis ──────────────────────────────────────────
        await progress("analyze", 32, "BPMを解析中...")

        def _load_audio():
            y, sr = librosa.load(str(raw_path), sr=44100, mono=False)
            if y.ndim == 1:
                y = np.array([y, y])
            y_mono = librosa.to_mono(y)
            tempo, _ = librosa.beat.beat_track(y=y_mono, sr=sr)
            detected_bpm = float(np.atleast_1d(tempo)[0])
            return y, sr, detected_bpm

        y, sr, detected_bpm = await loop.run_in_executor(None, _load_audio)
        await progress("analyze", 50, f"BPM検出: {detected_bpm:.1f} → {params['target_bpm']} BPM")

        # ── Step 3: Apply effects ─────────────────────────────────────────
        await progress("effects", 55, "テンポ調整中...")

        def _apply_effects():
            target_bpm = params["target_bpm"]
            stretch_rate = float(np.clip(target_bpm / max(detected_bpm, 40.0), 0.5, 2.0))

            y_stretched = np.array([
                librosa.effects.time_stretch(y[i], rate=stretch_rate)
                for i in range(y.shape[0])
            ])

            # Bass boost (low shelf)
            bass_cutoff = params["bass_freq"]
            bass_gain = 10 ** (params["bass_boost_db"] / 20.0)
            y_bass = butter_filter(y_stretched, sr, bass_cutoff, "low", order=2)
            y_high = butter_filter(y_stretched, sr, bass_cutoff, "high", order=2)
            y_eq = y_bass * bass_gain + y_high

            # High-pass (remove sub-rumble)
            if params.get("high_pass_freq"):
                y_eq = butter_filter(y_eq, sr, params["high_pass_freq"], "high", order=2)

            # Distortion
            if params.get("distortion", 0.0) > 0:
                y_eq = add_distortion(y_eq, params["distortion"])

            # Reverb
            y_verb = add_reverb(y_eq, sr,
                                room_size=params["reverb_size"],
                                decay=params["reverb_decay"])

            # Stereo widening
            y_wide = stereo_widen(y_verb, params.get("stereo_width", 1.0))

            return normalize_audio(y_wide, target_db=-1.5), sr

        y_final, sr = await loop.run_in_executor(None, _apply_effects)
        await progress("effects", 75, "エフェクト適用完了")

        # ── Step 4: Export ────────────────────────────────────────────────
        await progress("export", 80, "MP3に書き出し中...")

        output_wav = output_dir / "output.wav"
        output_mp3 = output_dir / "output.mp3"
        safe_title = "".join(c for c in title if c.isalnum() or c in " _-")[:50]
        filename = f"{safe_title}_{genre}.mp3"

        def _export():
            sf.write(str(output_wav), y_final.T, sr, subtype="PCM_16")
            from pydub import AudioSegment
            audio = AudioSegment.from_wav(str(output_wav))
            audio.export(
                str(output_mp3),
                format="mp3",
                bitrate="320k",
                tags={
                    "title": f"{title} [EDM - {GENRES[genre]['name']}]",
                    "artist": "EDM Converter",
                },
            )

        await loop.run_in_executor(None, _export)

        output_wav.unlink(missing_ok=True)
        raw_path.unlink(missing_ok=True)

        jobs[job_id]["status"] = "done"
        jobs[job_id]["output_path"] = str(output_mp3)
        jobs[job_id]["filename"] = filename

        await progress("done", 100,
                       f"変換完了！{GENRES[genre]['name']}スタイルのEDMが完成しました")

    except Exception as exc:
        jobs[job_id]["status"] = "error"
        await queue.put({"error": str(exc)})


# ── API endpoints ──────────────────────────────────────────────────────────

@app.get("/genres")
async def get_genres():
    return {"genres": GENRES}


@app.post("/convert")
async def create_conversion(request: ConvertRequest, background_tasks: BackgroundTasks):
    if request.genre not in GENRES:
        raise HTTPException(status_code=400, detail=f"不明なジャンル: {request.genre}")

    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "status": "pending",
        "queue": asyncio.Queue(),
        "output_path": None,
        "filename": None,
    }

    background_tasks.add_task(convert_audio, job_id, request.url, request.genre)
    return {"job_id": job_id}


@app.get("/progress/{job_id}")
async def get_progress(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    async def event_stream() -> AsyncGenerator[str, None]:
        queue: asyncio.Queue = jobs[job_id]["queue"]
        while True:
            try:
                data = await asyncio.wait_for(queue.get(), timeout=120.0)
                yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                if data.get("percent") == 100 or "error" in data:
                    break
            except asyncio.TimeoutError:
                yield "data: {\"heartbeat\": true}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.get("/download/{job_id}")
async def download_file(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]
    if job["status"] != "done":
        raise HTTPException(status_code=400, detail="変換がまだ完了していません")

    output_path = job.get("output_path")
    if not output_path or not Path(output_path).exists():
        raise HTTPException(status_code=404, detail="ファイルが見つかりません")

    return FileResponse(
        path=output_path,
        filename=job["filename"],
        media_type="audio/mpeg",
    )


@app.get("/")
async def serve_frontend():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
