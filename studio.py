import asyncio
import csv
import hashlib
import json
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import wave
import numpy as np
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent
PORT = 47831
ADDRESS = f"127.0.0.1:{PORT}"
RESEARCH = ROOT / "repos/SnapUGC_Engagement/ECR_inference"
sys.path.insert(0, str(ROOT / "repos/OpenCut-AI/services/ai-backend"))
os.environ.update(OPENCUTAI_AI_LLM_BACKEND="ollama", OPENCUTAI_OLLAMA_DEFAULT_MODEL="llama3.2:latest",
                  OPENCUTAI_OLLAMA_URL="http://127.0.0.1:11434")
from app.models.engagement import ScoreClipRequest, _grade_for_score
from app.services.engagement.scorer import engagement_scorer, face_presence_analyzer, hook_analyzer
from faster_whisper import WhisperModel

WHISPER = ROOT / "models/whisper-small"
MAX_DURATION = 120 * 60
MAX_BYTES = 3_000_000_000
SECTION_SECONDS = 180
busy = threading.Lock()
speech_model = None


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


with (RESEARCH / "submission_baseline.csv").open() as table:
    predictions = {row["Id"]: float(row["ECR"]) for row in csv.DictReader(table)}
samples = {digest(p): predictions[p.stem] for p in (RESEARCH / "dataset/test_videos").glob("*.mp4")
           if p.stem in predictions}


def run(args, **kwargs):
    return subprocess.run(args, check=True, capture_output=True, timeout=180, **kwargs).stdout


def inspect_video(path):
    try:
        info = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-show_format",
                               "-of", "json", path]))
        duration = float(info["format"]["duration"])
        stream = next(s for s in info["streams"] if s["codec_type"] == "video"
                      and not s.get("disposition", {}).get("attached_pic"))
        if not (math.isfinite(duration) and duration > 0):
            raise ValueError()
    except (KeyError, ValueError, StopIteration, subprocess.CalledProcessError):
        raise ValueError("Choose a readable video file.")
    if duration > MAX_DURATION:
        raise ValueError("Choose a video up to 120 minutes long.")
    return duration, any(s["codec_type"] == "audio" for s in info["streams"]), stream


def score(path, engine):
    duration, audio, stream = inspect_video(path)
    metadata = f'{stream["width"]} × {stream["height"]}  ·  {duration:.1f} s'
    baseline = samples.get(digest(path))
    if engine != "opencut" and baseline is not None:
        return dict(engine="SnapUGC", value=round(100 * baseline, 2), unit="% ECR", meta=metadata,
                    reason="This file matches a bundled validation clip byte for byte. The result is the authors’ published engagement continuation prediction.", signals={}, notes=[])
    if engine == "snap":
        raise ValueError("This file has no published SnapUGC result. Choose Automatic or OpenCut AI to score it.")
    if duration > SECTION_SECONDS:
        return score_long_video(path, duration, audio, metadata, stream["index"])
    return score_section(path, duration, audio, metadata, engine)


def score_long_video(path, duration, audio, metadata, video_index):
    # Keep OpenCut's decoded samples, embeddings and transcript bounded per invocation.
    # Equal-length sections avoid an extremely short last section at a boundary.
    count = math.ceil(duration / SECTION_SECONDS)
    length = duration / count
    reports = []
    for index in range(count):
        with tempfile.TemporaryDirectory(dir=path.parent) as work:
            part = Path(work) / "section.mkv"
            run(["ffmpeg", "-v", "error", "-ss", str(index * length), "-i", path,
                 "-t", str(length), "-map", f"0:{video_index}", "-map", "0:a:0?",
                 "-vf", "scale=w='min(iw,960)':h='min(ih,960)':force_original_aspect_ratio=decrease:force_divisible_by=2",
                 "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                 "-c:a", "pcm_s16le", "-ac", "1", "-ar", "16000", part])
            part_duration, part_audio, _ = inspect_video(part)
            reports.append(score_section(part, part_duration, part_audio, metadata, "opencut"))
    value = round(sum(r["value"] for r in reports) / count, 1)
    signals = {label: round(sum(r["signals"][label] for r in reports) / count, 1)
               for label in reports[0]["signals"]}
    notes = list(dict.fromkeys(note for report in reports for note in report["notes"]
                               if not note.startswith(("No audio", "No speech", "The language model"))))
    if not audio:
        notes.insert(0, "No audio track. OpenCut uses neutral defaults for audio signals.")
    elif any(any(note.startswith(("No speech", "No audio", "The language model")) for note in r["notes"]) for r in reports):
        notes.insert(0, "OpenCut used default values for unavailable signals in some sections.")
    return dict(engine="OpenCut AI", value=value, grade=_grade_for_score(value)[0], unit="/ 100",
                meta=metadata, signals=signals, notes=notes[:4],
                reason=f"Whole-video score averaged across {count} consecutive, equal-length sections.")


def score_section(path, duration, audio, metadata, engine):
    notes = []
    face_data = json.loads(run([ROOT / ".face/Scripts/python.exe", ROOT / "faces.py", path], cwd=path.parent))

    async def faces(*args, **kwargs):
        return {"frames": face_data}

    async def early_face(*args):
        return any(f["faces"] for f in face_data if f["timestamp"] <= 3)

    # Reuse the official detector output for both scorers without transferring the video twice.
    face_presence_analyzer._detect_faces = faces
    hook_analyzer._early_face_presence = early_face
    segments = []
    wav = path.with_suffix(".wav")
    if audio:
        run(["ffmpeg", "-loglevel", "error", "-i", path, "-vn", "-ac", "1", "-ar", "16000", wav])
        global speech_model
        if speech_model is None:
            speech_model = WhisperModel(str(WHISPER), device="cpu", compute_type="int8")
        with wave.open(str(wav), "rb") as recording:
            pcm = np.frombuffer(recording.readframes(recording.getnframes()), dtype="<i2")
        speech, _ = speech_model.transcribe(pcm.astype(np.float32) / 32768, word_timestamps=True, vad_filter=True)
        segments = [dict(text=s.text, words=[dict(start=w.start, end=w.end, word=w.word)
                                              for w in (s.words or [])]) for s in speech]
    if not audio:
        notes.append("No audio track. OpenCut uses neutral defaults for audio signals.")
    if not segments:
        notes.append("No speech transcript. Text-dependent signals use OpenCut defaults.")
    req = ScoreClipRequest(video_path=str(path), audio_path=str(wav) if audio else None,
                           end=duration, transcript_segments=segments,
                           transcript_text=" ".join(s["text"] for s in segments))
    result = asyncio.run(engagement_scorer.score_clip(req)).to_response()
    if segments and not result["virality"].get("reason"):
        notes.append("The language model returned no viral-potential explanation. This signal may use OpenCut’s default.")
    labels = dict(hook="Hook strength", curiosity="Curiosity gap", energy="Audio energy",
                  audio_sync="Beat sync", face_presence="Face presence", emotional_arc="Emotional arc",
                  virality="Viral potential")
    return dict(engine="OpenCut AI", value=result["composite"], unit="/ 100", grade=result["grade"],
                meta=metadata, reason="OpenCut analyzed this video locally." if engine == "opencut" else
                "Automatic selected OpenCut for a new upload.", signals={v: result[k]["composite"] for k,v in labels.items()},
                notes=notes + [s["suggestion"] for s in result["suggestions"]])


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data, mime="application/json"):
        payload = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, {"app": "watch-studio"})
        elif self.path == "/":
            self.reply(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        else:
            self.reply(404, {})

    def do_POST(self):
        url = urlsplit(self.path)
        if (self.headers.get("Host") != ADDRESS or self.headers.get("Origin") not in (None, "http://" + ADDRESS)
                or self.headers.get("X-Watch-Upload") != "1"):
            return self.reply(403, {"error": "Open the local Watch page."})
        mode = parse_qs(url.query).get("engine", ["auto"])[0]
        if url.path != "/score" or mode not in ("auto", "snap", "opencut"):
            return self.reply(404, {"error": "Unknown scoring option."})
        if not busy.acquire(False):
            return self.reply(409, {"error": "Another video is being scored. Try again when it finishes."})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= MAX_BYTES:
                raise ValueError("Choose a video up to 3 GB.")
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "video.media"
                with path.open("wb") as output:
                    while size:
                        chunk = self.rfile.read(min(size, 1024**2))
                        if not chunk:
                            raise ValueError("Upload interrupted.")
                        output.write(chunk)
                        size -= len(chunk)
                result = score(path, mode)
            self.reply(200, result)
        except ValueError as exc:
            self.reply(422, {"error": str(exc)})
        except Exception:
            import traceback
            traceback.print_exc()
            self.reply(500, {"error": "Analysis failed. See studio.log in E:\\Watch for details."})
        finally:
            busy.release()


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()

