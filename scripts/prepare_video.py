#!/usr/bin/env python3
"""Download and prepare a video for parallel, CPU-only analysis."""
from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import cv2
import requests
from scenedetect import ContentDetector, detect

WORK = Path("work")
INPUT = WORK / "input.mp4"
PROXY = WORK / "analysis_proxy.mp4"
MODEL = WORK / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
PROXY_FPS = 10
MAX_REDIRECTS = 5
DEFAULT_MAX_BYTES = 3 * 1024 * 1024 * 1024


def run(cmd: list[str], *, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )


def validate_public_https_url(url: str) -> str:
    if not url or "\n" in url or "\r" in url:
        raise ValueError("video_url is empty or malformed")
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("Only HTTPS video URLs are accepted")
    if parsed.username or parsed.password:
        raise ValueError("Credentials embedded in video_url are not accepted")
    host = parsed.hostname.encode("idna").decode("ascii").lower()

    allowlist = [x.strip().lower() for x in os.getenv("VIDEO_ALLOWED_HOSTS", "").split(",") if x.strip()]
    if allowlist and not any(host == item or host.endswith("." + item) for item in allowlist):
        raise ValueError("The video URL host is not in VIDEO_ALLOWED_HOSTS")

    try:
        answers = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError("Could not resolve video URL host") from exc
    ips = {answer[4][0].split("%")[0] for answer in answers}
    if not ips:
        raise ValueError("Video URL host has no public IP addresses")
    for raw_ip in ips:
        ip = ipaddress.ip_address(raw_ip)
        if not ip.is_global:
            raise ValueError("Video URL host resolves to a non-public IP address")
    return url


def download_video(url: str, destination: Path) -> None:
    max_bytes_raw = os.getenv("MAX_INPUT_BYTES", "").strip()
    max_bytes = int(max_bytes_raw) if max_bytes_raw else DEFAULT_MAX_BYTES
    session = requests.Session()
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        validate_public_https_url(current)
        try:
            response = session.get(current, stream=True, timeout=(20, 90), allow_redirects=False)
        except requests.RequestException as exc:
            raise RuntimeError("Video download request failed") from exc
        if response.is_redirect or response.is_permanent_redirect:
            location = response.headers.get("Location")
            response.close()
            if not location:
                raise RuntimeError("Video server returned an invalid redirect")
            current = urljoin(current, location)
            continue
        if response.status_code != 200:
            status = response.status_code
            response.close()
            raise RuntimeError(f"Video download failed with HTTP {status}")
        length = response.headers.get("Content-Length")
        if length and int(length) > max_bytes:
            response.close()
            raise RuntimeError("Video exceeds MAX_INPUT_BYTES")
        total = 0
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            with destination.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > max_bytes:
                        raise RuntimeError("Video exceeds MAX_INPUT_BYTES")
                    handle.write(chunk)
        finally:
            response.close()
        if total == 0:
            raise RuntimeError("Downloaded video is empty")
        return
    raise RuntimeError("Too many redirects while downloading video")


def ffprobe(path: Path) -> dict:
    result = run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture=True,
    )
    return json.loads(result.stdout)


def parse_fps(raw: str | None) -> float | None:
    if not raw or raw in {"0/0", "N/A"}:
        return None
    try:
        numerator, denominator = raw.split("/", 1)
        den = float(denominator)
        return float(numerator) / den if den else None
    except (ValueError, ZeroDivisionError):
        return None


def audio_metrics(video_path: Path) -> dict:
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(video_path), "-vn", "-af", "volumedetect", "-f", "null", "-"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stderr = result.stderr
    mean_match = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", stderr)
    max_match = re.search(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", stderr)
    return {
        "available": result.returncode == 0,
        "mean_volume_db": float(mean_match.group(1)) if mean_match else None,
        "max_volume_db": float(max_match.group(1)) if max_match else None,
        "note": "Level statistics only; this does not classify speech or remove noise.",
    }


def main() -> None:
    WORK.mkdir(exist_ok=True)
    video_url = os.environ.get("VIDEO_URL", "")
    profile = os.environ.get("CONTENT_PROFILE", "talking_head")
    mode = os.environ.get("ANALYSIS_MODE", "balanced")
    max_workers = int(os.environ.get("MAX_WORKERS", "3"))
    do_faces = os.environ.get("DETECT_FACES", "true").lower() == "true"
    do_transcribe = os.environ.get("TRANSCRIBE_SPEECH", "false").lower() == "true"
    do_audio_metrics = os.environ.get("AUDIO_METRICS", "true").lower() == "true"

    sample_fps = {"fast": 2, "balanced": 5, "deep": 8}.get(mode)
    if sample_fps is None:
        raise ValueError("analysis_mode must be fast, balanced, or deep")
    if not 2 <= max_workers <= 5:
        raise ValueError("max_workers must be between 2 and 5 for this workflow")
    if profile not in {"talking_head", "general", "tutorial", "product_demo"}:
        raise ValueError("Unsupported content_profile")

    safe_url = validate_public_https_url(video_url)
    print("Downloading source video...")
    download_video(safe_url, INPUT)
    source = ffprobe(INPUT)
    streams = source.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not video_stream:
        raise RuntimeError("Input does not contain a video stream")
    duration = float(source.get("format", {}).get("duration") or video_stream.get("duration") or 0)
    if duration <= 0 or duration > 3600:
        raise RuntimeError("Video duration is invalid or exceeds the 60-minute safety limit")

    print("Creating low-resolution analysis proxy...")
    run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(INPUT),
        "-vf", f"fps={PROXY_FPS},scale=640:360:force_original_aspect_ratio=decrease:force_divisible_by=2",
        "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "30",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(PROXY),
    ])

    proxy_meta = ffprobe(PROXY)
    proxy_video = next(s for s in proxy_meta["streams"] if s.get("codec_type") == "video")
    proxy_fps = parse_fps(proxy_video.get("avg_frame_rate")) or float(PROXY_FPS)
    cap = cv2.VideoCapture(str(PROXY))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if total_frames <= 0:
        raise RuntimeError("Could not read the analysis proxy")

    print("Detecting scene boundaries...")
    scene_pairs = detect(
        str(PROXY),
        ContentDetector(threshold=27.0, min_scene_len=max(1, int(proxy_fps * 0.35))),
        show_progress=False,
    )
    scenes = []
    for index, (start_tc, end_tc) in enumerate(scene_pairs):
        start_s = max(0.0, float(start_tc.get_seconds()))
        end_s = min(duration, float(end_tc.get_seconds()))
        if end_s > start_s:
            scenes.append({"scene_id": index, "start_seconds": round(start_s, 3), "end_seconds": round(end_s, 3), "duration_seconds": round(end_s - start_s, 3)})
    if not scenes:
        scenes = [{"scene_id": 0, "start_seconds": 0.0, "end_seconds": round(duration, 3), "duration_seconds": round(duration, 3)}]

    (WORK / "keyframes").mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(PROXY))
    for scene in scenes:
        midpoint = (scene["start_seconds"] + scene["end_seconds"]) / 2
        cap.set(cv2.CAP_PROP_POS_MSEC, midpoint * 1000)
        ok, frame = cap.read()
        if ok:
            name = f"scene-{scene['scene_id']:04d}.jpg"
            cv2.imwrite(str(WORK / "keyframes" / name), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            scene["keyframe"] = f"keyframes/{name}"
    cap.release()

    has_audio = audio_stream is not None
    if has_audio and do_transcribe:
        print("Extracting mono 16 kHz audio for optional ASR...")
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(INPUT), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(WORK / "audio.wav")])

    audio = audio_metrics(INPUT) if has_audio and do_audio_metrics else {"available": False, "note": "Audio metrics disabled or no audio stream."}

    # Keep one-second overlap at the boundaries so local tracking is not cut abruptly.
    workers = min(max_workers, max(2, math.ceil(duration / 60.0)))
    workers = min(workers, total_frames)
    base_ranges = []
    for i in range(workers):
        base_start = math.floor(i * total_frames / workers)
        base_end = math.floor((i + 1) * total_frames / workers) - 1
        start = max(0, base_start - (1 if i else 0))
        end = min(total_frames - 1, base_end + (1 if i < workers - 1 else 0))
        base_ranges.append({
            "segment": i,
            "start_frame": start,
            "end_frame": end,
            "start_seconds": round(start / proxy_fps, 3),
            "end_seconds": round((end + 1) / proxy_fps, 3),
        })

    meta = {
        "schema_version": "1.0",
        "profile": profile,
        "analysis_mode": mode,
        "source": {
            "duration_seconds": round(duration, 3),
            "width": int(video_stream.get("width") or 0),
            "height": int(video_stream.get("height") or 0),
            "codec": video_stream.get("codec_name"),
            "pixel_format": video_stream.get("pix_fmt"),
            "fps": parse_fps(video_stream.get("avg_frame_rate")) or parse_fps(video_stream.get("r_frame_rate")),
            "has_audio": has_audio,
            "audio_codec": audio_stream.get("codec_name") if audio_stream else None,
        },
        "analysis": {
            "proxy_width": int(proxy_video.get("width") or 0),
            "proxy_height": int(proxy_video.get("height") or 0),
            "proxy_fps": round(proxy_fps, 4),
            "proxy_frame_count": total_frames,
            "target_sample_fps": sample_fps,
            "detect_faces": do_faces,
            "export_landmarks": os.environ.get("EXPORT_LANDMARKS", "false").lower() == "true",
            "audio_metrics_enabled": do_audio_metrics,
            "transcription_enabled": do_transcribe and has_audio,
            "worker_count": workers,
        },
        "audio_metrics": audio,
        "scenes": scenes,
        "segments": base_ranges,
    }
    (WORK / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (WORK / "scenes.json").write_text(json.dumps(scenes, ensure_ascii=False, indent=2), encoding="utf-8")

    if do_faces:
        print("Downloading MediaPipe Face Landmarker model...")
        response = requests.get(MODEL_URL, timeout=(20, 120))
        response.raise_for_status()
        MODEL.write_bytes(response.content)
        if MODEL.stat().st_size < 100_000:
            raise RuntimeError("Downloaded face model appears incomplete")
        actual_sha256 = hashlib.sha256(MODEL.read_bytes()).hexdigest()
        if actual_sha256 != MODEL_SHA256:
            raise RuntimeError("Face model SHA-256 verification failed")

    matrix = {"include": base_ranges}
    output_path = os.environ.get("GITHUB_OUTPUT")
    if output_path:
        with open(output_path, "a", encoding="utf-8") as handle:
            handle.write("matrix=" + json.dumps(matrix, separators=(",", ":")) + "\n")
            handle.write(f"has_audio={'true' if has_audio else 'false'}\n")
            handle.write(f"duration_seconds={duration:.3f}\n")
            handle.write(f"worker_count={workers}\n")
    print(f"Prepared {duration:.1f}s video into {workers} analysis segments at {sample_fps} samples/second target.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
