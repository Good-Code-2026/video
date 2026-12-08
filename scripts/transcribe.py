#!/usr/bin/env python3
"""Optional ASR transcription. This is speech recognition, not an LLM."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from faster_whisper import WhisperModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", default="work/audio.wav")
    parser.add_argument("--model", choices=["tiny", "base", "small"], default="base")
    parser.add_argument("--language", default="auto")
    parser.add_argument("--out", default="out/transcript.json")
    args = parser.parse_args()
    language = None if args.language.strip().lower() in {"", "auto"} else args.language.strip()
    model = WhisperModel(args.model, device="cpu", compute_type="int8", cpu_threads=2, num_workers=1)
    segments, info = model.transcribe(
        args.audio,
        language=language,
        beam_size=3,
        vad_filter=True,
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    rows = []
    for segment in segments:
        rows.append({
            "start": round(float(segment.start), 3),
            "end": round(float(segment.end), 3),
            "text": segment.text.strip(),
            "words": [
                {"start": round(float(w.start), 3), "end": round(float(w.end), 3), "word": w.word}
                for w in (segment.words or [])
            ],
        })
    payload = {
        "engine": "faster-whisper",
        "model": args.model,
        "language": info.language,
        "language_probability": round(float(info.language_probability), 4),
        "segments": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Transcribed {len(rows)} speech segments; detected language={info.language}")


if __name__ == "__main__":
    main()
