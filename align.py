#!/usr/bin/env python3
"""
Forced alignment of a transcript to audio using Wav2Vec2 CTC.
Input:
  --audio      16kHz mono WAV
  --transcript JSON file with segments [{start,end,text}, ...]
  --output     JSON file with word-level [{start,end,text}, ...]
"""
import argparse
import json
import re
import sys

import torch
import torchaudio


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_aligner():
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    model = bundle.get_model().to(get_device()).eval()
    labels = bundle.get_labels()
    dictionary = {c.lower(): i for i, c in enumerate(labels)}
    return model, labels, dictionary


def get_trellis(emission: torch.Tensor, tokens: list[int], blank_id: int = 0):
    """Forward algorithm for CTC forced alignment."""
    num_frames = emission.size(0)
    num_tokens = len(tokens)
    trellis = torch.full((num_frames + 1, num_tokens + 1), -float("inf"))
    trellis[0, 0] = 0.0
    for t in range(num_frames):
        for j in range(num_tokens + 1):
            stay = trellis[t, j] + emission[t, blank_id]
            move = (
                trellis[t, j - 1] + emission[t, tokens[j - 1]]
                if j > 0 else -float("inf")
            )
            trellis[t + 1, j] = torch.logaddexp(stay, move)
    return trellis


def backtrack(trellis: torch.Tensor, emission: torch.Tensor,
              tokens: list[int], blank_id: int = 0):
    """Viterbi backtrack through trellis → list[(token_id, start_frame, end_frame)]."""
    t = trellis.size(0) - 1
    j = trellis.size(1) - 1
    path = []
    while t > 0 and j > 0:
        stay = trellis[t - 1, j] + emission[t - 1, blank_id]
        move = trellis[t - 1, j - 1] + emission[t - 1, tokens[j - 1]]
        if stay > move:
            t -= 1
        else:
            path.append((tokens[j - 1], t - 1, t))
            t -= 1
            j -= 1
    return list(reversed(path))


def parse_words(transcript: list[dict]) -> tuple[list[str], list[str]]:
    """Extract words (normalized) and display forms from segments."""
    display, norm = [], []
    for seg in transcript:
        for w in seg.get("text", "").split():
            d = w.strip()
            n = re.sub(r"[^a-z']", "", d.lower())
            if n:
                display.append(d)
                norm.append(n)
    return display, norm


def align(audio_path: str, transcript_path: str, output_path: str):
    device = get_device()
    print(f"[align] device={device}", flush=True)

    # --- Load audio ---
    waveform, sr = torchaudio.load(audio_path)
    if sr != 16000:
        waveform = torchaudio.functional.resample(waveform, sr, 16000)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    waveform = waveform.to(device)
    print(f"[align] audio: {waveform.shape[1]/16000:.1f}s", flush=True)

    # --- Load model & emissions ---
    model, labels, dictionary = load_aligner()
    with torch.inference_mode():
        emission, _ = model(waveform)
    emission = torch.log_softmax(emission[0], dim=-1)

    # --- Load transcript ---
    with open(transcript_path, encoding="utf-8") as f:
        transcript = json.load(f)
    display_words, norm_words = parse_words(transcript)
    print(f"[align] words in transcript: {len(display_words)}", flush=True)

    # --- Build character token list per word ---
    tokens: list[int] = []
    char_to_word: list[int] = []   # which word each char belongs to
    for wi, w in enumerate(norm_words):
        for ch in w:
            if ch in dictionary:
                tokens.append(dictionary[ch])
                char_to_word.append(wi)
    print(f"[align] alignable chars: {len(tokens)}", flush=True)

    if not tokens:
        print("[align] ERROR: no alignable characters", file=sys.stderr)
        sys.exit(1)

    # --- Forced alignment (whole audio) ---
    print("[align] running trellis ...", flush=True)
    trellis = get_trellis(emission, tokens, blank_id=0)
    if trellis[-1, -1] == -float("inf"):
        print("[align] ERROR: trellis unreachable (transcript/audio mismatch)",
              file=sys.stderr)
        sys.exit(1)

    path = backtrack(trellis, emission, tokens, blank_id=0)
    print(f"[align] backtracked frames: {len(path)}", flush=True)

    # --- Frame duration for Wav2Vec2 Base ≈ 20 ms ---
    # emission frames ≈ 50 per second; compute robustly:
    total_frames = emission.size(0)
    duration = waveform.shape[1] / 16000.0
    frame_sec = duration / total_frames
    print(f"[align] frame_sec ≈ {frame_sec:.4f}", flush=True)

    # --- Group character frames into words ---
    # path is in temporal order; map each char to its word via char_to_word
    # NOTE: backtrack may skip chars if path shorter than expected — handle gracefully
    # Build a per-char frame map from path (preserving order)
    # We align path element i to char i when lengths match; otherwise fallback.
    if len(path) == len(tokens):
        char_frames = [(p[1], p[2]) for p in path]
    else:
        # Fallback: proportional distribution over available frames
        print("[align] WARN: path/token count mismatch — proportional fallback",
              flush=True)
        char_frames = []
        step = total_frames / len(tokens)
        for i in range(len(tokens)):
            s = int(i * step)
            e = int((i + 1) * step)
            if e <= s:
                e = s + 1
            char_frames.append((s, e))

    # Group by word
    word_spans: dict[int, list[tuple[int, int]]] = {}
    for ci, wi in enumerate(char_to_word):
        word_spans.setdefault(wi, []).append(char_frames[ci])

    out = []
    for wi, spans in word_spans.items():
        start_f = spans[0][0]
        end_f = spans[-1][1]
        start_s = round(start_f * frame_sec, 3)
        end_s = round(end_f * frame_sec, 3)
        if end_s <= start_s:
            end_s = round(start_s + 0.05, 3)
        out.append({
            "start": start_s,
            "end": end_s,
            "text": display_words[wi],
        })

    # Sort by start time (already should be)
    out.sort(key=lambda x: x["start"])

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[align] DONE: wrote {len(out)} word-level entries → {output_path}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--transcript", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    align(args.audio, args.transcript, args.output)


if __name__ == "__main__":
    main()
