# Video Analysis Pipeline (GitHub Actions)

CPU-only video analysis pipeline for short-form videos (designed around 1–10 minute clips, hard limit 60 minutes). It produces a **single, AI-ready analysis package** (scenes, keyframes, visual metrics, optional speech transcript, and an aligned word timeline) that can be fed to an LLM/video-editing agent to make editing decisions.

This repository contains two automation flows:

1. **Auto-upload release pipeline (recommended for your upload flow)**
   - Trigger: publish a GitHub Release whose tag starts with `auto-upload-`
   - Step 1: `Word-align transcript in release` aligns `video.transcript.json` to the audio and replaces the release ZIP (same filename/URL).
   - Step 2: it automatically dispatches `Auto video analysis (release)`.
   - Step 3: analysis runs on the video from the release ZIP and writes results back into the same ZIP under `analysis/`.
   - Final result: the **same release ZIP URL** now contains the original files + the full analysis package.

2. **Manual analysis workflow**
   - Trigger: `workflow_dispatch` (Actions UI)
   - Input: a public HTTPS video URL (or `VIDEO_URL` secret)
   - Output: a workflow artifact named `video-analysis-<run_id>`.

No LLM API calls are made. The pipeline uses deterministic media tools (FFmpeg/ffprobe, OpenCV, PySceneDetect, MediaPipe) and optional local ASR (faster-whisper).

---

## Auto-upload release flow (end-to-end)

### 1) Create a release
Create a GitHub Release with a tag like:

```text
auto-upload-20261214_065140
```

Attach a ZIP asset (the workflow picks the first `.zip` asset). The ZIP should contain at least:

```text
video.mp4                  (or .mov/.mkv/.webm/.m4v)
video.transcript.json      (transcript to align; see formats below)
metadata.json              (optional but recommended; controls analysis)
```

The files can be at the ZIP root or inside a single folder; the workflows search recursively.

### 2) What happens automatically

`autoupload-sync-sound.yml` (release trigger):
- downloads the ZIP asset
- extracts 16 kHz mono WAV audio with FFmpeg
- runs `align.py` to produce **word-level timestamps**
- writes the aligned transcript back into `video.transcript.json`
- replaces the release asset (same name => same download URL)
- dispatches the analysis workflow

`autoupload-video-analysis.yml` (workflow_dispatch):
- downloads the same release ZIP
- reads `metadata.json` (or uses defaults)
- creates a 640x360/10 FPS analysis proxy
- detects scenes and extracts one keyframe per scene
- runs sampled visual analysis (and optional face landmarks)
- optionally runs ASR (off by default in auto mode)
- merges everything into an AI-friendly package
- adds `analysis/` into the ZIP and replaces the release asset (same URL)

### 3) Final ZIP contents (what you send to the AI editor)

After both workflows finish, the release ZIP contains:

```text
video.mp4
video.transcript.json          # aligned word-level transcript (JSON)
metadata.json                  # your original metadata (if provided)
analysis/
  analysis_for_llm.json        # MAIN entry point for AI editing decisions
  render_metadata.json         # detailed sampled frame metrics (for render pipeline)
  report.md                    # human-readable summary
  manifest.json                # package manifest
  scenes.json                  # scene boundaries
  meta.json                    # source + analysis metadata
  keyframes/
    scene-0000.jpg             # one representative frame per scene
    scene-0001.jpg
    ...
```

**For an AI video editor:** give it `analysis/analysis_for_llm.json` plus the `analysis/keyframes/*.jpg` images and the original video. The JSON contains scene timing, keyframe paths, visual signals, audio metrics, and the aligned word timeline.

---

## `metadata.json` format (release ZIP)

Put `metadata.json` in the release ZIP to control automated analysis. All fields are optional; defaults are shown.

```json
{
  "schema_version": "1.0",
  "content_profile": "talking_head",
  "analysis_mode": "balanced",
  "max_workers": 3,
  "detect_faces": true,
  "export_landmarks": false,
  "audio_metrics": true,
  "transcribe_speech": false,
  "transcript_language": "auto",
  "asr_model": "base"
}
```

Minimal example:

```json
{ "type": "talking_head" }
```

Supported fields:

| Field | Values | Default | Notes |
|---|---|---:|---|
| `content_profile` (or `type`/`profile`) | `talking_head`, `general`, `tutorial`, `product_demo` | `talking_head` | Affects face-detection defaults/heuristics. |
| `analysis_mode` (or `mode`) | `fast` (2 fps), `balanced` (5 fps), `deep` (8 fps) | `balanced` | Sampling density. |
| `max_workers` | 2-5 | 3 | Parallel analysis workers (auto-scaled by duration). |
| `detect_faces` | boolean | `true` | MediaPipe face boxes/landmarks. |
| `export_landmarks` | boolean | `false` | Include raw 478-point landmarks in render metadata (large). |
| `audio_metrics` | boolean | `true` | FFmpeg volume stats (not speech recognition). |
| `transcribe_speech` (or `asr`) | boolean | `false` | Run faster-whisper ASR. Usually keep `false` when you already provide a transcript. |
| `transcript_language` (or `language`) | `auto`, `fa`, `en`, ... | `auto` | Whisper language hint. |
| `asr_model` | `tiny`, `base`, `small` | `base` | Faster-whisper model size. |

---

## Transcript formats

### Input (`video.transcript.json` in the release ZIP)

`align.py` accepts any of these shapes:

- **Faster-whisper style (recommended):**
  ```json
  {
    "segments": [
      {"start": 0.0, "end": 2.5, "text": "Hello world", "words": [{"start":0.0,"end":0.5,"word":"Hello"}]}
    ],
    "language": "en"
  }
  ```
- **Plain segment list:**
  ```json
  [
    {"start": 0.0, "end": 2.5, "text": "Hello world"}
  ]
  ```

### Output (aligned `video.transcript.json`)

`align.py` writes a word-level JSON:

```json
{
  "schema_version": "1.1",
  "type": "word_alignment",
  "engine": "wav2vec2-ctc-forced-alignment",
  "audio_duration_seconds": 123.45,
  "word_count": 456,
  "words": [
    {"start": 0.12, "end": 0.34, "text": "Hello"},
    {"start": 0.35, "end": 0.70, "text": "world"}
  ],
  "note": "..."
}
```

**Alignment engine behavior:**
- **Latin/English transcripts:** uses Wav2Vec2 CTC forced alignment (`WAV2VEC2_ASR_BASE_960H`) for precise word timing.
- **Non-Latin transcripts (e.g. Persian/Arabic):** preserves existing Whisper word timestamps when available; otherwise falls back to proportional timing within segments. (The English CTC model is not used for non-Latin scripts.)
- **Already-aligned input:** detected and normalized (idempotent).

---

## Manual workflow (`Video Analysis (CPU / Distributed)`)

Use this when you want to analyze a video from a URL instead of a release ZIP.

Inputs:
- `video_url`: public HTTPS direct-download URL (or leave empty and set repo secret `VIDEO_URL`)
- `content_profile`: `talking_head`, `general`, `tutorial`, `product_demo`
- `analysis_mode`: `fast` / `balanced` / `deep`
- `max_workers`: 2–5
- `detect_faces`, `export_landmarks`, `audio_metrics`, `transcribe_speech`, `transcript_language`, `asr_model`

Output artifact: `video-analysis-<run_id>` containing `final/analysis_for_llm.json`, `final/render_metadata.json`, `final/report.md`, keyframes, and metadata.

---

## What the analysis measures

- **Source metadata** (`ffprobe`): duration, resolution, fps, codecs, audio presence.
- **Scene detection** (`PySceneDetect`): content-aware cut/scene boundaries.
- **Keyframes** (FFmpeg/OpenCV): one representative JPEG per scene.
- **Visual metrics** (OpenCV, sampled): luma/brightness, dark/bright pixel ratios, contrast, saturation, sharpness (Laplacian variance), RGB means.
- **Face analysis** (MediaPipe Face Landmarker, optional): face bounding boxes and optional 478-point landmarks at sampled frames.
- **Audio metrics** (FFmpeg volumedetect, optional): mean/max volume (dB). Not speech recognition.
- **ASR** (faster-whisper, optional): speech-to-text segments/words (CPU). Not an LLM.

### Important limitations (by design)

- Analysis is **sampled** (2/5/8 fps), not every frame. It is for editorial decisions, not frame-accurate retouching.
- Face indices are local detections, not persistent identity tracking.
- Do **not** infer identity, emotion, skin tone, or subjective attractiveness from metrics.
- For frame-accurate masks/retouching, run dense tracking in the render stage.

---

## Repository layout

```text
.github/workflows/
  autoupload-sync-sound.yml      # Release trigger: align transcript + dispatch analysis
  autoupload-video-analysis.yml  # Auto analysis for release ZIPs (release asset in/out)
  video-analysis.yml             # Manual URL-based analysis
scripts/
  prepare_video.py               # Download/copy video, proxy, scenes, keyframes, metadata
  analyze_segment.py             # Per-segment visual/face analysis (matrix worker)
  merge_results.py               # Merge into analysis_for_llm.json + render_metadata.json
  transcribe.py                  # Optional faster-whisper ASR
align.py                         # Forced word alignment (Wav2Vec2 CTC) + safe fallbacks
requirements.txt                 # Analysis deps (pinned)
requirements-asr.txt             # Optional ASR dep (pinned)
metadata.example.json            # Example metadata.json for auto-upload releases
```

---

## Setup

1. Push this repository to GitHub (workflows must be on the default branch).
2. In repo settings, ensure Actions are enabled.
3. For the auto flow: publish a release with tag `auto-upload-*` and a ZIP asset containing `video.mp4` + `video.transcript.json` (+ optional `metadata.json`).
4. For the manual flow: run **Actions → Video Analysis (CPU / Distributed)** and provide a video URL.

### Optional security/ops settings

- `VIDEO_ALLOWED_HOSTS` (repo variable): comma-separated host allowlist for manual URL downloads.
- `MAX_INPUT_BYTES` (repo variable): max input size (default 3 GiB).
- `VIDEO_URL` (repo secret): private source URL for manual workflow (avoid putting signed URLs in workflow inputs).

### Action versions

Workflow `uses:` references are pinned to specific versions for readability. For stricter supply-chain hardening, pin them to full commit SHAs.

---

## Local smoke test (scripts)

```bash
python -m pip install -r requirements.txt
python scripts/prepare_video.py --input /path/to/video.mp4 --metadata metadata.example.json --work-dir work
python scripts/analyze_segment.py --input work/analysis_proxy.mp4 --meta work/meta.json --model work/face_landmarker.task --segment 0 --start-frame 0 --end-frame 100 --detect-faces true --export-landmarks false --profile talking_head --out out
python scripts/merge_results.py --input work --segments out --out final
```

For alignment:

```bash
python -m pip install numpy torch torchaudio --index-url https://download.pytorch.org/whl/cpu
ffmpeg -y -i video.mp4 -vn -ac 1 -ar 16000 -c:a pcm_s16le audio.wav
python align.py --audio audio.wav --transcript video.transcript.json --output video.transcript.json
```
