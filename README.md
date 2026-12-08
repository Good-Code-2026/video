# GitHub Actions — Distributed Video Analysis

CPU-only analysis pipeline for short 1080p videos (designed around 1–5 minutes). It does **not** call an LLM. It uses deterministic media tools and optional ASR, then publishes an LLM-ready JSON package and separate render metadata.

## What runs

1. `ffprobe`: source metadata, codecs, dimensions, FPS, streams, duration.
2. `FFmpeg`: creates a 640x360 / 10 FPS proxy; optional mono 16 kHz WAV; optional audio level statistics.
3. `PySceneDetect`: shot/scene boundaries on the proxy.
4. `MediaPipe Face Landmarker`: optional face boxes and 478-point facial landmarks at 2/5/8 samples per second.
5. `OpenCV`: per-sample brightness, shadow/highlight ratios, contrast, saturation, RGB means, and a simple sharpness metric.
6. Optional `faster-whisper`: CPU speech-to-text with timestamps. This is ASR, not an LLM.
7. A merge job creates `analysis_for_llm.json`, `render_metadata.json`, `report.md`, and scene keyframes.

## Workflow inputs

- `video_url`: public HTTPS direct-download URL. If blank, the workflow uses repository secret `VIDEO_URL`.
- `content_profile`: `talking_head`, `general`, `tutorial`, or `product_demo`.
- `analysis_mode`: `fast` (2 samples/s), `balanced` (5/s), or `deep` (8/s).
- `max_workers`: 2–5. The actual count is automatically scaled by duration, up to the selected maximum.
- `detect_faces`: enable MediaPipe face analysis.
- `export_landmarks`: include raw landmarks in render metadata. Keep false unless a downstream processing step needs them.
- `audio_metrics`: run basic FFmpeg volume measurements.
- `transcribe_speech`: optional Faster-Whisper CPU transcription.
- `transcript_language`: `auto`, `fa`, `en`, etc.
- `asr_model`: `tiny`, `base`, or `small`.

## Setup

1. Copy `.github/workflows/video-analysis.yml`, `scripts/`, `requirements.txt`, and `requirements-asr.txt` into the repository root.
2. Make sure the workflow file is on the default branch; GitHub only exposes `workflow_dispatch` for the default branch.
3. In **Actions → Video Analysis (CPU / Distributed) → Run workflow**, provide the video URL and settings.
4. For a private source URL, do not paste a signed URL into the workflow input. Store it as repository secret `VIDEO_URL` instead. For production, prefer an R2/S3 object key plus private credentials rather than distributing a long-lived signed URL.
5. Optionally add repository variable `VIDEO_ALLOWED_HOSTS`, a comma-separated host allowlist such as `cdn.example.com,files.example.net`. Without it, the downloader still requires HTTPS and resolves the host to public IP addresses only.
6. Optionally set repository variable `MAX_INPUT_BYTES` to a custom byte limit. Default is 3 GiB.

## Outputs

Download the workflow artifact named `video-analysis-<run_id>`:

- `final/analysis_for_llm.json`: compact scene-level summary for a text/vision LLM.
- `final/render_metadata.json`: sampled per-frame measurements, face boxes, optional landmarks, scenes and optional transcript. Intended for subsequent render-processing code, not directly for an LLM prompt.
- `final/report.md`: human-readable report.
- `work/keyframes/*.jpg`: one midpoint image per detected scene.
- `work/meta.json`, `work/scenes.json`: source metadata and exact scene list.

**Important:** JSON numeric metrics do not tell an LLM what is depicted in a shot. For semantic visual understanding, send the scene keyframe JPGs together with `analysis_for_llm.json` to a vision-capable model. For understanding spoken content, enable transcription or supply a transcript.

## Analysis is not dense retouch tracking

The default analysis samples at 2, 5, or 8 FPS. It is suitable for editorial planning and scene-level understanding. It is **not** a per-output-frame track for frame-accurate face retouching. The render stage should run dense face tracking/mask propagation (or regenerate masks per render frame) where required. `export_landmarks=true` only exports sampled anchors.

## Security and operations

- The downloader rejects non-HTTPS URLs, embedded credentials, non-public DNS results and too many redirects. Set `VIDEO_ALLOWED_HOSTS` for a stricter allowlist.
- Never print `VIDEO_URL` in scripts or logs. Workflow inputs may be visible to repository collaborators; use the `VIDEO_URL` secret for private URLs.
- The workflow uses least-privilege `contents: read` and does not need an LLM API key.
- Action references use release tags for readability. For hardened production, pin each `uses:` reference to a verified full-length commit SHA and update them through a controlled dependency process, as GitHub recommends.
- The included actions are current tags at authoring time: checkout v7.0.1, setup-python v7.1.0, upload-artifact v7.0.2, download-artifact v8.0.2. Node 24-based actions require a sufficiently recent runner; GitHub-hosted Ubuntu runners satisfy the hosted runtime requirement.
- The `analysis_proxy.mp4` is uploaded as a short-lived artifact and downloaded by each matrix worker. For larger sources or higher concurrency, move proxy/segments and result files to object storage to reduce repeated artifact downloads.

## Versioning note

Python dependencies are pinned for reproducibility. Review and update them deliberately after testing in your own repository. The MediaPipe model is downloaded from Google's public model storage during preparation.
