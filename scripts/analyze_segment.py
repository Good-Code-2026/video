#!/usr/bin/env python3
"""Analyze one segment of the sampled proxy: visual metrics + optional face landmarks."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def image_metrics(frame: np.ndarray) -> dict:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    b, g, r = [float(x) for x in cv2.mean(frame)[:3]]
    return {
        "luma_mean": round(float(np.mean(gray)), 2),
        "luma_p05": round(float(np.percentile(gray, 5)), 2),
        "luma_p50": round(float(np.percentile(gray, 50)), 2),
        "luma_p95": round(float(np.percentile(gray, 95)), 2),
        "dark_pixel_pct": round(float(np.mean(gray < 32) * 100), 2),
        "bright_pixel_pct": round(float(np.mean(gray > 245) * 100), 2),
        "contrast_std": round(float(np.std(gray)), 2),
        "sharpness_laplacian_var": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
        "saturation_mean": round(float(np.mean(hsv[:, :, 1])), 2),
        "rgb_mean": {"r": round(r, 2), "g": round(g, 2), "b": round(b, 2)},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="work/analysis_proxy.mp4")
    parser.add_argument("--meta", default="work/meta.json")
    parser.add_argument("--model", default="work/face_landmarker.task")
    parser.add_argument("--segment", type=int, required=True)
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--end-frame", type=int, required=True)
    parser.add_argument("--detect-faces", choices=["true", "false"], default="true")
    parser.add_argument("--export-landmarks", choices=["true", "false"], default="false")
    parser.add_argument("--profile", default="talking_head")
    parser.add_argument("--out", default="out")
    args = parser.parse_args()

    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    proxy_fps = float(meta["analysis"]["proxy_fps"])
    sample_fps = float(meta["analysis"]["target_sample_fps"])
    step = max(1, round(proxy_fps / sample_fps))  # used only for progress estimation below
    num_faces = 2 if args.profile == "talking_head" else 5
    detect_faces = args.detect_faces == "true"
    export_landmarks = args.export_landmarks == "true"

    landmarker = None
    if detect_faces:
        import mediapipe as mp
        model_path = Path(args.model)
        if not model_path.exists():
            raise FileNotFoundError("Face Landmarker model not found")
        base = mp.tasks.BaseOptions(model_asset_path=str(model_path))
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=num_faces,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise RuntimeError("Could not open analysis proxy")
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
    frame_index = args.start_frame
    last_timestamp_ms = -1
    last_sample_bucket = math.floor((args.start_frame - 1) * sample_fps / proxy_fps)
    frames: list[dict] = []
    face_frames = 0
    luma_values: list[float] = []
    sharpness_values: list[float] = []
    try:
        while frame_index <= args.end_frame:
            ok, frame = cap.read()
            if not ok:
                break
            sample_bucket = math.floor(frame_index * sample_fps / proxy_fps)
            if sample_bucket > last_sample_bucket:
                last_sample_bucket = sample_bucket
                timestamp_ms = max(last_timestamp_ms + 1, int(round(frame_index / proxy_fps * 1000)))
                last_timestamp_ms = timestamp_ms
                metrics = image_metrics(frame)
                faces = []
                if landmarker is not None:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    rgb = np.ascontiguousarray(rgb)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    result = landmarker.detect_for_video(mp_image, timestamp_ms)
                    for face_index, face_landmarks in enumerate(result.face_landmarks):
                        xs = [float(p.x) for p in face_landmarks]
                        ys = [float(p.y) for p in face_landmarks]
                        face = {
                            "face_index": face_index,
                            "bbox_norm": {
                                "x_min": round(max(0.0, min(xs)), 5),
                                "y_min": round(max(0.0, min(ys)), 5),
                                "x_max": round(min(1.0, max(xs)), 5),
                                "y_max": round(min(1.0, max(ys)), 5),
                            },
                        }
                        if export_landmarks:
                            face["landmarks_xyz"] = [[round(float(p.x), 5), round(float(p.y), 5), round(float(p.z), 5)] for p in face_landmarks]
                        faces.append(face)
                if faces:
                    face_frames += 1
                luma_values.append(metrics["luma_mean"])
                sharpness_values.append(metrics["sharpness_laplacian_var"])
                frames.append({
                    "frame_index": frame_index,
                    "time_seconds": round(frame_index / proxy_fps, 3),
                    "metrics": metrics,
                    "faces": faces,
                })
            frame_index += 1
    finally:
        cap.release()
        if landmarker is not None:
            landmarker.close()

    if not frames:
        raise RuntimeError(f"Segment {args.segment} produced no analyzed frames")
    output = {
        "schema_version": "1.0",
        "segment": args.segment,
        "range": {"start_frame": args.start_frame, "end_frame": args.end_frame},
        "sampled_frame_count": len(frames),
        "face_presence_ratio": round(face_frames / len(frames), 4),
        "averages": {
            "luma_mean": round(float(np.mean(luma_values)), 2),
            "sharpness_laplacian_var": round(float(np.mean(sharpness_values)), 2),
        },
        "frames": frames,
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"segment-{args.segment:04d}.json"
    path.write_text(json.dumps(output, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Segment {args.segment}: analyzed {len(frames)} frames; face presence={output['face_presence_ratio']:.1%}")


if __name__ == "__main__":
    main()
