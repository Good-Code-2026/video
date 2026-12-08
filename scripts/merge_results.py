#!/usr/bin/env python3
"""Merge segment analysis into a compact LLM package and detailed render metadata."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from statistics import mean


def avg(rows: list[dict], key: str):
    values = [float(r["metrics"][key]) for r in rows if r.get("metrics", {}).get(key) is not None]
    return round(mean(values), 2) if values else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="work")
    parser.add_argument("--segments", default="segments")
    parser.add_argument("--transcript", default="transcript/transcript.json")
    parser.add_argument("--out", default="final")
    args = parser.parse_args()
    work, seg_dir, out = Path(args.input), Path(args.segments), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((work / "meta.json").read_text(encoding="utf-8"))
    scenes = json.loads((work / "scenes.json").read_text(encoding="utf-8"))

    frames_by_index: dict[int, dict] = {}
    segment_summaries = []
    for path in sorted(seg_dir.glob("segment-*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        segment_summaries.append({k: data.get(k) for k in ("segment", "sampled_frame_count", "face_presence_ratio", "averages")})
        for frame in data.get("frames", []):
            frames_by_index.setdefault(int(frame["frame_index"]), frame)
    frames = [frames_by_index[k] for k in sorted(frames_by_index)]
    if not frames:
        raise RuntimeError("No analysis segment JSON files were found")

    scene_summaries = []
    for scene in scenes:
        start, end = float(scene["start_seconds"]), float(scene["end_seconds"])
        rows = [f for f in frames if start <= float(f["time_seconds"]) < end]
        if not rows:
            rows = [min(frames, key=lambda x: abs(float(x["time_seconds"]) - (start + end) / 2))]
        face_ratio = sum(1 for r in rows if r.get("faces")) / max(1, len(rows))
        thumb = scene.get("keyframe")
        scene_summaries.append({
            "scene_id": scene["scene_id"],
            "start_seconds": start,
            "end_seconds": end,
            "duration_seconds": scene["duration_seconds"],
            "keyframe": thumb,
            "sampled_frames": len(rows),
            "face_presence_ratio": round(face_ratio, 3),
            "average_luma": avg(rows, "luma_mean"),
            "average_dark_pixel_pct": avg(rows, "dark_pixel_pct"),
            "average_bright_pixel_pct": avg(rows, "bright_pixel_pct"),
            "average_sharpness": avg(rows, "sharpness_laplacian_var"),
            "average_saturation": avg(rows, "saturation_mean"),
        })

    transcript_path = Path(args.transcript)
    transcript = json.loads(transcript_path.read_text(encoding="utf-8")) if transcript_path.exists() else None

    llm_payload = {
        "schema_version": "1.0",
        "purpose": "Editing decision support. Numeric visual metrics are signals, not subjective quality labels.",
        "source": meta["source"],
        "analysis_settings": meta["analysis"],
        "scene_count": len(scene_summaries),
        "scenes": scene_summaries,
        "audio_metrics": meta.get("audio_metrics"),
        "transcript": transcript,
        "keyframe_instruction": "Use each scene's keyframe path as a visual input when the downstream model supports image input. JSON metrics alone do not describe semantic image content.",
        "limitations": [
            "Face detection and lighting metrics are sampled, not computed for every source frame.",
            "Face indices are local detections, not persistent identity labels across the whole video.",
            "Do not infer skin tone, identity, emotion, or subjective attractiveness from these metrics.",
            "For frame-accurate retouching, run dense tracking/mask generation in the render-processing stage.",
        ],
    }
    (out / "analysis_for_llm.json").write_text(json.dumps(llm_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    render_payload = {
        "schema_version": "1.0",
        "source": meta["source"],
        "analysis_settings": meta["analysis"],
        "scenes": scenes,
        "sampled_frames": frames,
        "segment_summaries": segment_summaries,
        "transcript": transcript,
        "note": "Landmarks, when enabled, are sparse analysis anchors. They are not a dense frame-by-frame retouch track.",
    }
    (out / "render_metadata.json").write_text(json.dumps(render_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    report = [
        "# Video analysis report",
        "",
        f"- Duration: {meta['source']['duration_seconds']} seconds",
        f"- Source: {meta['source']['width']}x{meta['source']['height']} at {meta['source']['fps']} FPS",
        f"- Scenes: {len(scene_summaries)}",
        f"- Analyzed samples: {len(frames)}",
        f"- Face analysis: {meta['analysis']['detect_faces']}",
        f"- Speech transcription: {'yes' if transcript else 'no'}",
        "",
        "## Scenes",
    ]
    for s in scene_summaries:
        report.append(f"- Scene {s['scene_id']}: {s['start_seconds']:.2f}–{s['end_seconds']:.2f}s; face presence {s['face_presence_ratio']:.0%}; mean luma {s['average_luma']}; keyframe `{s['keyframe']}`")
    (out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    summary_file = Path("/tmp/analysis-summary.md")
    summary_file.write_text(
        f"### Video analysis completed\n- Duration: {meta['source']['duration_seconds']} s\n- Scenes: {len(scene_summaries)}\n- Sampled frames: {len(frames)}\n- LLM summary: `final/analysis_for_llm.json`\n- Render data: `final/render_metadata.json`\n",
        encoding="utf-8",
    )
    print(summary_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
