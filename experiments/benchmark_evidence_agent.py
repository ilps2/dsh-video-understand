#!/usr/bin/env python3
"""Reproducible two-clip / ten-question Flash benchmark. Default: prepare only.
No video/audio is uploaded. --run explicitly permits paid API requests with selected JPEGs.
Use the same model, same extracted AVIS and budget for fixed sampling and adaptive agents.
"""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CASES = [
    ("clip_a", "red", "blue", "ORBIT", "NOVA", "The delivery code is seven.",
     [("What delivery code was spoken?", ["seven", "7"], [0, 5]),
      ("What color is the background at second 2?", ["red"], [1, 3]),
      ("What color is the background at second 9?", ["blue"], [8, 10]),
      ("What word is displayed in the second half?", ["nova"], [6, 12]),
      ("When does the background first change color?", ["6", "six"], [5, 7])]),
    ("clip_b", "green", "yellow", "MAP", "DOOR", "The meeting starts at nine.",
     [("When does the speaker say the meeting starts?", ["nine", "9"], [0, 5]),
      ("What word appears at second 2?", ["map"], [1, 3]),
      ("What color is the background at second 9?", ["yellow"], [8, 10]),
      ("What word appears at the end?", ["door"], [10, 12]),
      ("What color was the background before it changed to yellow?", ["green"], [0, 6])]),
]


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name,c1,c2,t1,t2,spoken,questions in CASES:
        path = root / (name + ".mp4")
        # Synthetic visuals + synthesized speech; no external source or protected music.
        subprocess.run(["ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"color=c={c1}:s=640x360:r=12:d=6",
            "-f", "lavfi", "-i", f"color=c={c2}:s=640x360:r=12:d=6",
            "-f", "lavfi", "-i", f"flite=text='{spoken}':voice=slt",
            "-filter_complex", f"[0:v]drawtext=text={t1}:fontsize=48:fontcolor=white:x=(w-tw)/2:y=(h-th)/2[a];"
                               f"[1:v]drawtext=text={t2}:fontsize=48:fontcolor=black:x=(w-tw)/2:y=(h-th)/2[b];"
                               "[a][b]concat=n=2:v=1:a=0[v];[2:a]apad[aud]",
            "-map", "[v]", "-map", "[aud]", "-t", "12", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(path)], check=True)
        manifest.append({"video": str(path.resolve()), "spoken": spoken,
                         "questions": [{"question": q, "keywords": kws, "interval_s": interval}
                                       for q,kws,interval in questions]})
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def score(answers, questions):
    """Keyword score is an indicator, not semantic correctness; review raw answers manually."""
    rows = []
    for a,q in zip(answers,questions):
        text = a["answer"].casefold()
        lo,hi = q["interval_s"]
        rows.append({"question": q["question"], "answer": a["answer"], "status": a["answer_status"],
                     "keyword_match": a["answer_status"] == "answered" and any(k in text for k in q["keywords"]),
                     "timestamp_overlap": any(e["end_s"] >= lo and e["start_s"] <= hi for e in a.get("evidence", [])),
                     "evidence": a.get("evidence", []), "expected": q})
    return rows


def evaluate(manifest, root, budget):
    from engine.context import ProcessingContext
    from engine.stages import resolve_target, probe_media, extract_audio, transcribe, build_avis
    from engine.evidence_agent import EvidenceAgent
    from engine.provider import load_config
    config = load_config(prefer_deepseek=True)
    results = []
    for idx,case in enumerate(manifest):
        qs = [q["question"] for q in case["questions"]]
        ctx = ProcessingContext(target=case["video"], questions=qs, level="l2", privacy_mode="remote_visual",
                                budget_cny=budget, cache_dir=str(root/"local-cache"),
                                work_dir=tempfile.mkdtemp(dir=root, prefix="cold_"))
        ctx.video_metadata["asr_language"] = "en"
        started = time.monotonic()
        for stage in (resolve_target,probe_media,extract_audio,transcribe,build_avis):
            if not stage(ctx):
                raise RuntimeError(f"Local AVIS failed: {ctx.errors}")
        extraction_s = time.monotonic()-started
        # Alternate first variant by clip, since provider cache cannot be cleared by the client.
        modes = (False,True) if idx%2 == 0 else (True,False)
        for repeat in (0,1):
            for fixed in modes:
                run = ProcessingContext(target=ctx.target, questions=qs, level=ctx.level,
                                        privacy_mode=ctx.privacy_mode, budget_cny=budget,
                                        work_dir=tempfile.mkdtemp(dir=root,prefix="run_"))
                run.local_video_path = ctx.local_video_path
                run.video_metadata = copy.deepcopy(ctx.video_metadata)
                run.avis = copy.deepcopy(ctx.avis)
                t = time.monotonic()
                EvidenceAgent(run, config=config).run(fixed_baseline=fixed)
                latency = time.monotonic()-t
                results.append({"video": case["video"], "mode": "fixed_uniform" if fixed else "adaptive",
                                "repeat": repeat, "shared_avis_extraction_s": extraction_s,
                                "answer_latency_s": latency,
                                "estimated_cold_total_s": extraction_s+latency if repeat==0 else None,
                                "usage": run.avis["metadata"]["agent_usage"],
                                "frames": run.avis["metadata"]["agent_frames_sent"],
                                "scores": score(run.avis["answers"], case["questions"]), "warnings": run.warnings})
                (root/"results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
                if run.avis["metadata"]["agent_usage"]["unknown_usage_requests"]:
                    raise RuntimeError("Stopped remaining benchmark runs: provider usage incomplete; avoid unmetered charges.")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--run", action="store_true", help="Opt in to paid remote image/text calls (8 runs total)")
    parser.add_argument("--budget-cny", type=float, help="Peak-estimated budget per run, not a provider hard limit")
    args = parser.parse_args()
    if args.run and (args.budget_cny is None or not 0 < args.budget_cny <= 10):
        parser.error("--run requires --budget-cny > 0 and <= 10")
    manifest = prepare(args.out)
    if args.run:
        evaluate(manifest, args.out, args.budget_cny)
        print("Results:", args.out/"results.json")
    else:
        print("Prepared video fixtures and manifest only; no API calls.")


if __name__ == "__main__":
    main()
