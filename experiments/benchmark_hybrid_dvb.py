#!/usr/bin/env python3
"""Blind 8/24 uniform vs AVIS Hybrid on a DynamicVideoBench dataset.

Default: validate dataset only. --run opts into paid official Flash calls.
Visual track only: exclude audio questions; compare same clips/questions and price
bands. Native-video baselines belong in a separate runner, not the product.
"""
import argparse
from collections import defaultdict
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine.adaptive_frames import uniform
from engine.context import ProcessingContext
from engine.hybrid_agent import HybridAgent
from engine.evidence_agent import BudgetStop
from engine.pipeline import run_pipeline

def load_scorer(path):
    spec=importlib.util.spec_from_file_location("dvb_scorer",path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,type=Path)
    p.add_argument("--scorer",type=Path,help="Path to DynamicVideoBench score.py (default: dataset parent)")
    p.add_argument("--out",type=Path,default=Path("hybrid_benchmark.json"))
    p.add_argument("--run",action="store_true")
    p.add_argument("--budget-cny",type=float,help="Total conservative peak-price bound for all modes")
    a=p.parse_args()
    if a.run and (a.budget_cny is None or not math.isfinite(a.budget_cny) or a.budget_cny<=0):
        p.error("--run requires a positive finite --budget-cny")
    videos=json.loads((a.dataset/"manifest.json").read_text(encoding="utf-8"))["videos"]
    questions=defaultdict(list)
    for line in (a.dataset/"questions.jsonl").read_text(encoding="utf-8").splitlines():
        q=json.loads(line)
        if q["modality"]=="visual":questions[q["video_id"]].append(q)
    if len(videos)!=50 or sum(map(len,questions.values()))!=92:raise ValueError("Expected 50 clips and 92 visual questions")
    if not a.run:
        print("Validated 50 clips, 92 visual questions. No API calls.");return
    scorer=load_scorer(a.scorer or a.dataset.parent/"score.py")
    modes=("fixed8","fixed24","hybrid")
    records=defaultdict(list);predictions=defaultdict(list);spent=0;stopped=None
    def report():
        # Answer key only loaded in local scorer after predictions; never included
        # in prompt, provider request, public artifact or API call.
        gold=[g for g in scorer.read_jsonl(a.dataset/"private"/"answers.jsonl") if g["modality"]=="visual"]
        result={}
        for m in modes:
            summary,detail=scorer.score(gold,predictions[m])
            result[m]={"summary":summary,"per_question":detail,"clips":records[m],
                       "estimated_peak_cny":sum(x["usage"].get("estimated_cost_cny_peak",0) for x in records[m])}
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(json.dumps({"modes":result,"total_peak_estimate_cny":spent,"stopped":stopped},indent=2,ensure_ascii=False),encoding="utf-8")
    for idx,v in enumerate(videos):
        q=questions[v["id"]]
        for mode in modes[idx%3:]+modes[:idx%3]:
            remaining=a.budget_cny-spent
            if remaining<=0:stopped="budget";report();return
            with tempfile.TemporaryDirectory(prefix="avis-dvb-") as tmp:
                path=str((a.dataset/v["video"]).resolve())
                ctx=ProcessingContext(target=path,questions=[x["question_en"] for x in q],no_download=True,
                    level="l2",privacy_mode="remote_visual",hybrid=(mode=="hybrid"),budget_cny=remaining,
                    work_dir=tmp,cache_dir=str(Path(tmp)/"cache"))
                start=time.monotonic()
                if mode=="hybrid":
                    result=run_pipeline(ctx)
                    answers=result.get("answers",[])
                    usage=result.get("usage",{})
                    frames=result.get("routing",{}).get("frames_sent",0)
                else:
                    # Same image model/protocol and questions; fixed baselines use
                    # only cheap direct timestamped images, as modern video APIs do.
                    ctx.local_video_path=path;ctx.video_metadata["duration_s"]=v["duration_s"]
                    agent=HybridAgent(ctx)
                    try:
                        out,_=agent.assess(agent.prefix(),list(range(1,len(q)+1)),
                                           uniform(0,v["duration_s"],int(mode[5:])),"high","fixed")
                        answers=[out[i] for i in sorted(out)]
                    except BudgetStop:answers=[]
                    except Exception:answers=[]
                    finally:
                        if agent.frame_dir is not None:shutil.rmtree(agent.frame_dir,ignore_errors=True)
                    usage=agent.meter.summary();frames=agent.sent_frames
                elapsed=time.monotonic()-start
                spent+=usage.get("estimated_cost_cny_peak",0)
                for question,ans in zip(q,answers):
                    status="answered" if ans["answer_status"]=="answered" else "insufficient_evidence"
                    predictions[mode].append({"question_id":question["question_id"],"status":status,"answer":ans["answer"],
                        "evidence_s":[e["start_s"] for e in ans.get("evidence",[]) if e["source"].startswith("visual_")]})
                records[mode].append({"video_id":v["id"],"elapsed_s":elapsed,"frames":frames,"usage":usage})
                if not usage or usage.get("unknown_usage_requests") or usage.get("requests",0)==0:
                    stopped="unknown usage, API unavailable or budget stopped";report();return
                report()
    print("Saved",a.out)
if __name__=="__main__":main()
