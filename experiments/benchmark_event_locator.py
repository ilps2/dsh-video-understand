#!/usr/bin/env python3
"""Offline evidence-interval coverage, NOT model accuracy. No API calls."""
import argparse
import collections
import concurrent.futures
import json
import statistics
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine.event_index import plan_event_frames,scan_index
from engine.adaptive_frames import uniform,scan_events,select_times
from engine.hybrid_agent import track_needed

def run(root,workers):
    videos=json.loads((root/"manifest.json").read_text(encoding="utf-8"))["videos"]
    qs=collections.defaultdict(list)
    for line in (root/"questions.jsonl").read_text(encoding="utf-8").splitlines():
        q=json.loads(line)
        if q["modality"]=="visual":qs[q["video_id"]].append(q["question_en"])
    def plan(v):
        d=v["duration_s"];p=root/v["video"];tracking=any(track_needed(q) for q in qs[v["id"]])
        t=time.monotonic();idx=scan_index(p,0,d,tracking=tracking)
        new=plan_event_frames(0,d,idx,8,initial=True,tracking=tracking)
        full=new+plan_event_frames(0,d,idx,16,existing=new,tracking=tracking)
        elapsed=time.monotonic()-t
        events,_,rate=scan_events(p,0,d)
        old=select_times(0,d,events,rate,8,initial=True)
        old_full=old+select_times(0,d,events,rate,16,existing=old)
        return v["id"], {"fixed8":uniform(0,d,8),"fixed24":uniform(0,d,24),
            "old8":old,"old24":old_full,"event8":new,"event24":full,"scan_s":elapsed,"tracks":len(idx["tracks"])}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:plans=dict(ex.map(plan,videos))
    # Open gold only after every plan was computed.
    gold=[json.loads(l) for l in (root/"private"/"answers.jsonl").read_text(encoding="utf-8").splitlines()]
    modes=("fixed8","fixed24","old8","old24","event8","event24")
    result=collections.defaultdict(lambda:collections.defaultdict(lambda:{"n":0,"any":0,"all":0}))
    for g in gold:
        if g["modality"]!="visual":continue
        for m in modes:
            ts=plans[g["video_id"]][m]
            hits=[any(e["start_s"]<=t<e["end_s_exclusive"] for t in ts) for e in g["evidence"]]
            for key in (g["family"],"overall"):
                row=result[key][m];row["n"]+=1;row["any"]+=bool(hits and any(hits));row["all"]+=bool(hits and all(hits))
    return {"clips":len(videos),"mean_event_scan_s":statistics.mean(x["scan_s"] for x in plans.values()),"coverage":result}
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--dataset",type=Path,required=True);p.add_argument("--out",type=Path);p.add_argument("--workers",type=int,default=3);a=p.parse_args()
    s=json.dumps(run(a.dataset,a.workers),indent=2)
    if a.out:a.out.write_text(s,encoding="utf-8")
    print(s)
