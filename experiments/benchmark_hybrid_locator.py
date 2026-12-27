#!/usr/bin/env python3
"""Offline DynamicVideoBench frame-evidence coverage diagnostic. NOT model accuracy.
No API keys, no external data, and no paid calls. Never passes labels to selector.
Dataset is the directory containing manifest.json, questions.jsonl, private/answers.jsonl.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine.adaptive_frames import scan_events, select_times, uniform

def diagnostic(dataset,workers=3):
    vids=json.loads((dataset/"manifest.json").read_text(encoding="utf-8"))["videos"]
    def run(v):
        start=time.monotonic();d=v["duration_s"]
        events,n,rate=scan_events(dataset/v["video"],0,d)
        initial=select_times(0,d,events,rate,8,initial=True)
        review=select_times(0,d,events,rate,16,existing=initial)
        return v["id"],{"fixed8":uniform(0,d,8),"fixed24":uniform(0,d,24),
            "hybrid8":initial,"hybrid_full":initial+review,"scan_s":time.monotonic()-start,"events":len(events)}
    # Ground truth is read only after all candidate selection, and never given to any model.
    with ThreadPoolExecutor(max_workers=workers) as ex: plans=dict(ex.map(run,vids))
    gold=[json.loads(l) for l in (dataset/"private"/"answers.jsonl").read_text(encoding="utf-8").splitlines()]
    rows=defaultdict(lambda:defaultdict(lambda:{"n":0,"any":0,"all":0}))
    for g in gold:
        if g["modality"]!="visual":continue
        for mode in ("fixed8","fixed24","hybrid8","hybrid_full"):
            ts=plans[g["video_id"]][mode]; hits=[any(e["start_s"]<=t<e["end_s_exclusive"] for t in ts) for e in g["evidence"]]
            for key in (g["family"],"overall"):
                row=rows[key][mode];row["n"]+=1;row["any"]+=bool(hits and any(hits));row["all"]+=bool(hits and all(hits))
    return {"clips":len(vids),"mean_local_scan_s":statistics.mean(x["scan_s"] for x in plans.values()),
            "mean_frame_counts":{m:statistics.mean(len(x[m]) for x in plans.values()) for m in ("fixed8","fixed24","hybrid8","hybrid_full")},
            "coverage":rows}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--dataset",required=True,type=Path);p.add_argument("--out",type=Path);p.add_argument("--workers",type=int,default=3);a=p.parse_args()
    r=diagnostic(a.dataset,a.workers);t=json.dumps(r,indent=2)
    if a.out:a.out.write_text(t,encoding="utf-8")
    print(t)
if __name__=="__main__":main()
