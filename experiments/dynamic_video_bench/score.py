#!/usr/bin/env python3
"""Deterministic grader. Only the grader, never evaluated models, reads private answers."""
import argparse
import collections
import json
import math
from pathlib import Path
import re
import statistics
import unicodedata

def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]

def norm(v):
    text=unicodedata.normalize("NFKC",str(v)).strip().casefold()
    return text.strip(" .。!！?？'\"“”‘’").strip()

def exact(answer,gold):
    if answer is None or isinstance(answer,(list,dict,bool)):return False
    if gold["type"]=="number":
        if isinstance(answer,(int,float)):value=float(answer)
        else:
            match=re.fullmatch(r"\s*([+-]?\d+(?:\.\d+)?)\s*(?:s|sec|seconds?|秒|次|个)?\s*",unicodedata.normalize("NFKC",str(answer)),re.I)
            if not match:return False
            value=float(match.group(1))
        return math.isfinite(value) and abs(value-gold["canonical"])<=gold.get("absolute_tolerance",0)+1e-9
    return norm(answer) in {norm(a) for a in gold.get("aliases",[gold["canonical"]])}

def times(row):
    v=row.get("evidence_s",[])
    if isinstance(v,(int,float)):v=[v]
    return [float(x) for x in v if isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)] if isinstance(v,list) else []

def evidence_scores(row,gold,tol=.15,key="literal_evidence_s"):
    """Timestamp overlap only, not independent proof of semantic correctness.
    Distinct actual timestamps satisfy each required event group at most once.
    Alternative instances (e.g. repeated identical TARGET code) share one group.
    Legacy results without provenance are unknown, not counted as observed.
    """
    if key not in row:return None,None
    points=sorted(set(times({"evidence_s":row[key]})))
    groups=gold.get("evidence_groups",[[e] for e in gold.get("evidence",[])])
    if "evidence_groups" not in gold and gold.get("pair_type")=="long_early_fleeting" and len(groups)>1 and gold["answer"]["type"]!="number":
        groups=[gold["evidence"]]
    edges=[[i for i,x in enumerate(points) if any(e["start_s"]-tol<=x<e["end_s_exclusive"]+tol for e in group)] for group in groups]
    matched={}
    def assign(group,seen):
        for i in edges[group]:
            if i in seen:continue
            seen.add(i)
            if i not in matched or assign(matched[i],seen):
                matched[i]=group
                return True
        return False
    for group in range(len(groups)):assign(group,set())
    return bool(matched),bool(groups and len(matched)==len(groups))
def aggregate(rows):
    n=len(rows);answered=sum(r["status"]=="answered" for r in rows)
    correct=sum(r["correct"] for r in rows)
    return {"questions":n,"answered":answered,"correct":correct,
            "accuracy_all":round(correct/n,4) if n else None,
            "accuracy_answered":round(correct/answered,4) if answered else None,
            "coverage":round(answered/n,4) if n else None,
            "evidence_eligible":sum(r.get("evidence_eligible",True) for r in rows),
            "evidence_known":sum(r["evidence_eligible"] and r["evidence_any_overlap"] is not None for r in rows),
            "evidence_any_overlap":sum(r["evidence_any_overlap"] is True for r in rows),
            "evidence_all_events_covered":sum(r["evidence_all_events_covered"] is True for r in rows),
            "correct_and_literal_citation_covered":sum(r["correct"] and r["evidence_all_events_covered"] is True for r in rows),
            "observed_known":sum(r["evidence_eligible"] and r["observed_any_overlap"] is not None for r in rows),
            "observed_all_events_covered":sum(r["observed_all_events_covered"] is True for r in rows),
            "insufficient":sum(r["status"]=="insufficient_evidence" for r in rows),
            "unsupported":sum(r["status"]=="unsupported" for r in rows),
            "missing":sum(r["status"]=="missing" for r in rows)}

def score(gold,preds):
    expected={r["question_id"]:r for r in gold}
    p={}
    for x in preds:
        q=x["question_id"]
        if q not in expected:raise ValueError(f"Unknown question ID: {q}")
        if q in p:raise ValueError(f"Duplicate question ID: {q}")
        p[q]=x
    details=[]
    for q,g in expected.items():
        a=p.get(q)
        status=(a or {}).get("status","answered" if a else "missing")
        if status not in ("answered","insufficient_evidence","unsupported","missing"):
            raise ValueError(f"Unknown status {status}")
        hit=status=="answered" and exact(a.get("answer"),g["answer"])
        ea,eb=evidence_scores(a or {},g)
        oa,ob=evidence_scores(a or {},g,key="observed_s")
        details.append({"question_id":q,"family":g["family"],"modality":g["modality"],"pair_id":g["pair_id"],
                        "primary":g["primary"],"pair_type":g.get("pair_type",g["family"]),"status":status,"correct":hit,
                        "evidence_eligible":bool(g.get("evidence")),
                        "evidence_any_overlap":ea,"evidence_all_events_covered":eb,"observed_any_overlap":oa,"observed_all_events_covered":ob})
    summary=aggregate(details)
    for group in ("family","modality"):
        by=collections.defaultdict(list)
        for d in details:by[d[group]].append(d)
        summary["by_"+group]={k:aggregate(v) for k,v in sorted(by.items())}
    absence=[d for d,g in zip(details,expected.values()) if g["answer"]["type"]!="number" and norm(g["answer"]["canonical"])=="absent"]
    summary["absence_controls"]=aggregate(absence)
    summary["absence_controls"]["false_claims"]=sum(d["status"]=="answered" and not d["correct"] for d in absence)
    pairs=collections.defaultdict(list)
    for d in details:
        if d["primary"]:pairs[d["pair_id"]].append(d["correct"])
    valid=[x for x in pairs.values() if len(x)==2]
    summary["paired_primary"]={"pairs":len(valid),"both_correct":sum(all(x) for x in valid),
                               "accuracy":round(sum(all(x) for x in valid)/len(valid),4) if valid else None}
    pair_types=collections.defaultdict(lambda:collections.defaultdict(list))
    for d in details:
        if d["primary"]:pair_types[d["pair_type"]][d["pair_id"]].append(d["correct"])
    summary["paired_primary_by_type"]={}
    for typ,ps in sorted(pair_types.items()):
        complete=[v for v in ps.values() if len(v)==2]
        summary["paired_primary_by_type"][typ]={"pairs":len(complete),"both_correct":sum(all(v) for v in complete)}
    return summary,details

def ledger(calls,correct):
    if not calls:return None
    # Worker rows are clips, and may contain a screening + review request.
    # Legacy scorer input may instead contain one row per raw API request.
    clip_rows=any("api_requests" in c for c in calls)
    known=all(type(c.get("api_requests")) is int and c["api_requests"]>=0 for c in calls)
    out={"records":len(calls),"requests":sum(c["api_requests"] for c in calls) if clip_rows and known else (None if clip_rows else len(calls)),
         "request_count_kind":"api_requests" if clip_rows and known else ("unknown" if clip_rows else "legacy_request_rows"),
         "cost_cny_reported":0.0,"cost_missing":0,
                    "input_tokens_reported":0,"output_tokens_reported":0,"cache_hit_tokens_reported":0}
    seen=set();lats=[]
    for c in calls:
        rid=c["request_id"]
        if rid in seen:raise ValueError(f"Duplicate request_id {rid}; avoid billing double-counting!")
        seen.add(rid)
        for k in ("input_tokens","output_tokens","cache_hit_tokens"):
            v=c.get(k)
            if isinstance(v,int) and not isinstance(v,bool) and v>=0:out[k+"_reported"]+=v
        cost=c.get("cost_cny")
        if type(cost) in (int,float) and math.isfinite(cost) and cost>=0:out["cost_cny_reported"]+=cost
        else:out["cost_missing"]+=1
        elapsed=c.get("elapsed_s")
        if type(elapsed) in (int,float) and math.isfinite(elapsed) and elapsed>=0:lats.append(elapsed)
    out["mean_record_elapsed_s"]=statistics.mean(lats) if lats else None
    # A clip's end-to-end elapsed time is NOT API request latency.
    out["mean_request_latency_s"]=None if clip_rows else out["mean_record_elapsed_s"]
    out["cost_cny_per_correct_answer"]=out["cost_cny_reported"]/correct if correct and not out["cost_missing"] else None
    out["cost_cny_reported"]=round(out["cost_cny_reported"],8)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--predictions",type=Path,required=True)
    p.add_argument("--calls",type=Path)
    p.add_argument("--out",type=Path,default=Path("scores.json"))
    args=p.parse_args()
    gold=read_jsonl(args.dataset/"private"/"answers.jsonl")
    summary,details=score(gold,read_jsonl(args.predictions))
    summary["request_ledger"]=ledger(read_jsonl(args.calls),summary["correct"]) if args.calls else None
    data={"summary":summary,"per_question":details}
    args.out.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
