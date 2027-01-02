#!/usr/bin/env python3
"""Question-only baselines: offline learned prior and opt-in DeepSeek text guesses.

The offline prior learns from independent synthetic seeds, never the evaluated
seed or private answers. The live mode sends only the same public question text,
no video, frames, IDs, durations, event metadata, seed, or ground truth.
No API calls without explicit --run and positive budget.
"""
import argparse, collections, hashlib, json, math, os, sys, time
from pathlib import Path
from generate import spec_pairs, validate_pairs
from score import score, exact, read_jsonl, norm

def best(answers):
    """Most likely exact answer or tolerance-aware numeric guess from training data."""
    c=collections.Counter()
    intervals=collections.defaultdict(int)
    for a in answers:
        if a["type"]=="number":
            # Guess only tenths (requested precision) and account for tolerances.
            l=math.ceil((a["canonical"]-a.get("absolute_tolerance",0)-1e-9)*10)
            r=math.floor((a["canonical"]+a.get("absolute_tolerance",0)+1e-9)*10)
            for t in range(l,r+1):intervals[t]+=1
        else:c[norm(a["canonical"])]+=1
    choices=[(n,str(t/10)) for t,n in intervals.items()]+[(n,a) for a,n in c.items()]
    if not choices:return "UNKNOWN"
    n,v=max(choices,key=lambda x:(x[0],x[1]))
    return v

def train(count=128,salt="independent-prior-v02"):
    data=collections.defaultdict(list)
    for i in range(count):
        for s in spec_pairs(hashlib.sha256(f"{salt}/{i}".encode()).hexdigest()):
            for q in s["questions"]:
                if q["modality"]=="visual":data[q["question_en"]].append(q["answer"])
    return {q:best(v) for q,v in data.items()}

def prior_predictions(public,prior):
    return [{"question_id":q["question_id"],"status":"answered","answer":prior.get(q["question_en"],"UNKNOWN"),"evidence_s":[]} for q in public]

def audit_seeds(train_n=128,test_n=64):
    prior=train(train_n);by=collections.defaultdict(lambda:[0,0]);total=[0,0];pair_correct=0;pairs=0
    for i in range(test_n):
        s=spec_pairs(hashlib.sha256(f"independent-holdout-v02/{i}".encode()).hexdigest());validate_pairs(s)
        paired=collections.defaultdict(list)
        for clip in s:
            for q in clip["questions"]:
                if q["modality"]!="visual":continue
                hit=exact(prior.get(q["question_en"],"UNKNOWN"),q["answer"])
                total[0]+=int(hit);total[1]+=1
                # Public question text is the only predictor input; reporting
                # groups use the private pair type after scoring.
                key=clip["pair_type"]+"/"+q["qid"]
                by[key][0]+=int(hit);by[key][1]+=1
                if q["primary"]:paired[clip["pair_id"]].append(hit)
        for v in paired.values():pairs+=1;pair_correct+=int(len(v)==2 and all(v))
    return {"train_seeds":train_n,"test_seeds":test_n,"correct":total[0],"questions":total[1],
            "accuracy":total[0]/total[1],"paired_primary":{"correct":pair_correct,"pairs":pairs},
            "by_type_question":{k:{"correct":v[0],"questions":v[1],"accuracy":v[0]/v[1]} for k,v in sorted(by.items())}}

def build_body(qs,model="deepseek-flash"):
    """Construct a question-only request; never include private metadata."""
    return {"model":model,"thinking":{"type":"disabled"},"response_format":{"type":"json_object"},"max_tokens":512,
              "messages":[{"role":"user","content":"You have no video or image evidence. For each visual question, give your best guess if possible, even if uncertain. Separately mark whether evidence is sufficient (false when no video). Do not invent timestamps as evidence. Return only JSON {\"answers\":[{\"id\":1,\"guess\":\"...\",\"evidence_sufficient\":false}]}. Questions: "+json.dumps([{"id":i+1,"question":q["question_en"]} for i,q in enumerate(qs)],ensure_ascii=False)}]}
def model_guess(public,budget,engine_root):
    sys.path.insert(0,str(engine_root.resolve()))
    from engine.evidence_agent import Meter, request, parse_json, BudgetStop
    from engine.provider import DEEPSEEK_URL, FLASH
    key=os.getenv("DEEPSEEK_API_KEY")
    if not key:raise SystemExit("Missing DeepSeek Secret; no calls")
    meter=Meter(budget);pred=[];stopped=None;model_abstains=0;calls=[]
    groups=collections.defaultdict(list)
    for q in public:groups[q["video_id"]].append(q)
    for qs in groups.values():
        # Only numbered public question strings. No source IDs, time ranges,
        # filenames, answer hints or other evidence. Encourage best guesses
        # separately from a declaration of actual evidence sufficiency.
        body=build_body(qs,FLASH)
        start=time.monotonic()
        attempted=False;recorded=False
        try:
            meter.reserve(body,images=0)
            attempted=True
            resp=request(body,key,DEEPSEEK_URL);meter.record(resp.get("usage",{}));recorded=True
            if meter.unknown:stopped="unknown_usage";break
            if meter.peak>budget+1e-8:stopped="budget_estimate_exceeded";break
            x=parse_json(resp["choices"][0]["message"]["content"])
            ans={a["id"]:a for a in x.get("answers",[]) if isinstance(a,dict) and type(a.get("id")) is int}
        except BudgetStop:stopped="budget";break
        except Exception as e:
            # No retry: network/API request may already have been billed.
            if attempted and not recorded:meter.record({})
            stopped=type(e).__name__;break
        calls.append({"questions":len(qs),"elapsed_s":time.monotonic()-start})
        for i,q in enumerate(qs,1):
            a=ans.get(i,{})
            v=a.get("guess")
            if a.get("evidence_sufficient") is not True:model_abstains+=1
            pred.append({"question_id":q["question_id"],"status":"answered" if isinstance(v,str) and v.strip() or type(v) in (int,float) else "insufficient_evidence","answer":v,"evidence_s":[]})
    return pred,{"usage":meter.summary(),"stopped":stopped,"model_declared_evidence_insufficient":model_abstains,"calls":calls}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--audit",action="store_true");p.add_argument("--train-seeds",type=int,default=128);p.add_argument("--test-seeds",type=int,default=64)
    p.add_argument("--run",action="store_true");p.add_argument("--budget-cny",type=float)
    p.add_argument("--engine-root",type=Path,default=Path(__file__).resolve().parents[2])
    a=p.parse_args()
    if not 1<=a.train_seeds<=1024 or not 1<=a.test_seeds<=1024:p.error("seed count must be 1..1024")
    out={}
    if a.audit or a.dataset is None:out["cross_seed_prior_audit"]=audit_seeds(a.train_seeds,a.test_seeds)
    if a.run and (a.dataset is None or a.budget_cny is None or not math.isfinite(a.budget_cny) or not 0<a.budget_cny<=1.2):
        p.error("--run requires dataset and explicit positive budget ≤1.2")
    if a.dataset:
        public=[q for q in read_jsonl(a.dataset/"questions.jsonl") if q["modality"]=="visual"]
        assert len(public) in (22,92), "Use a complete quick or full dataset"
        prior=prior_predictions(public,train(a.train_seeds))
        guesses,meta=model_guess(public,a.budget_cny,a.engine_root) if a.run else (None,None)
        # Read hidden answers only after predictions are collected.
        gold=[g for g in read_jsonl(a.dataset/"private"/"answers.jsonl") if g["modality"]=="visual"]
        out["offline_prior"]=score(gold,prior)[0]
        if guesses is not None:
            out["model_no_video"]={"summary":score(gold,guesses)[0],**meta}
    if a.out:a.out.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
