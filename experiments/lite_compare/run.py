#!/usr/bin/env python3
"""Same fresh 50-clip visual benchmark, actual AVIS Hybrid vs native Qwen MP4.
No paid calls unless --run with explicit total conservative budget.
No answers, seed, private temporary URLs, raw responses or key appear in logs/artifact.
"""
import argparse
import base64
import collections
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from engine.context import ProcessingContext
from engine.pipeline import run_pipeline
from engine.evidence_agent import NoRedirect, parse_json
from score import score, ledger, read_jsonl

MODEL="qwen3.8-flash"
NATIVE_FPS=2
NATIVE_OUT=512
DEEPSEEK_URL="https://api.deepseek.com/v1/models"
NATIVE_RATES={"domestic":(.8,.1,2.7),"international":(1.094,.117,3.427)}
def provider_config(url):
    p=urlsplit(url.strip())
    host=p.hostname or ""
    # Permit only verified official Alibaba API hosts, not arbitrary redirects or proxy providers.
    if p.scheme!="https" or p.username or p.password or p.port or p.query or p.fragment:
        raise ValueError("Invalid official Base URL")
    if host not in ("dashscope.aliyuncs.com","dashscope-intl.aliyuncs.com","dashscope-us.aliyuncs.com") and not host.endswith(".maas.aliyuncs.com"):
        raise ValueError("Invalid official Base URL host")
    if p.path.rstrip("/") not in ("/compatible-mode/v1","/compatible-mode/v1/chat/completions"):
        raise ValueError("Invalid OpenAI-compatible Base URL path")
    base=url.rstrip("/")
    if base.endswith("/chat/completions"):base=base[:-len("/chat/completions")]
    band="domestic" if host=="dashscope.aliyuncs.com" or ".cn-beijing.maas.aliyuncs.com" in host else "international"
    return base+"/chat/completions",band

def http_json(url,key,body=None,timeout=180):
    r=urllib.request.Request(url,data=None if body is None else json.dumps(body,ensure_ascii=False).encode(),
         headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
    try:
        with urllib.request.build_opener(NoRedirect()).open(r,timeout=timeout) as response:
            return json.load(response),None
    except urllib.error.HTTPError as e:return None,"HTTP "+str(e.code)
    except Exception as e:return None,type(e).__name__

def price_usage(usage,band):
    p=usage["prompt_tokens"];o=usage["completion_tokens"]
    cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens",0)
    if any(type(x) is not int or x<0 for x in (p,o,cached)) or cached>p:raise ValueError("Invalid usage")
    a,b,c=NATIVE_RATES[band]
    estimate=((p-cached)*a+cached*b+o*c)/1e6
    # Always reserve and track international published rates as conservative bound.
    a,b,c=NATIVE_RATES["international"]
    conservative=((p-cached)*a+cached*b+o*c)/1e6
    return p,o,cached,estimate,conservative

def native_reserve(duration):
    # 2048000 max video frame pixels / 32^2 + margin; count/video conversion
    # from official docs, 2 fps and 512 generated-token limit. Conservative,
    # but an estimate rather than a merchant hard cap.
    n=math.ceil(duration*NATIVE_FPS)+4
    a,_,c=NATIVE_RATES["international"]
    return ((n*2050+4500)*a+NATIVE_OUT*c)/1e6

def native_call(path,v,qs,url,key,band):
    start=time.monotonic()
    data=base64.b64encode(path.read_bytes()).decode()
    if len(data)>9_500_000:raise ValueError("Video exceeds inline limit")
    prompt=("Answer the following questions about this video. Use only visible evidence, ignore narration. "
            "Do not count repeated appearances of the same object as new objects. "
            "For counts, order, timing, tracking or occlusion, mark insufficient evidence if uncertain. "
            "Return only JSON {\"answers\":[{\"id\":1,\"answer\":\"short exact English string or numeric value\","
            "\"status\":\"answered\",\"evidence_s\":[1.0]}]}. "
            "For uncertain answers use status insufficient_evidence. Use accurate timestamps in seconds. "
            "Questions: "+json.dumps([{"id":i+1,"question":q["question_en"]} for i,q in enumerate(qs)]))
    body={"model":MODEL,"messages":[{"role":"user","content":[
         {"type":"video_url","video_url":{"url":"data:video/mp4;base64,"+data},"fps":NATIVE_FPS},
         {"type":"text","text":prompt}]}],"max_tokens":NATIVE_OUT,"enable_thinking":False,"temperature":0}
    result,error=http_json(url,key,body)
    elapsed=time.monotonic()-start;rows=[]
    rec={"elapsed_s":elapsed,"error":error,"request_id":"native-"+v["id"],"bytes_uploaded":len(data),"model":MODEL}
    if error:return rows,rec,None
    try:
        p,o,h,cost,reserve=price_usage(result["usage"],band)
        rec.update(input_tokens=p,output_tokens=o,cache_hit_tokens=h,cost_cny=cost,conservative_cost_cny=reserve)
    except Exception:
        rec["error"]="missing_usage";return rows,rec,None
    try:
        obj=parse_json(result["choices"][0]["message"]["content"])
        entries={x["id"]:x for x in obj["answers"] if isinstance(x,dict) and type(x.get("id")) is int}
        for i,q in enumerate(qs,1):
            row=entries.get(i,{})
            val=row.get("answer")
            status="answered" if row.get("status")=="answered" and val is not None else "insufficient_evidence"
            ts=row.get("evidence_s",[])
            if not isinstance(ts,list):ts=[]
            ts=[x for x in ts if type(x) in (int,float) and math.isfinite(x) and 0<=x<=v["duration_s"]]
            if not ts:status="insufficient_evidence"
            rows.append({"question_id":q["question_id"],"answer":val,"status":status,"evidence_s":ts})
    except Exception:rec["parse_error"]=True
    return rows,rec,reserve

def hybrid_call(path,v,qs,budget):
    with tempfile.TemporaryDirectory(prefix="avis-dvb-") as tmp:
        ctx=ProcessingContext(target=str(path),questions=[x["question_en"] for x in qs],no_download=True,
            level="l2",privacy_mode="remote_visual",hybrid=True,budget_cny=budget,work_dir=tmp,cache_dir=str(Path(tmp)/"cache"))
        ctx.video_metadata["asr_language"]="en"
        start=time.monotonic()
        # Pipeline log may contain recognized data; do not expose any in public CI.
        with open(os.devnull,"w") as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
            result=run_pipeline(ctx)
        elapsed=time.monotonic()-start
    usage=result.get("usage") or {}
    md=result.get("avis",{}).get("metadata",{})
    rec={"elapsed_s":elapsed,"request_id":"hybrid-"+v["id"],"frames":result.get("routing",{}).get("frames_sent",0),
         "scan_s":md.get("hybrid",{}).get("scan",{}).get("elapsed_s",0),
         "reviewed_questions":sum(len(x["questions"]) for x in md.get("hybrid",{}).get("rounds",[]) if x.get("stage")=="review"),
         "local_asr_skipped":bool(md.get("hybrid_asr_skipped")),"error":None,
         "warning_codes":[w.get("code") for w in result.get("warnings",[])],
         "error_codes":[e.get("code") for e in result.get("errors",[])]}
    if not usage or usage.get("unknown_usage_requests") or not usage.get("requests"):
        rec["error"]="missing_usage_or_no_request"
        if usage:
            rec["known_peak_cny"]=usage.get("estimated_cost_cny_peak",0)
            rec["known_offpeak_cny"]=usage.get("estimated_cost_cny_offpeak",0)
        return [],rec,None
    rec.update(input_tokens=usage["prompt_tokens"],output_tokens=usage["completion_tokens"],
        cache_hit_tokens=usage["prompt_cache_hit_tokens"],cost_cny=usage["estimated_cost_cny_offpeak"],
        conservative_cost_cny=usage["estimated_cost_cny_peak"],api_requests=usage["requests"])
    rows=[]
    for q,ans in zip(qs,result.get("answers",[])):
        rows.append({"question_id":q["question_id"],"answer":ans["answer"],
            "status":"answered" if ans["answer_status"]=="answered" else "insufficient_evidence",
            "evidence_s":[e["start_s"] for e in ans.get("evidence",[]) if e["source"].startswith("visual_")]})
    return rows,rec,usage["estimated_cost_cny_peak"]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset",required=True,type=Path);ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--run",action="store_true");ap.add_argument("--budget-cny",type=float,default=5)
    a=ap.parse_args();a.dataset=a.dataset.resolve()
    videos=json.loads((a.dataset/"manifest.json").read_text(encoding="utf-8"))["videos"]
    qs=collections.defaultdict(list)
    for q in read_jsonl(a.dataset/"questions.jsonl"):
        if q["modality"]=="visual":qs[q["video_id"]].append(q)
    assert len(videos)==50 and sum(map(len,qs.values()))==92
    for v in videos:
        p=a.dataset/v["video"]
        assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==v["sha256"]
    if not a.run:
        print("50 videos, 92 visual questions, hashes validated. No API calls.");return
    if not(0<a.budget_cny<=5):raise SystemExit("Invalid budget")
    a.out.mkdir(parents=True,exist_ok=True)
    ds=os.environ.get("DEEPSEEK_API_KEY","");qk=os.environ.get("DASHSCOPE_API_KEY","")
    if not ds or not qk or not os.environ.get("DASHSCOPE_BASE_URL",""):raise SystemExit("Missing benchmark Secret; no paid calls")
    url,band=provider_config(os.environ["DASHSCOPE_BASE_URL"])
    probe,err=http_json(DEEPSEEK_URL,ds,timeout=20)
    if err or not any(x.get("id")=="deepseek-flash" for x in probe.get("data",[])):raise SystemExit("DeepSeek preflight failed; no paid calls")
    spent=0;stopped=None;per=collections.defaultdict(list);pred=collections.defaultdict(list);started=time.monotonic()
    # Scorer alone reads ground truth. It must never become part of the provider prompt.
    gold=[g for g in read_jsonl(a.dataset/"private"/"answers.jsonl") if g["modality"]=="visual"]
    def save():
        output={}
        for mode in ("hybrid","native"):
            summary,detail=score(gold,pred[mode])
            valid=[c for c in per[mode] if c.get("cost_cny") is not None]
            summary["request_ledger"]=ledger(valid,summary["correct"])
            summary["conservative_total_cny"]=sum(c["conservative_cost_cny"] for c in valid)
            lat=[c["elapsed_s"] for c in valid]
            summary["p50_elapsed_s"]=statistics.median(lat) if lat else None
            summary["p95_elapsed_s"]=sorted(lat)[min(len(lat)-1,math.ceil(.95*len(lat))-1)] if lat else None
            output[mode]={"summary":summary,"per_question":detail,"calls":per[mode]}
        result={"models":{"hybrid":"deepseek-flash","native":MODEL},"native_fps":NATIVE_FPS,"native_price_band":band,
                "video_count":50,"visual_questions":92,"excluded_audio_questions":8,"stopped":stopped,
                "conservative_spend_cny":spent,"wall_s":time.monotonic()-started,"reports":output,
                "question_sha256":hashlib.sha256((a.dataset/"questions.jsonl").read_bytes()).hexdigest()}
        (a.out/"results.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    # Native first on the first clip to verify credential and MP4 support before spending
    # further; subsequently rotate order to reduce timing bias.
    for i,v in enumerate(videos):
        for mode in (("native","hybrid") if i%2==0 else ("hybrid","native")):
            remaining=a.budget_cny-spent
            hold=native_reserve(v["duration_s"]) if mode=="native" else min(.18,remaining)
            if remaining<hold or remaining<=0:
                stopped="budget";save();return
            path=a.dataset/v["video"]
            if mode=="native":rows,rec,conservative=native_call(path,v,qs[v["id"]],url,qk,band)
            else:rows,rec,conservative=hybrid_call(path,v,qs[v["id"]],min(remaining,.18))
            rec.update(video_id=v["id"],duration_s=v["duration_s"])
            pred[mode].extend(rows);per[mode].append(rec)
            if conservative is None:
                # No automatic retry. Reserve unknown requests conservatively and stop.
                if rec.get("error") not in ("HTTP 400","HTTP 401","HTTP 402","HTTP 403","HTTP 404","HTTP 422","HTTP 429"):
                    spent+=hold
                stopped=mode+":"+str(rec.get("error"));save();print("Stopped safely:",stopped,flush=True);return
            spent+=conservative
            save()
            print(f"{mode} {v['id']}: {len(rows)} answers; conservative spend {spent:.4f} CNY",flush=True)
    save()
    print("50 clips both modes complete.",flush=True)
if __name__=="__main__":main()
