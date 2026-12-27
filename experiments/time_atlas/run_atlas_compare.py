"""Blind same-clip Atlas single-image vs existing lightweight Hybrid. No paid calls without --run."""
import argparse,base64,collections,hashlib,json,math,os,statistics,sys,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if not (ROOT/"engine").is_dir():ROOT=Path(__file__).resolve().parents[1]/"avis-hybrid"
sys.path.insert(0,str(ROOT/"experiments/lite_compare"))
sys.path.append(str(ROOT))
from run import http_json,DEEPSEEK_URL
from compare import hybrid
from score import score, ledger, read_jsonl
from engine.evidence_agent import parse_json
from engine.hybrid_agent import track_needed
from atlas import build
ENDPOINT="https://api.deepseek.com/v1/chat/completions"
MODEL="deepseek-flash"
def atlas_call(path,v,qs,key):
    t=time.monotonic()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            jpg=Path(tmp)/"atlas.jpg"
            meta=build(path,v["duration_s"],jpg,tracking=any(track_needed(q["question_en"]) for q in qs))
            raw=jpg.read_bytes()
            encoded=base64.b64encode(raw).decode()
    except Exception as e:
        return [],{"elapsed_s":time.monotonic()-t,"error":"atlas_render_"+type(e).__name__,"request_id":"atlas-"+v["id"]},None
    prompt=("A single visual atlas summarizes one video. BASE is an actual sampled frame. "
            "Other tiles are actual cropped regions at labeled timestamps. The region coordinates are normalized (left,top,right,bottom). "
            "Identical sampled visual states may recur: sampled seconds and runs describe states, not unique objects. "
            "Paths and track fragments are uncertain local motion hypotheses, not semantic identities. Direction labels are net displacement, not proof of every motion. "
            "Never count repeated snapshots as different objects; overlapping paths can describe separate fragments but may be the same object. "
            "Do not infer unseen moments from absence in a crop. Answer only from visible evidence. "
            "Ignore narration. If insufficient, abstain. Return only JSON "
            '{"answers":[{"id":1,"answer":"short exact English string or numeric value","status":"answered","evidence_s":[1.0]}]}. '
            "Use actual shown source times in seconds; use multiple times for sequence and counting whenever needed. "
            "With no sufficient evidence use status insufficient_evidence. Questions: "+
            json.dumps([{"id":i+1,"question":q["question_en"]} for i,q in enumerate(qs)]))
    body={"model":MODEL,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+encoded,"detail":"high"}},{"type":"text","text":prompt}]}],
          "max_tokens":512,"thinking":{"type":"disabled"}}
    # Official single-image cap 1024 visual tokens; reserve text UTF8 bytes + overhead.
    result,error=http_json(ENDPOINT,key,body,timeout=90)
    rec={"elapsed_s":time.monotonic()-t,"scan_s":meta["elapsed_s"],"frames":1,"api_requests":1,"request_id":"atlas-"+v["id"],
         "bytes_uploaded":len(encoded),"states_displayed":meta["states_displayed"],"states_total":meta["states_total"],"error":error}
    if error:return [],rec,None
    try:
        use=result["usage"];p,o=use["prompt_tokens"],use["completion_tokens"];h=use.get("prompt_cache_hit_tokens",0);m=use.get("prompt_cache_miss_tokens",p-h)
        if any(type(x) is not int or x<0 for x in (p,o,h,m)) or h+m!=p:raise ValueError()
        peak=(m*2+h*.04+o*8)/1e6
        rec.update(input_tokens=p,output_tokens=o,cache_hit_tokens=h,cost_cny=peak/2,conservative_cost_cny=peak)
    except Exception:rec["error"]="missing_usage";return [],rec,None
    rows=[]
    try:
        output=parse_json(result["choices"][0]["message"]["content"])
        by={x["id"]:x for x in output["answers"] if isinstance(x,dict) and type(x.get("id")) is int}
        for i,q in enumerate(qs,1):
            row=by.get(i,{});val=row.get("answer");ts=row.get("evidence_s",[])
            ts=[x for x in ts if type(x) in (int,float) and math.isfinite(x) and 0<=x<=v["duration_s"]] if isinstance(ts,list) else []
            status="answered" if row.get("status")=="answered" and val is not None and ts else "insufficient_evidence"
            rows.append({"question_id":q["question_id"],"answer":val,"status":status,"evidence_s":ts})
    except Exception:rec["parse_error"]=True
    return rows,rec,peak
def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--lite-python",required=True);p.add_argument("--run",action="store_true");p.add_argument("--budget-cny",type=float,default=3)
    a=p.parse_args();root=a.dataset.resolve()
    videos=json.loads((root/"manifest.json").read_text())["videos"];qs=collections.defaultdict(list)
    for q in read_jsonl(root/"questions.jsonl"):
        if q["modality"]=="visual":qs[q["video_id"]].append(q)
    assert len(videos)==50 and sum(map(len,qs.values()))==92
    assert all(hashlib.sha256((root/v["video"]).read_bytes()).hexdigest()==v["sha256"] for v in videos)
    if not a.run:
        print("Validated 50 fresh clips / 92 visual questions. No API calls.");return
    key=os.getenv("DEEPSEEK_API_KEY")
    if not key:raise SystemExit("Missing benchmark Secret; no paid calls")
    if not 0<a.budget_cny<=3:raise SystemExit("Invalid budget")
    probe,err=http_json(DEEPSEEK_URL,key,timeout=20)
    if err or not any(x.get("id")==MODEL for x in probe.get("data",[])):raise SystemExit("DeepSeek preflight failed; no paid calls")
    modes=("atlas","lite_hybrid");calls=collections.defaultdict(list);pred=collections.defaultdict(list)
    gold=[g for g in read_jsonl(root/"private"/"answers.jsonl") if g["modality"]=="visual"]
    spent=0.;stopped=None;a.out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    def save():
        reports={}
        for m in modes:
            s,d=score(gold,pred[m]);valid=[c for c in calls[m] if c.get("cost_cny") is not None]
            s["request_ledger"]=ledger(valid,s["correct"]);s["conservative_total_cny"]=sum(c["conservative_cost_cny"] for c in valid)
            lat=[c["elapsed_s"] for c in valid];s["p50_elapsed_s"]=statistics.median(lat) if lat else None;s["p95_elapsed_s"]=sorted(lat)[math.ceil(.95*len(lat))-1] if lat else None
            reports[m]={"summary":s,"per_question":d,"calls":calls[m]}
        (a.out/"results.json").write_text(json.dumps({"models":{m:MODEL for m in modes},"video_count":50,"visual_questions":92,
                  "stopped":stopped,"conservative_spend_cny":spent,"wall_s":time.monotonic()-started,"reports":reports},indent=2))
    for i,v in enumerate(videos):
        for mode in (modes if i%2==0 else modes[::-1]):
            remain=a.budget_cny-spent;hold=.06 if mode=="atlas" else .18
            if remain<hold:stopped="budget";save();return
            path=root/v["video"]
            if mode=="atlas":rows,rec,estimate=atlas_call(path,v,qs[v["id"]],key)
            else:rows,rec,estimate=hybrid(path,v,qs[v["id"]],ROOT,a.lite_python,min(remain,.18),mode)
            rec.update(video_id=v["id"],duration_s=v["duration_s"]);pred[mode].extend(rows);calls[mode].append(rec)
            if estimate is None:
                if rec.get("error") not in ("HTTP 400","HTTP 401","HTTP 402","HTTP 403","HTTP 404","HTTP 422","HTTP 429") and not str(rec.get("error")).startswith("atlas_render_"):spent+=hold
                stopped=mode+":"+str(rec.get("error"));save();print("Stopped safely:",stopped,flush=True);return
            spent+=estimate;save();print(f"{mode} {v['id']}: {len(rows)} answers; conservative spend {spent:.4f} CNY",flush=True)
    save();print("50 clips two modes complete.")
if __name__=="__main__":main()
