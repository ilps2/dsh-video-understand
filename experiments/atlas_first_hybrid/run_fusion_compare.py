"""Same fresh blind 50 clips. Atlas first response is shared with fusion, not billed twice.
Lite Hybrid on identical questions. No API calls unless explicit --run and budget."""
import argparse,collections,hashlib,json,math,os,statistics,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if not (ROOT/"engine").is_dir():ROOT=Path(__file__).resolve().parents[1]/"avis-hybrid"
sys.path.insert(0,str(ROOT/"experiments/lite_compare"));sys.path.append(str(ROOT))
from run import http_json,DEEPSEEK_URL
from compare import hybrid
from score import score,ledger,read_jsonl
from fusion import combined_call,MODEL

def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--lite-python",required=True);p.add_argument("--run",action="store_true");p.add_argument("--budget-cny",type=float,default=3)
    a=p.parse_args();root=a.dataset.resolve()
    videos=json.loads((root/"manifest.json").read_text())["videos"];qs=collections.defaultdict(list)
    for q in read_jsonl(root/"questions.jsonl"):
        if q["modality"]=="visual":qs[q["video_id"]].append(q)
    assert len(videos)==50 and sum(map(len,qs.values()))==92
    assert all(hashlib.sha256((root/v["video"]).read_bytes()).hexdigest()==v["sha256"] for v in videos)
    if not a.run:print("Verified 50 clips, 92 visual questions. No API calls.");return
    key=os.getenv("DEEPSEEK_API_KEY")
    if not key:raise SystemExit("Missing benchmark Secret; no paid calls")
    if not 0<a.budget_cny<=3:raise SystemExit("Invalid budget")
    probe,err=http_json(DEEPSEEK_URL,key,timeout=20)
    if err or not any(x.get("id")==MODEL for x in probe.get("data",[])):raise SystemExit("DeepSeek preflight failed; no paid calls")
    modes=("atlas","fusion","lite_hybrid");calls=collections.defaultdict(list);pred=collections.defaultdict(list)
    gold=[g for g in read_jsonl(root/"private"/"answers.jsonl") if g["modality"]=="visual"]
    spent=0.;stopped=None;a.out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    def save():
        reports={}
        for m in modes:
            s,d=score(gold,pred[m]);valid=[c for c in calls[m] if c.get("cost_cny") is not None]
            s["request_ledger"]=ledger(valid,s["correct"]);s["conservative_total_cny"]=sum(c["conservative_cost_cny"] for c in valid)
            lat=[c["elapsed_s"] for c in valid];s["p50_elapsed_s"]=statistics.median(lat) if lat else None;s["p95_elapsed_s"]=sorted(lat)[math.ceil(.95*len(lat))-1] if lat else None
            reports[m]={"summary":s,"per_question":d,"calls":calls[m]}
        (a.out/"results.json").write_text(json.dumps({"models":{m:MODEL for m in modes},"video_count":50,"visual_questions":92,"stopped":stopped,
           "conservative_spend_cny":spent,"atlas_shared_with_fusion":True,"wall_s":time.monotonic()-started,"reports":reports},indent=2))
    def commit(mode,v,rows,rec):
        rec.update(video_id=v["id"],duration_s=v["duration_s"]);pred[mode].extend(rows);calls[mode].append(rec)
    for i,v in enumerate(videos):
        for mode in (("fusion","lite_hybrid") if i%2==0 else ("lite_hybrid","fusion")):
            remain=a.budget_cny-spent;hold=.18
            if remain<hold:stopped="budget";save();return
            path=root/v["video"]
            if mode=="fusion":
                arows,arec,rows,rec,estimate=combined_call(path,v,qs[v["id"]],key,http_json)
                if arec:commit("atlas",v,arows,arec)
            else:rows,rec,estimate=hybrid(path,v,qs[v["id"]],ROOT,a.lite_python,min(remain,.18),mode)
            commit(mode,v,rows,rec)
            if estimate is None:
                # No retry, conservatively reserve unknown charge (may include first call).
                if rec.get("error") not in ("HTTP 400","HTTP 401","HTTP 402","HTTP 403","HTTP 404","HTTP 422","HTTP 429") and not str(rec.get("error")).startswith("atlas_render_"):spent+=hold
                stopped=mode+":"+str(rec.get("error"));save();print("Stopped safely:",stopped,flush=True);return
            spent+=estimate;save();print(f"{mode} {v['id']}: {len(rows)} answers, total peak reserve {spent:.4f} CNY",flush=True)
    save();print("50 clips complete; Atlas response shared with fusion.")
if __name__=="__main__":main()
