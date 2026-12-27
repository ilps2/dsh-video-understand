"""One authorized standalone fixed release candidate, fresh blind dataset, no old-model calls."""
import argparse,collections,hashlib,json,math,os,statistics,time
from pathlib import Path
from run import http_json,DEEPSEEK_URL
from compare import hybrid
from score import score,ledger,read_jsonl
MODEL="deepseek-flash"
def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--new-root",type=Path,required=True);p.add_argument("--new-python",required=True)
    p.add_argument("--run",action="store_true");p.add_argument("--budget-cny",type=float,default=.76)
    a=p.parse_args();root=a.dataset.resolve();videos=json.loads((root/"manifest.json").read_text())["videos"];qs=collections.defaultdict(list)
    for q in read_jsonl(root/"questions.jsonl"):
        if q["modality"]=="visual":qs[q["video_id"]].append(q)
    assert len(videos)==50 and sum(map(len,qs.values()))==92
    assert all(hashlib.sha256((root/v["video"]).read_bytes()).hexdigest()==v["sha256"] for v in videos)
    if not a.run:print("Verified 50 fresh videos / 92 visual questions; no calls.");return
    key=os.getenv("DEEPSEEK_API_KEY")
    if not key:raise SystemExit("Missing test Secret; no paid calls")
    if not 0<a.budget_cny<=.76:raise SystemExit("Invalid budget")
    probe,err=http_json(DEEPSEEK_URL,key,timeout=20)
    if err or not any(x.get("id")==MODEL for x in probe.get("data",[])):raise SystemExit("DeepSeek preflight failed")
    gold=[g for g in read_jsonl(root/"private"/"answers.jsonl") if g["modality"]=="visual"]
    calls=[];pred=[];spent=0.;stopped=None;a.out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    def save():
        s,d=score(gold,pred);valid=[c for c in calls if c.get("cost_cny") is not None]
        s["request_ledger"]=ledger(valid,s["correct"]);s["conservative_total_cny"]=sum(c["conservative_cost_cny"] for c in valid)
        lat=[c["elapsed_s"] for c in valid];s["p50_elapsed_s"]=statistics.median(lat) if lat else None;s["p95_elapsed_s"]=sorted(lat)[math.ceil(.95*len(lat))-1] if lat else None
        (a.out/"results.json").write_text(json.dumps({"model":MODEL,"videos":50,"questions":92,"stopped":stopped,"conservative_spend_cny":spent,"wall_s":time.monotonic()-started,"reports":{"release_atlas":{"summary":s,"per_question":d,"calls":calls}}},indent=2))
    for v in videos:
        remaining=a.budget_cny-spent;hold=.10
        if remaining<hold:stopped="budget";save();return
        rows,rec,est=hybrid(root/v["video"],v,qs[v["id"]],a.new_root,a.new_python,min(remaining,hold),"release_atlas")
        rec.update(video_id=v["id"],duration_s=v["duration_s"]);calls.append(rec);pred.extend(rows)
        if est is None:
            spent+=hold;stopped=str(rec.get("error"));save();print("Stopped safely:",stopped,flush=True);return
        spent+=est;save();print(f"release {v['id']}: {len(rows)} answers, conservative spend {spent:.4f}",flush=True)
    save();print("All 50 corrected release clip tests complete.")
if __name__=="__main__":main()
