"""Authorized final product vs unchanged Lite Hybrid; same newly generated videos."""
import argparse,collections,hashlib,json,math,os,statistics,time
from pathlib import Path
from run import http_json,DEEPSEEK_URL
from compare import hybrid
from score import score,ledger,read_jsonl
MODEL="deepseek-flash"
def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--new-root",type=Path,required=True);p.add_argument("--old-root",type=Path,required=True)
    p.add_argument("--new-python",required=True);p.add_argument("--old-python",required=True)
    p.add_argument("--run",action="store_true");p.add_argument("--budget-cny",type=float,default=2)
    a=p.parse_args();root=a.dataset.resolve();videos=json.loads((root/"manifest.json").read_text())["videos"];qs=collections.defaultdict(list)
    for q in read_jsonl(root/"questions.jsonl"):
        if q["modality"]=="visual":qs[q["video_id"]].append(q)
    assert len(videos)==50 and sum(map(len,qs.values()))==92
    assert all(hashlib.sha256((root/v["video"]).read_bytes()).hexdigest()==v["sha256"] for v in videos)
    if not a.run:print("Verified fresh 50 clips 92 questions; no requests.");return
    key=os.getenv("DEEPSEEK_API_KEY")
    if not key:raise SystemExit("Missing benchmark Secret; no paid calls")
    if not 0<a.budget_cny<=2:raise SystemExit("Invalid budget")
    probe,err=http_json(DEEPSEEK_URL,key,timeout=20)
    if err or not any(x.get("id")==MODEL for x in probe.get("data",[])):raise SystemExit("DeepSeek preflight failed")
    modes=("release_atlas","lite_hybrid");calls=collections.defaultdict(list);pred=collections.defaultdict(list)
    gold=[g for g in read_jsonl(root/"private"/"answers.jsonl") if g["modality"]=="visual"]
    spent=0.;stopped=None;a.out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    def save():
        reports={}
        for m in modes:
            s,d=score(gold,pred[m]);valid=[c for c in calls[m] if c.get("cost_cny") is not None]
            s["request_ledger"]=ledger(valid,s["correct"]);s["conservative_total_cny"]=sum(c["conservative_cost_cny"] for c in valid)
            lat=[c["elapsed_s"] for c in valid];s["p50_elapsed_s"]=statistics.median(lat) if lat else None;s["p95_elapsed_s"]=sorted(lat)[math.ceil(.95*len(lat))-1] if lat else None
            reports[m]={"summary":s,"per_question":d,"calls":calls[m]}
        (a.out/"results.json").write_text(json.dumps({"models":{m:MODEL for m in modes},"videos":50,"questions":92,"stopped":stopped,
            "conservative_spend_cny":spent,"wall_s":time.monotonic()-started,"reports":reports},indent=2))
    for i,v in enumerate(videos):
        for mode in modes if i%2==0 else modes[::-1]:
            hold=.18;remaining=a.budget_cny-spent
            if remaining<hold:stopped="budget";save();return
            old=mode=="lite_hybrid";path=root/v["video"]
            rows,rec,est=hybrid(path,v,qs[v["id"]],a.old_root if old else a.new_root,a.old_python if old else a.new_python,min(remaining,hold),mode)
            rec.update(video_id=v["id"],duration_s=v["duration_s"]);calls[mode].append(rec);pred[mode].extend(rows)
            if est is None:
                spent+=hold;stopped=mode+":"+str(rec.get("error"));save();print("Stopped safely:",stopped,flush=True);return
            spent+=est;save();print(f"{mode} {v['id']}: {len(rows)} answers; peak spend {spent:.4f}",flush=True)
    save();print("50 clips each complete.")
if __name__=="__main__":main()
