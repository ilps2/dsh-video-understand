"""Blind old Hybrid/new Lite/native Qwen A/B/C on same freshly generated dataset."""
import argparse,collections,json,math,os,statistics,subprocess,sys,time
from pathlib import Path
from run import provider_config,http_json,DEEPSEEK_URL,native_reserve,native_call
from score import score,ledger,read_jsonl

def hybrid(path,v,qs,root,python,budget,mode):
    payload={"path":str(path),"questions":[q["question_en"] for q in qs],"budget":budget}
    start=time.monotonic()
    try:
        r=subprocess.run([python,str(Path(__file__).with_name("worker.py")),str(root)],
             input=json.dumps(payload),text=True,encoding="utf-8",capture_output=True,timeout=180,check=True)
        data=json.loads(r.stdout)
    except Exception as e:
        return [],{"elapsed_s":time.monotonic()-start,"error":type(e).__name__,"request_id":mode+"-"+v["id"]},None
    total=time.monotonic()-start;usage=data.get("usage") or {}
    rec={"elapsed_s":total,"pipeline_elapsed_s":data["elapsed_s"],"request_id":mode+"-"+v["id"],
         "engine_mode":data.get("engine_mode"),"frames":data["frames"],"scan_s":data["scan_s"],"reviewed_questions":data["reviewed_questions"],
         "warning_codes":data["warnings"],"error_codes":data["errors"],"error":None}
    if not usage or usage.get("unknown_usage_requests") or not usage.get("requests"):
        rec["error"]="missing_usage_or_no_request";rec["known_peak_cny"]=usage.get("estimated_cost_cny_peak",0);return [],rec,None
    rec.update(input_tokens=usage["prompt_tokens"],output_tokens=usage["completion_tokens"],cache_hit_tokens=usage["prompt_cache_hit_tokens"],
         cost_cny=usage["estimated_cost_cny_offpeak"],conservative_cost_cny=usage["estimated_cost_cny_peak"],api_requests=usage["requests"])
    rows=[{"question_id":q["question_id"],"answer":a["answer"],"status":"answered" if a["status"]=="answered" else "insufficient_evidence",
           "evidence_s":a["evidence_s"]} for q,a in zip(qs,data["answers"])]
    return rows,rec,usage["estimated_cost_cny_peak"]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--dataset",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--old-root",type=Path,required=True);p.add_argument("--new-root",type=Path,required=True)
    p.add_argument("--lite-python",required=True);p.add_argument("--run",action="store_true");p.add_argument("--budget-cny",type=float,default=5)
    a=p.parse_args();root=a.dataset.resolve()
    videos=json.loads((root/"manifest.json").read_text(encoding="utf-8"))["videos"]
    qs=collections.defaultdict(list)
    for q in read_jsonl(root/"questions.jsonl"):
        if q["modality"]=="visual":qs[q["video_id"]].append(q)
    assert len(videos)==50 and sum(map(len,qs.values()))==92
    if not a.run:
        print("50 clips and 92 questions validated. No API calls.");return
    ds=os.getenv("DEEPSEEK_API_KEY");qk=os.getenv("DASHSCOPE_API_KEY");base=os.getenv("DASHSCOPE_BASE_URL")
    if not(ds and qk and base):raise SystemExit("Missing benchmark Secret; no paid calls")
    if not 0<a.budget_cny<=5:raise SystemExit("Invalid budget")
    url,band=provider_config(base)
    probe,err=http_json(DEEPSEEK_URL,ds,timeout=20)
    if err or not any(x.get("id")=="deepseek-flash" for x in probe.get("data",[])):raise SystemExit("DeepSeek preflight failed; no paid calls")
    gold=[g for g in read_jsonl(root/"private"/"answers.jsonl") if g["modality"]=="visual"]
    modes=("native","old_hybrid","lite_hybrid");calls=collections.defaultdict(list);pred=collections.defaultdict(list)
    spent=0.0;stopped=None;a.out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    def save():
        reports={}
        for m in modes:
            s,d=score(gold,pred[m]);valid=[c for c in calls[m] if c.get("cost_cny") is not None]
            s["request_ledger"]=ledger(valid,s["correct"])
            s["conservative_total_cny"]=sum(c["conservative_cost_cny"] for c in valid)
            lat=[c["elapsed_s"] for c in valid];s["p50_elapsed_s"]=statistics.median(lat) if lat else None;s["p95_elapsed_s"]=sorted(lat)[math.ceil(.95*len(lat))-1] if lat else None
            reports[m]={"summary":s,"per_question":d,"calls":calls[m]}
        (a.out/"results.json").write_text(json.dumps({"models":{"old_hybrid":"deepseek-flash","lite_hybrid":"deepseek-flash","native":"qwen3.8-flash"},
             "native_fps":2,"native_price_band":band,"video_count":50,"visual_questions":92,"excluded_audio_questions":8,
             "stopped":stopped,"conservative_spend_cny":spent,"wall_s":time.monotonic()-started,"reports":reports},ensure_ascii=False,indent=2),encoding="utf-8")
    for i,v in enumerate(videos):
        for mode in modes[i%3:]+modes[:i%3]:
            remain=a.budget_cny-spent
            hold=native_reserve(v["duration_s"]) if mode=="native" else min(.18,remain)
            if remain<hold or remain<=0:stopped="budget";save();return
            path=root/v["video"]
            if mode=="native":rows,rec,estimate=native_call(path,v,qs[v["id"]],url,qk,band)
            else:
                old=mode=="old_hybrid"
                rows,rec,estimate=hybrid(path,v,qs[v["id"]],a.old_root if old else a.new_root,sys.executable if old else a.lite_python,min(remain,.18),mode)
            rec.update(video_id=v["id"],duration_s=v["duration_s"]);pred[mode].extend(rows);calls[mode].append(rec)
            if estimate is None:
                if rec.get("error") not in ("HTTP 400","HTTP 401","HTTP 402","HTTP 403","HTTP 404","HTTP 422","HTTP 429"):spent+=hold
                stopped=mode+":"+str(rec.get("error"));save();print("Stopped safely:",stopped,flush=True);return
            spent+=estimate;save()
            print(f"{mode} {v['id']}: {len(rows)} answers; conservative spend {spent:.4f} CNY",flush=True)
    save();print("50 clips three modes complete.")
if __name__=="__main__":main()
