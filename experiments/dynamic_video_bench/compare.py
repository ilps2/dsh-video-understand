"""Same-source blind A/B test of two pinned AVIS versions. No spend by default."""
import argparse,collections,hashlib,json,math,os,statistics,subprocess,sys,time
from pathlib import Path
from score import score,ledger,read_jsonl,exact
MODES=("baseline","candidate")
LOCAL_REASONS={"NO_VALID_TIMESTAMP","MISSING_DISTINCT_TIMESTAMPS","UNBRACKETED_TRANSITION","MISSING_DISTINCT_EVENT_OBSERVATIONS","REVIEW_NO_NEW_EVIDENCE","OTHER_LOCAL_REJECTION","TIMING_NOT_NEAR_EVIDENCE","ABSENCE_NOT_PROVEN","CONFLICTING_CANDIDATES","APPROXIMATE_STATE_ONLY"}
def run_clip(path,qs,root,budget,mode,v,gold,settings=None):
    start=time.monotonic()
    rec={"request_id":mode+"-"+v["id"],"video_id":v["id"],"duration_s":v["duration_s"]}
    try:
        payload={"path":str(path),"questions":[q["question_en"] for q in qs],"budget":budget}
        if settings:
            payload.update(settings)
        proc=subprocess.run([sys.executable,str(Path(__file__).with_name("worker.py")),str(root)],input=json.dumps(payload),text=True,encoding="utf-8",stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=180,check=True)
        data=json.loads(proc.stdout)
    except Exception as exc:
        rec.update(error=type(exc).__name__,elapsed_s=time.monotonic()-start);return [],rec,None
    usage=data.get("usage",{})
    rec.update(elapsed_s=time.monotonic()-start,pipeline_elapsed_s=data["elapsed_s"],engine_mode=data["engine_mode"],frames=data["frames"],scan_s=data["scan_s"],reviewed_questions=data["reviewed_questions"],warning_codes=data["warnings"],error_codes=data["errors"],error=None)
    if not usage or usage.get("unknown_usage_requests") or not usage.get("requests"):
        rec["error"]="missing_usage_or_no_request";return [],rec,None
    peak=usage["estimated_cost_cny_peak"]
    rec.update(input_tokens=usage["prompt_tokens"],output_tokens=usage["completion_tokens"],cache_hit_tokens=usage["prompt_cache_hit_tokens"],
               cost_cny=usage["estimated_cost_cny_offpeak"],conservative_cost_cny=peak,api_requests=usage["requests"])
    if data.get("errors"):
        rec["error"]="pipeline_error"
        return [],rec,peak
    if (data["engine_mode"]!="atlas_first" and (not settings or data["engine_mode"] not in ("lightweight_event_index","segmented_atlas"))) or len(data["answers"])!=len(qs):
        rec["error"]="unexpected_product_path_or_answer_count"
        return [],rec,peak
    rows=[];diag=[]
    for n,(q,a) in enumerate(zip(qs,data["answers"]),1):
        qid=q["question_id"];key=str(n)
        rows.append({"question_id":qid,"answer":a["answer"],"status":a["status"],"evidence_quality":a.get("evidence_quality"),"evidence_s":a["evidence_s"]})
        for field in ("literal_evidence_s","observed_s"):
            if field in a:rows[-1][field]=a[field]
        trace=[]
        for pos,stage in enumerate(data["stages"]):
            if key not in stage:continue
            d=stage[key]
            # Exact correctness is scored privately. No candidate answer text
            # or expected answer/timestamps in the output file or logs.
            trace.append({"stage":"screen" if pos==0 else "review","reason":d["reason"],"candidate_correct":exact(d["candidate"],gold[qid]["answer"]),
                          "model_answered":d["model_answered"],"needs_more":d["needs_more"],"matched_times":d["matched_times"]})
        final_reason=a.get("evidence_reason") or ("ACCEPTED" if a["status"]=="answered" else data["diagnostics"].get("final",{}).get(key) or (trace[-1]["reason"] if trace else "NO_RESPONSE"))
        if a["status"]=="insufficient_evidence" and final_reason=="ACCEPTED":final_reason="REVIEW_NO_NEW_EVIDENCE"
        if trace and trace[-1]["stage"]=="review" and trace[-1]["reason"]=="ACCEPTED" and a["status"]=="insufficient_evidence" and final_reason=="REVIEW_NO_NEW_EVIDENCE":trace[-1]["reason"]="REVIEW_NO_NEW_EVIDENCE"
        diag.append({"question_id":qid,"stages":trace,"final_reason":final_reason,"final_status":a["status"],"evidence_quality":a.get("evidence_quality")})
    rec["diagnostics"]=diag
    return rows,rec,peak

def diag_summary(calls):
    result={"screen_reasons":collections.Counter(),"review_reasons":collections.Counter(),"final_reasons":collections.Counter(),"final_statuses":collections.Counter(),"screen_correct_local_reject":0,"unanswered_with_correct_candidate":0,"unanswered_with_correct_locally_rejected_candidate":0}
    for call in calls:
        for d in call.get("diagnostics",[]):
            result["final_reasons"][d["final_reason"]]+=1
            result["final_statuses"][d["final_status"]]+=1
            for t in d["stages"]:
                result[t["stage"]+"_reasons"][t["reason"]]+=1
                if t["stage"]=="screen" and t["reason"] in LOCAL_REASONS and t["candidate_correct"] and t["model_answered"] and not t["needs_more"]:
                    result["screen_correct_local_reject"]+=1
            if d["final_status"] not in ("answered","partially_answered"):
                if any(t["candidate_correct"] for t in d["stages"]):result["unanswered_with_correct_candidate"]+=1
                if any(t["candidate_correct"] and t["reason"] in LOCAL_REASONS and t["model_answered"] and not t["needs_more"] for t in d["stages"]):result["unanswered_with_correct_locally_rejected_candidate"]+=1
    return result

def grade_tiers(gold,preds):
    # Preserve the original strict status and report tentative accuracy
    # separately. A tentative correct answer is not a confirmed correct answer.
    def mapped(inclusive):
        allowed={"answered","partially_answered"} if inclusive else {"answered"}
        return [dict(p,status="answered" if p["status"] in allowed else "insufficient_evidence") for p in preds]
    strict,strict_d=score(gold,mapped(False))
    incl,incl_d=score(gold,mapped(True))
    raw={p["question_id"]:p for p in preds}
    details=[]
    for a,b in zip(strict_d,incl_d):
        p=raw.get(a["question_id"],{})
        details.append(dict(a,answer_status=p.get("status","missing"),evidence_quality=p.get("evidence_quality"),candidate_correct=b["correct"]))
    partial=[d for d in details if d["answer_status"]=="partially_answered"]
    breakdown={"confirmed":strict["answered"],"confirmed_correct":strict["correct"],
               "confirmed_wrong":strict["answered"]-strict["correct"],"tentative":len(partial),
               "tentative_correct":sum(d["candidate_correct"] for d in partial),
               "tentative_wrong":sum(not d["candidate_correct"] for d in partial),
               "true_abstentions":incl["insufficient"],"missing":incl["missing"]}
    return strict,incl,breakdown,details

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("dataset","out","old-root","new-root"):p.add_argument("--"+name,type=Path,required=True)
    mode=p.add_mutually_exclusive_group();mode.add_argument("--run",action="store_true");mode.add_argument("--preflight",action="store_true")
    p.add_argument("--budget-cny",type=float)
    p.add_argument("--old-sha");p.add_argument("--new-sha")
    a=p.parse_args();dataset_root=a.dataset.resolve()
    videos=json.loads((dataset_root/"manifest.json").read_text())["videos"]
    qs=collections.defaultdict(list)
    for q in read_jsonl(dataset_root/"questions.jsonl"):
        if q["modality"]=="visual":qs[q["video_id"]].append(q)
    assert len(videos)==50 and sum(map(len,qs.values()))==92
    assert all(hashlib.sha256((dataset_root/v["video"]).read_bytes()).hexdigest()==v["sha256"] for v in videos)
    gold=[g for g in read_jsonl(dataset_root/"private"/"answers.jsonl") if g["modality"]=="visual"]
    gmap={g["question_id"]:g for g in gold}
    assert len(gold)==len(gmap)==92 and set(gmap)=={q["question_id"] for vv in qs.values() for q in vv}, "Mismatched private answer IDs"
    if not (a.run or a.preflight):print("Verified 50 clips, 92 questions and private answer IDs. No requests.");return
    import re
    for checkout_root,expected_sha in [(a.old_root,a.old_sha),(a.new_root,a.new_sha)]:
        if not isinstance(expected_sha,str) or not re.fullmatch(r"[0-9a-f]{40}",expected_sha):
            raise SystemExit("Explicit full source SHA required for both variants")
        actual=subprocess.run(["git","-C",str(checkout_root),"rev-parse","HEAD"],capture_output=True,text=True,check=True).stdout.strip()
        if actual!=expected_sha:raise SystemExit("Checkout SHA mismatch")
        dirty=subprocess.run(["git","-C",str(checkout_root),"status","--porcelain","--untracked-files=no"],capture_output=True,text=True,check=True).stdout.strip()
        if dirty:raise SystemExit("Source checkout has unresolved tracked edits")
    if a.preflight:print("Verified dataset, private answer IDs, both pinned clean source checkouts. No requests.");return
    if not os.getenv("DEEPSEEK_API_KEY"):raise SystemExit("Missing existing Secret; no requests")
    if a.budget_cny is None or not math.isfinite(a.budget_cny) or not 0<a.budget_cny<=1.2:raise SystemExit("Explicit positive budget <=1.2 required")
    calls=collections.defaultdict(list);pred=collections.defaultdict(list);spent=0.;stopped=None;started=time.monotonic()
    a.out.mkdir(parents=True,exist_ok=True)
    def save():
        reports={}
        for m in MODES:
            s,inclusive,breakdown,d=grade_tiers(gold,pred[m]);valid=[c for c in calls[m] if c.get("cost_cny") is not None]
            lat=[c["elapsed_s"] for c in valid]
            s.update(request_ledger=ledger(valid,s["correct"]),conservative_total_cny=sum(c["conservative_cost_cny"] for c in valid),
                     p50_elapsed_s=statistics.median(lat) if lat else None,p95_elapsed_s=sorted(lat)[math.ceil(.95*len(lat))-1] if lat else None,
                     reason_summary=diag_summary(calls[m]),completed_clips=len(valid))
            inclusive["request_ledger"]=ledger(valid,inclusive["correct"])
            reports[m]={"summary":s,"inclusive_summary":inclusive,"answer_breakdown":breakdown,"per_question":d,"calls":calls[m]}
        out={"versions":{"baseline":a.old_sha,"candidate":a.new_sha},"model":"deepseek-flash","videos":50,"questions":92,"budget_cny":a.budget_cny,
             "stopped":stopped,"conservative_spend_cny":round(spent,8),"wall_s":time.monotonic()-started,"reports":reports}
        tmp=a.out/"results.tmp";tmp.write_text(json.dumps(out,indent=2),encoding="utf-8");tmp.replace(a.out/"results.json")
    for i,v in enumerate(videos):
        for mode in MODES if i%2==0 else MODES[::-1]:
            # Reserve per clip, same meter used by both actual product versions.
            # Unknown usage conservatively consumes full reservation, then stop.
            remain=a.budget_cny-spent;hold=min(.18,remain)
            if hold<.025:stopped="budget";save();return
            rows,rec,est=run_clip(dataset_root/v["video"],qs[v["id"]],a.old_root if mode==MODES[0] else a.new_root,hold,mode,v,gmap,{"benchmark_official":True})
            calls[mode].append(rec);pred[mode].extend(rows)
            spent+=hold if est is None else est
            if est is None or rec["error"] or est>hold+1e-8:
                stopped=mode+":"+str(rec["error"] or "reservation_exceeded");save();print("Stopped safely:",stopped,flush=True);return
            save();print(f"{mode} {v['id']}: {len(rows)} answers, peak estimate {spent:.4f} CNY",flush=True)
    save();print("Completed both modes: 50 clips each.")
if __name__=="__main__":main()
