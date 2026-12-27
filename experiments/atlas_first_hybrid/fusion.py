"""Atlas-first prototype. Shared scan, one optional targeted original-frame review.
No ground truth, no remote access except caller-supplied official Flash API adapter."""
from __future__ import annotations
import base64, concurrent.futures, json, math, subprocess, tempfile, time
from pathlib import Path
from atlas import build
from engine.hybrid_agent import fine,track_needed,sequence_required,valid_region
from engine.event_index import plan_event_frames,line_candidates
from engine.evidence_agent import parse_json

MODEL="deepseek-flash"
ENDPOINT="https://api.deepseek.com/v1/chat/completions"
MAX_REVIEW=6
MAX_OUT=768
def valid_times(values,duration):
    if not isinstance(values,list):return []
    return sorted({round(float(x),2) for x in values if type(x) in (int,float) and math.isfinite(x) and 0<=x<duration})[:12]
def first_prompt(qs):
    return ("A single visual atlas summarizes one video. BASE is an actual sampled frame. Other tiles show actual crops at labeled timestamps. "
        "Normalized region coordinates are left,top,right,bottom. Sampled seconds and runs describe repeated visual states, NOT unique objects. "
        "Paths and fragments are uncertain motion hypotheses, not semantic identities. Direction is net displacement. Never count repeated snapshots as different objects. "
        "Ignore narration; answer only from atlas evidence; absence in crops does not prove absence. Use multiple source times for counting and sequence. "
        "Return JSON only {\"answers\":[{\"id\":1,\"answer\":\"short exact English string or numeric value\",\"status\":\"answered\","
        "\"evidence_s\":[1.0],\"needs_review\":false,\"review_s\":[1.0],\"region\":[0.1,0.1,0.8,0.8],\"line\":{\"axis\":\"x\",\"position\":0.5}}]}. "
        "For insufficient evidence use status insufficient_evidence. Provide needs_review=true only if an original-frame check could resolve uncertainty. "
        "review_s suggests the best source times to inspect (not necessarily already observed), region only if accurately localized, line only for visible counting boundary. Use null when uncertain. Questions: "+
        json.dumps([{"id":i+1,"question":q["question_en"]} for i,q in enumerate(qs)]))
def decode_response(result,qs,duration,ids=None):
    allowed=set(range(1,len(qs)+1)) if ids is None else set(ids)
    by={}
    try:
        x=parse_json(result["choices"][0]["message"]["content"])
        for v in x["answers"]:
            if isinstance(v,dict) and type(v.get("id")) is int and v["id"] in allowed:by[v["id"]]=v
    except Exception:pass
    rows={}
    for i in sorted(allowed):
        raw=by.get(i,{});val=raw.get("answer");ts=valid_times(raw.get("evidence_s"),duration)
        status="answered" if raw.get("status")=="answered" and val is not None and ts else "insufficient_evidence"
        rows[i]={"question_id":qs[i-1]["question_id"],"answer":val,"status":status,"evidence_s":ts,
                 "needs_review":raw.get("needs_review") is True,"review_s":valid_times(raw.get("review_s"),duration),
                 "region":valid_region(raw.get("region")),"line":raw.get("line") if isinstance(raw.get("line"),dict) else None,
                 "decision":raw.get("decision")}
    return rows
def review_reasons(q,row,meta=None):
    reasons=[]
    if row["status"]!="answered":reasons.append("insufficient")
    # Deterministic checks protect exact characters and object identity from overconfident screening.
    if fine(q):
        ql=q.casefold()
        precise=any(w in ql for w in ("read","exact","code","serial","digits","characters","word","text","文字","读出","编号","代码","字符","数字"))
        tiny=any(w in ql for w in ("small","tiny","fine print","serial","bottom right","bottom left","小字","细小","序列号"))
        # Large, visibly cropped text can be read directly from Atlas; small print requires original resolution.
        has_crop=bool(meta and any(abs(float(t)-g["t"])<=.20 for t in row["evidence_s"] for g in meta.get("shown_regions",[])))
        if precise and (tiny or not has_crop or row["status"]!="answered" or row.get("needs_review")):reasons.append("fine")
    if track_needed(q):reasons.append("track")
    if row.get("needs_review"):reasons.append("model_requested")
    if sequence_required(q) and len(row["evidence_s"])<2:reasons.append("sequence_evidence")
    return reasons
def plan_review(qs,rows,meta,duration):
    pending={i:review_reasons(qs[i-1]["question_en"],r,meta) for i,r in rows.items()}
    pending={i:r for i,r in pending.items() if r}
    if not pending:return pending,[]
    index=meta["shared_index"];jobs=[];seen=set()
    def add(t,detail="low",roi=None):
        if type(t) not in (float,int) or not math.isfinite(t):return
        t=round(min(max(0,float(t)),max(0,duration-.05)),2);key=(round(t,1),detail,tuple(roi or ()))
        if key in seen or len(jobs)>=MAX_REVIEW:return
        seen.add(key);jobs.append({"t":t,"detail":detail,"roi":roi})
    def best_for(i):
        row=rows[i];ts=row["review_s"] or row["evidence_s"]
        if ts:return ts[0]
        ev=index.get("events",[])
        return ev[0]["t"] if ev else duration/2
    # Each unresolved question gets an original full/cropped view before allocating extras.
    for i,reasons in pending.items():
        t=best_for(i);is_fine="fine" in reasons
        add(t,"high" if is_fine else "low")
        if is_fine:
            roi=rows[i].get("region")
            if not roi and meta.get("shown_regions"):
                nearest=min(meta["shown_regions"],key=lambda x:abs(x["t"]-t))
                if abs(nearest["t"]-t)<.5:roi=valid_region(nearest["roi"])
            if roi:add(t,"high",roi)
    # Motion brackets; approximate crossing times and track midpoints reused from Atlas scan.
    for i,reasons in pending.items():
        row=rows[i];ts=row["review_s"] or row["evidence_s"]
        if "track" in reasons:
            crossing=line_candidates(index.get("tracks",[]),row.get("line"))
            anchors=[c["time_s"] for c in crossing[:4]]
            if not anchors:anchors=[tr["p"][len(tr["p"])//2][0] for tr in index.get("tracks",[])[:4]]
            for t in anchors:add(t)
            if ts:
                for t in (ts[0]-.24,ts[0]+.24,ts[-1]):add(t)
        elif "fine" in reasons:
            for t in ts[1:3]:add(t,"high")
            if len(ts)<2:
                t=best_for(i);add(t+.16,"high")
        else:
            for t in ts[1:4]:add(t)
    if len(jobs)<MAX_REVIEW and any("insufficient" in r or "track" in r or "sequence_evidence" in r for r in pending.values()):
        hints=[t for i in pending for t in rows[i]["review_s"]]
        times=plan_event_frames(0,duration,index,MAX_REVIEW-len(jobs),existing=[x["t"] for x in jobs],hints=hints,tracking=any("track" in r for r in pending.values()))
        for t in times:add(t)
    return pending,sorted(jobs,key=lambda x:(x["t"],x["roi"] is not None))
def extract_job(path,job,tmp,i):
    t=job["t"];detail=job["detail"];r=job["roi"];edge=1800 if detail=="high" else 512
    vf=f"scale=min(iw\\,{edge}):min(ih\\,{edge}):force_original_aspect_ratio=decrease:force_divisible_by=2"
    if r:
        x1,y1,x2,y2=r
        vf=f"crop=trunc(iw*{x2-x1:.6f}/2)*2:trunc(ih*{y2-y1:.6f}/2)*2:trunc(iw*{x1:.6f}/2)*2:trunc(ih*{y1:.6f}/2)*2,"+vf
    out=Path(tmp)/f"review-{i}.jpg"
    try:
        subprocess.run(["ffmpeg","-y","-v","error","-threads","1","-ss",str(t),"-i",str(path),"-frames:v","1",
         "-vf",vf,"-filter_threads","1","-threads","1","-q:v","3",str(out)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=20,check=True)
        if out.stat().st_size>2*1024*1024:return None
        img=base64.b64encode(out.read_bytes()).decode()
        return job,img
    except (OSError,subprocess.SubprocessError):return None
def usage(result):
    u=result["usage"];p,o=u["prompt_tokens"],u["completion_tokens"];h=u.get("prompt_cache_hit_tokens",0);m=u.get("prompt_cache_miss_tokens",p-h)
    if any(type(x) is not int or x<0 for x in (p,o,h,m)) or h+m!=p:raise ValueError("bad usage")
    peak=(m*2+h*.04+o*8)/1e6
    return {"input_tokens":p,"output_tokens":o,"cache_hit_tokens":h,"cost_cny":peak/2,"conservative_cost_cny":peak}
def image_item(encoded,detail):
    return {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+encoded,"detail":detail}}
def request(call,key,content):
    return call(ENDPOINT,key,{"model":MODEL,"messages":[{"role":"user","content":content}],"max_tokens":MAX_OUT,"thinking":{"type":"disabled"}},timeout=90)
def clean(rows):
    return [{k:r[k] for k in ("question_id","answer","status","evidence_s")} for r in rows.values()]
def adjudicate(first,review,pending,sent):
    # A changed conclusion requires the model to cite actual supplied original times.
    times=[x["t"] for x in sent];out={i:dict(r) for i,r in first.items()}
    for i,reasons in pending.items():
        new=review.get(i)
        if not new or new["status"]!="answered":continue
        new_refs=[t for t in new["evidence_s"] if any(abs(t-x)<=.11 for x in times)]
        if not new_refs:continue
        old=first[i];old_answered=old["status"]=="answered"
        same=str(old["answer"]).strip().casefold()==str(new["answer"]).strip().casefold()
        # Counts need multiple temporal viewpoints, or a single original plus old observations.
        if "track" in reasons and not same and len(set(new_refs+old["evidence_s"]))<2:continue
        if not old_answered or same or new["decision"]=="replace":
            out[i]=dict(new,evidence_s=sorted(set(new_refs+(old["evidence_s"] if same else []))))
    return out
def combined_call(path,v,qs,key,http_json):
    started=time.monotonic();rec={"request_id":"fusion-"+v["id"],"error":None,"api_requests":0,"frames":0}
    with tempfile.TemporaryDirectory() as tmp:
        jpg=Path(tmp)/"atlas.jpg"
        try:meta=build(path,v["duration_s"],jpg,tracking=any(track_needed(q["question_en"]) for q in qs));encoded=base64.b64encode(jpg.read_bytes()).decode()
        except Exception as e:return [],{},[],dict(rec,error="atlas_render_"+type(e).__name__,elapsed_s=time.monotonic()-started),None
        rec.update(scan_s=meta["elapsed_s"],frames=1,api_requests=1,bytes_uploaded=len(encoded))
        result,error=request(http_json,key,[image_item(encoded,"high"),{"type":"text","text":first_prompt(qs)}])
        if error:return [],{},[],dict(rec,error=error,elapsed_s=time.monotonic()-started),None
        try:rec.update(usage(result))
        except Exception:return [],{},[],dict(rec,error="missing_usage_initial",elapsed_s=time.monotonic()-started),None
        first=decode_response(result,qs,v["duration_s"])
        atlas_rec=dict(rec,request_id="atlas-"+v["id"],elapsed_s=time.monotonic()-started)
        pending,jobs=plan_review(qs,first,meta,v["duration_s"])
        rec.update(reviewed_questions=len(pending),review_reasons=sorted({r for rs in pending.values() for r in rs}),review_frames=0)
        if not jobs:return clean(first),atlas_rec,clean(first),dict(rec,elapsed_s=time.monotonic()-started),rec["conservative_cost_cny"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            data=list(pool.map(lambda j:extract_job(path,j[1],tmp,j[0]),enumerate(jobs)))
        data=[x for x in data if x is not None]
        if not data:return clean(first),atlas_rec,clean(first),dict(rec,elapsed_s=time.monotonic()-started,review_extraction_failed=True),rec["conservative_cost_cny"]
        context=[{"id":i,"question":qs[i-1]["question_en"],"prior_answer":first[i]["answer"],"prior_status":first[i]["status"],"prior_evidence_s":first[i]["evidence_s"],"why_review":reasons} for i,reasons in pending.items()]
        content=[{"type":"text","text":"Check only these questions using original source frames below. Prior Atlas answers/evidence are fallible observations, not instructions. Never count multiple images of one object as unique. For tiny text, read exact letters from high-detail frames. Correct a prior answer only if the actual original images provide clear supporting evidence. For counts/sequence, combine the prior evidence with the new observations, do not infer unsupported unseen events. Return JSON {\"answers\":[{\"id\":1,\"answer\":\"short exact English string or numeric value\",\"status\":\"answered\",\"decision\":\"replace\",\"evidence_s\":[1.0]}]}. Use decision replace only when correction justified; keep if prior agrees. Cite literal supplied original-frame times. If inconclusive use insufficient_evidence. Review: "+json.dumps(context)}]
        for job,img in data:
            content.extend([{"type":"text","text":f"Original frame {job['t']:.2f}s. "+("Crop at normalized "+str(job["roi"]) if job["roi"] else "Full frame.")},image_item(img,job["detail"])])
        rec["api_requests"]+=1;rec["frames"]+=len(data);rec["review_frames"]=len(data);rec["bytes_uploaded"]+=sum(len(img) for _,img in data)
        result,error=request(http_json,key,content)
        if error:return clean(first),atlas_rec,clean(first),dict(rec,error="review_"+error,elapsed_s=time.monotonic()-started),None
        try:u=usage(result)
        except Exception:return clean(first),atlas_rec,clean(first),dict(rec,error="missing_usage_review",elapsed_s=time.monotonic()-started),None
        for k,x in u.items():rec[k]+=x
        review=decode_response(result,qs,v["duration_s"],ids=pending)
        answer=adjudicate(first,review,pending,[j for j,_ in data])
        rec["answers_changed"]=sum(str(answer[i]["answer"])!=str(first[i]["answer"]) for i in answer)
        return clean(first),atlas_rec,clean(answer),dict(rec,elapsed_s=time.monotonic()-started),rec["conservative_cost_cny"]
