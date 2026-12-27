"""Real-video A/B: only the question list, never the independent answer key, enters the runner."""
import argparse,collections,json,math,os,subprocess,sys,time
from pathlib import Path
BASE="dd599877bc527d103260e12ed63fb8a1ec5348b3"
CAND="f71ae6747ecbf9ca32e74646ad84009b64a5b311"
def verify_root(root,sha):
    commit=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
    if commit!=sha:raise SystemExit("Wrong pinned source checkout")
    if subprocess.check_output(["git","-C",str(root),"status","--porcelain","--untracked-files=no"],text=True).strip():raise SystemExit("Tracked checkout modified")
def probe_duration(path):
    out=subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration","-of","default=noprint_wrappers=1:nokey=1",str(path)],text=True)
    return float(out)
def prepare(paths,questions):
    source=paths/"visual.mp4"
    meta=json.loads((paths/"source.json").read_text())
    if meta.get("source")!=questions["source"] or abs(probe_duration(source)-questions["duration"])>2 or not meta.get("video_only"):raise SystemExit("Source mismatch")
    result={}
    for clip,sc in questions["clips"].items():
        if clip=="full":result[clip]=source.resolve();continue
        dest=paths/(clip+".mp4");length=float(sc["end"])-float(sc["start"])
        if not dest.exists():
            subprocess.run(["ffmpeg","-v","error","-y","-ss",str(sc["start"]),"-i",str(source),"-t",str(length),"-map","0:v:0","-an","-c:v","libx264","-preset","veryfast","-crf","18","-threads","2",str(dest)],check=True,timeout=120)
        if abs(probe_duration(dest)-length)>.25:raise SystemExit("Clip length mismatch")
        result[clip]=dest.resolve()
    return result,meta
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--questions",type=Path,required=True);p.add_argument("--baseline",type=Path,required=True);p.add_argument("--candidate",type=Path,required=True);p.add_argument("--worker",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--run",action="store_true");p.add_argument("--budget",type=float);a=p.parse_args()
    q=json.loads(a.questions.read_text());by=collections.defaultdict(list)
    for row in q["questions"]:
        if set(row)!={"id","family","clip","question"}:raise SystemExit("Question-only manifest required")
        by[row["clip"]].append(row)
    if len(q["questions"])!=30 or len({r["id"] for r in q["questions"]})!=30 or set(by)!=set(q["clips"]):raise SystemExit("Question or clip set mismatch")
    verify_root(a.baseline,BASE);verify_root(a.candidate,CAND)
    paths,meta=prepare(a.data,q)
    if not a.run:print("Verified 30 questions, 8 clips, 2 pinned versions; no model calls");return
    if not os.environ.get("DEEPSEEK_API_KEY") or a.budget is None or not math.isfinite(a.budget) or not 0<a.budget<=.8:raise SystemExit("Explicit approved budget and Secret required")
    a.out.mkdir(parents=True,exist_ok=True)
    results={"source":meta,"versions":{"baseline":BASE,"candidate":CAND},"budget_cny":a.budget,"questions":30,"clips":8,"stopped":None,"conservative_spend_cny":0.,"reports":{"baseline":{"calls":[],"predictions":[]},"candidate":{"calls":[],"predictions":[]}}}
    start=time.monotonic()
    def save():
        results["wall_s"]=time.monotonic()-start
        temp=a.out/"results.tmp";temp.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8");temp.replace(a.out/"results.json")
    save()
    for i,(clip,qs) in enumerate(by.items()):
        modes=[("baseline",a.baseline),("candidate",a.candidate)]
        if i%2:modes.reverse()
        for name,root in modes:
            remaining=a.budget-results["conservative_spend_cny"];hold=min(.25,remaining)
            if hold<.025:results["stopped"]="budget";save();return
            payload={"path":str(paths[clip]),"questions":[r["question"] for r in qs],"budget":hold}
            call_start=time.monotonic()
            try:
                proc=subprocess.run([sys.executable,str(a.worker.resolve()),str(root.resolve())],input=json.dumps(payload,ensure_ascii=False),text=True,encoding="utf-8",capture_output=True,check=True,timeout=240)
                out=json.loads(proc.stdout)
                usage=out.get("usage") or {}
                if usage.get("unknown_usage_requests") or not usage.get("requests") or not isinstance(usage.get("estimated_cost_cny_peak"),(float,int)):raise ValueError("Unknown usage")
                cost=usage["estimated_cost_cny_peak"]
                if not math.isfinite(cost) or cost<0:raise ValueError("Invalid usage")
            except Exception as e:
                results["conservative_spend_cny"]+=hold
                results["stopped"]=f"{name}:{clip}:{type(e).__name__} (reserved cost, usage not verified)"
                save();return
            results["conservative_spend_cny"]+=cost
            rec={k:out.get(k) for k in ("elapsed_s","usage","frames","scan_s","engine_mode","reviewed_questions","warnings","errors")};rec.update(clip=clip,wall_s=time.monotonic()-call_start)
            results["reports"][name]["calls"].append(rec)
            if cost>hold+1e-8 or len(out.get("answers",[]))!=len(qs) or out.get("errors") or out.get("engine_mode") not in ("atlas_first","lightweight_event_index"):
                results["stopped"]=f"{name}:{clip}:unexpected route, response or budget";save();return
            for question,row in zip(qs,out["answers"]):
                results["reports"][name]["predictions"].append(dict(id=question["id"],**row))
            save();print(f"{name} {clip}: {len(qs)} answers, cumulative conservative peak {results['conservative_spend_cny']:.5f} CNY",flush=True)
    save()
    print("Finished 8 clips / 30 questions per version.")
if __name__=="__main__":main()
