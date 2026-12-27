"""Observe actual product API pipeline without changing prompts or decisions."""
import contextlib,json,os,sys,tempfile,time
from pathlib import Path
source=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(source))
from engine.context import ProcessingContext
from engine.pipeline import run_pipeline
from engine.atlas_agent import AtlasAgent
from engine.hybrid_agent import sequence_required
stages=[]
query=AtlasAgent._query
def observe(self,*args,**kwargs):
    out,mapped=query(self,*args,**kwargs)
    stage={}
    native=getattr(self,"_last_diagnostics",{})
    for i,answer in out.items():
        raw=mapped.get(i,{})
        value=raw.get("answer")
        if i in native:reason=native[i]["reason"]
        elif answer["answer_status"]=="answered":reason="ACCEPTED"
        elif not raw:reason="MODEL_MISSING_ANSWER"
        elif raw.get("status")!="answered":reason="MODEL_INSUFFICIENT"
        elif raw.get("needs_more") is True:reason="MODEL_NEEDS_MORE"
        elif not (isinstance(value,str) and value.strip() or type(value) in (int,float)):reason="MODEL_EMPTY_ANSWER"
        elif not answer["evidence"]:reason="NO_VALID_TIMESTAMP"
        elif sequence_required(answer["question"]) and len({e["start_s"] for e in answer["evidence"]})<2:reason="MISSING_DISTINCT_TIMESTAMPS"
        else:reason="OTHER_LOCAL_REJECTION"
        stage[i]={"reason":reason,"temporal_method":native.get(i,{}).get("temporal_method"),"candidate":value if type(value) in (str,int,float) else None,
                  "model_answered":raw.get("status")=="answered","needs_more":raw.get("needs_more") is True,
                  "matched_times":len({e["start_s"] for e in answer["evidence"]})}
    stages.append(stage)
    return out,mapped
AtlasAgent._query=observe
x=json.load(sys.stdin)
with tempfile.TemporaryDirectory(prefix="avis-temporal-eval-") as tmp:
    ctx=ProcessingContext(target=x["path"],questions=x["questions"],no_download=True,level="l2",
                          privacy_mode="remote_visual",hybrid=True,budget_cny=x["budget"],work_dir=tmp,cache_dir=str(Path(tmp)/"cache"))
    ctx.video_metadata["asr_language"]="en"
    start=time.monotonic()
    with open(os.devnull,"w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        result=run_pipeline(ctx)
    elapsed=time.monotonic()-start
    md=result.get("avis",{}).get("metadata",{}).get("hybrid",{})
    answers=[{"answer":a["answer"],"status":a["answer_status"],"evidence_quality":a.get("evidence_quality"),"evidence_reason":a.get("evidence_reason"),"evidence_s":[e["start_s"] for e in a.get("evidence",[]) if e["source"].startswith("visual_")]} for a in result.get("answers",[])]
    # Private stdout pipe to evaluator only. No candidate answer text in artifacts.
    print(json.dumps({"elapsed_s":elapsed,"usage":result.get("usage") or {},"frames":result.get("routing",{}).get("frames_sent",0),
                      "scan_s":md.get("scan",{}).get("elapsed_s",0),"engine_mode":md.get("mode"),
                      "reviewed_questions":sum(len(r["questions"]) for r in md.get("rounds",[]) if r["stage"]=="review"),
                      "warnings":[w.get("code") for w in result.get("warnings",[])],"errors":[e.get("code") for e in result.get("errors",[])],
                      "diagnostics":md.get("evidence_diagnostics",{}),"stages":stages,"answers":answers},ensure_ascii=False))
