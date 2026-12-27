"""One actual Hybrid pipeline run. Read only public question request from stdin."""
import contextlib,json,os,sys,tempfile,time
from pathlib import Path
source=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(source))
from engine.context import ProcessingContext
from engine.pipeline import run_pipeline
x=json.load(sys.stdin)
with tempfile.TemporaryDirectory(prefix="avis-lite-eval-") as tmp:
    ctx=ProcessingContext(target=x["path"],questions=x["questions"],no_download=True,level="l2",
                          privacy_mode="remote_visual",hybrid=True,budget_cny=x["budget"],work_dir=tmp,cache_dir=str(Path(tmp)/"cache"))
    ctx.video_metadata["asr_language"]="en"
    start=time.monotonic()
    with open(os.devnull,"w") as sink, contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
        result=run_pipeline(ctx)
    elapsed=time.monotonic()-start
    md=result.get("avis",{}).get("metadata",{})
    answers=[{"answer":a["answer"],"status":a["answer_status"],
              "evidence_s":[e["start_s"] for e in a.get("evidence",[]) if e["source"].startswith("visual_")]}
             for a in result.get("answers",[])]
    print(json.dumps({"elapsed_s":elapsed,"usage":result.get("usage") or {},"frames":result.get("routing",{}).get("frames_sent",0),
                      "scan_s":md.get("hybrid",{}).get("scan",{}).get("elapsed_s",0),
                      "engine_mode":md.get("hybrid",{}).get("mode"),"reviewed_questions":sum(len(r["questions"]) for r in md.get("hybrid",{}).get("rounds",[]) if r["stage"]=="review"),
                      "warnings":[w.get("code") for w in result.get("warnings",[])],
                      "errors":[e.get("code") for e in result.get("errors",[])],"answers":answers},ensure_ascii=False))
