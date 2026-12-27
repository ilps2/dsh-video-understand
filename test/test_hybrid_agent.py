"""Offline tests for local adaptive locator and two-stage screen/review."""
import json
from pathlib import Path
import re
import subprocess
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine.adaptive_frames import scan_events, select_times
from engine.hybrid_agent import HybridAgent
from engine.context import ProcessingContext
from engine.evidence_agent import dumps
from engine.provider import DEEPSEEK_URL,FLASH

CONFIG=("fake",DEEPSEEK_URL,FLASH)
FIXTURE=Path(__file__).parent/"fixtures"/"scene-switch-5s.mp4"

def make_context(tmp_path,questions,**kw):
    ctx=ProcessingContext(target=str(FIXTURE),questions=questions,work_dir=str(tmp_path),cache_dir=str(tmp_path/"cache"),
                          hybrid=True,**kw)
    ctx.local_video_path=str(FIXTURE)
    ctx.video_metadata["duration_s"]=5
    ctx.avis["transcript"]=[{"start":0,"end":1,"text":"hello"}]
    return ctx

def reply(answers,observations=(),usage=True):
    return {"choices":[{"message":{"content":dumps({"answers":answers,"observations":list(observations)})}}],
            "usage":{"prompt_tokens":100,"completion_tokens":10} if usage else {}}

def frame_ids(body):
    return [re.search(r"evidence_id=(\S+)",x["text"]).group(1) for m in body["messages"]
            if isinstance(m["content"],list) for x in m["content"]
            if x["type"]=="text" and x["text"].startswith("Frame evidence_id=")]

def answer(i,ids,value="red",more=False):
    return {"id":i,"answer":value,"status":"answered","evidence_ids":ids,"needs_more":more}

def test_local_detect_brief_change(tmp_path):
    # A short small bright patch at a nonuniform time. It is not a scene cut.
    p=tmp_path/"flash.mp4"
    subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=c=black:s=640x360:r=20:d=12",
                    "-vf","drawbox=x=320:y=100:w=80:h=80:color=white:t=fill:enable='between(t,7.20,7.65)'",
                    "-c:v","libx264","-pix_fmt","yuv420p",str(p)],check=True)
    events,n,rate=scan_events(p,0,12)
    assert n>=40 and rate==4
    assert any(7.0<=t<=8 for t,s in events),events
    times=select_times(0,12,events,rate,8,initial=True)
    assert any(7.1<=t<=7.65 for t in times),times
    assert len(times)==8 and len(set(times))==8

def test_select_times_deterministic_bounded():
    a=select_times(1,3,[(1.4,10),(2.4,9)],4,5,existing=[1.4],hints=[1.9])
    assert a==select_times(1,3,[(1.4,10),(2.4,9)],4,5,existing=[1.4],hints=[1.9])
    assert len(a)==5 and 1.4 not in a and all(1<=t<3 for t in a)

def test_screen_simple_stops_one_request(tmp_path,monkeypatch):
    ctx=make_context(tmp_path,["What color is the screen?"],level="l2",privacy_mode="remote_visual")
    bodies=[]
    def transport(body,*_):
        bodies.append(body);ids=frame_ids(body)
        assert len(ids)<=8 and ids
        return reply([answer(1,ids[:1])])
    a=HybridAgent(ctx,config=CONFIG,transport=transport)
    assert a.run()
    assert len(bodies)==1 and ctx.avis["answers"][0]["answer_status"]=="answered"
    assert ctx.avis["metadata"]["agent_frames_sent"]<=8
    assert a.frame_dir is not None and not a.frame_dir.exists()

def test_risky_only_review_and_keep_easy(tmp_path):
    ctx=make_context(tmp_path,["What color is the screen?","How many distinct transitions occurred?"],level="l2",privacy_mode="remote_visual")
    seen=[]
    def transport(body,*_):
        ids=frame_ids(body);seen.append(ids)
        if len(seen)==1:
            return reply([answer(1,ids[:1]),answer(2,ids[:1],"1")],
                         [{"evidence_id":i,"description":"sampled observation"} for i in ids])
        assert '"id":1,"question"' not in body["messages"][-1]["content"][-1]["text"]
        assert ids and set(ids).isdisjoint(seen[0])
        return reply([answer(2,ids[:2],"2")])
    a=HybridAgent(ctx,config=CONFIG,transport=transport)
    assert a.run()
    assert len(seen)==2
    assert [x["answer"] for x in ctx.avis["answers"]]==["red","2"]
    assert ctx.avis["metadata"]["agent_frames_sent"]<=24
    assert ctx.avis["metadata"]["agent_usage"]["requests"]==2
    assert ctx.avis["metadata"]["hybrid"]["rounds"][1]["questions"]==[2]

def test_budget_or_unknown_usage_preserves_easy_marks_hard_uncertain(tmp_path):
    ctx=make_context(tmp_path,["What color is the screen?","How many transitions?"],level="l2",privacy_mode="remote_visual")
    calls=[]
    def transport(body,*_):
        calls.append(body);ids=frame_ids(body)
        return reply([answer(1,ids[:1]),answer(2,ids[:1],"3")],usage=False)
    HybridAgent(ctx,config=CONFIG,transport=transport).run()
    assert len(calls)==1
    assert ctx.avis["answers"][0]["answer_status"]=="answered"
    assert ctx.avis["answers"][1]["answer_status"]=="insufficient_evidence"
    assert ctx.avis["metadata"]["agent_usage"]["unknown_usage_requests"]==1

def test_text_only_privacy_and_forged_ids(tmp_path):
    ctx=make_context(tmp_path,["What color is the screen?"],level="l2",privacy_mode="remote_answer")
    def transport(body,*_):
        assert not frame_ids(body)
        assert all(isinstance(m["content"],str) for m in body["messages"])
        return reply([answer(1,["invented"])])
    HybridAgent(ctx,config=CONFIG,transport=transport).run()
    assert ctx.avis["answers"][0]["answer_status"]=="insufficient_evidence"
    assert ctx.avis["metadata"]["agent_frames_sent"]==0

def test_zero_budget_no_call(tmp_path):
    ctx=make_context(tmp_path,["What color is the screen?"],level="l2",privacy_mode="remote_visual",budget_cny=0)
    def fail(*_):pytest.fail("called paid API")
    HybridAgent(ctx,config=CONFIG,transport=fail).run()
    assert ctx.avis["metadata"]["agent_usage"]["requests"]==0

@pytest.mark.parametrize("mode",["local_extract","fully_local"])
def test_local_pipeline_never_calls_remote(tmp_path,monkeypatch,mode):
    import engine.pipeline as p
    ctx=make_context(tmp_path,["What color?"],level="l2",privacy_mode=mode)
    for stage in ("resolve_target","probe_media","extract_audio","transcribe","build_avis"):
        monkeypatch.setattr(p,stage,lambda _:True)
    monkeypatch.setattr("engine.stages._layer_dir",lambda _:None)
    monkeypatch.setattr("engine.hybrid_agent.run_hybrid",lambda *_:pytest.fail("remote model used"))
    r=p.run_pipeline(ctx)
    assert not r["answers"] and r["cost_cny"]==0

def test_warm_layer_routes_hybrid(tmp_path,monkeypatch):
    import engine.pipeline as p
    ctx=make_context(tmp_path,["What color?"],level="l2",privacy_mode="remote_visual")
    for stage in ("resolve_target","probe_media"):monkeypatch.setattr(p,stage,lambda _:True)
    monkeypatch.setattr("engine.stages._layer_dir",lambda _:str(tmp_path))
    monkeypatch.setattr("engine.evidence_agent.load_layer",lambda ctx,layer:setattr(ctx,"cache_hit",True))
    monkeypatch.setattr("engine.hybrid_agent.run_hybrid",lambda ctx,layer:True)
    monkeypatch.setattr(p,"extract_audio",lambda _:pytest.fail("warm layer re-extracted"))
    assert p.run_pipeline(ctx)["processing"]["cache_hit"]

def test_visual_fast_path_skips_asr_but_mixed_does_not(tmp_path,monkeypatch):
    import engine.pipeline as p
    for stage in ("resolve_target","probe_media","build_avis"):monkeypatch.setattr(p,stage,lambda _:True)
    monkeypatch.setattr("engine.stages._layer_dir",lambda _:None)
    monkeypatch.setattr("engine.hybrid_agent.run_hybrid",lambda *_:True)
    called=[]
    for stage in ("extract_audio","transcribe"):monkeypatch.setattr(p,stage,lambda _:called.append(1) or True)
    ctx=make_context(tmp_path,["What color is the screen?"],level="l2",privacy_mode="remote_visual")
    p.run_pipeline(ctx)
    assert not called and ctx.avis["metadata"]["hybrid_asr_skipped"]
    ctx=make_context(tmp_path,["What color is the screen?","What color does the narrator say?"],level="l2",privacy_mode="remote_visual",hybrid_asr=True)
    p.run_pipeline(ctx)
    assert len(called)==2

def test_audio_question_uses_asr_not_visual(tmp_path):
    ctx=make_context(tmp_path,["What color does the narrator say?"],level="l2",privacy_mode="remote_visual")
    def transport(body,*_):
        assert not frame_ids(body)
        index=json.loads(body["messages"][1]["content"].split("data): ",1)[1])
        ref=index["index"]["sampled_transcript"][0]["id"]
        return reply([answer(1,[ref],"hello")])
    HybridAgent(ctx,config=CONFIG,transport=transport).run()
    assert ctx.avis["answers"][0]["answer_status"]=="answered"
    assert ctx.avis["metadata"]["agent_frames_sent"]==0

def test_entrypoint_real_clip_mock_api(tmp_path,monkeypatch):
    from engine.pipeline import run_pipeline
    from engine.result_schema import validate_result
    ctx=make_context(tmp_path,["What color is the screen?"],level="l2",privacy_mode="remote_visual",no_download=True)
    def transport(body,*_):
        ids=frame_ids(body)
        return reply([answer(1,ids[:1])])
    monkeypatch.setattr("engine.hybrid_agent.run_hybrid",lambda c,layer:HybridAgent(c,layer,config=CONFIG,transport=transport).run())
    result=run_pipeline(ctx)
    assert not result["errors"],result["errors"]
    assert not validate_result(result)
    assert result["answers"][0]["answer_status"]=="answered"
    assert result["routing"]["hybrid"] and result["routing"]["frames_sent"]<=8
    assert result["avis"]["metadata"]["hybrid_asr_skipped"]
    assert result["avis"]["metadata"]["hybrid_local"]["track_scan_enabled"] is False


def test_ignore_narration_bypasses_asr():
    from engine.hybrid_agent import vision_only
    assert vision_only("What color is the large disk actually shown on screen, ignoring the narration?")
    assert not vision_only("What color does the narrator say regardless of the screen?")
    assert not vision_only("What color is on the screen, and what does the speaker say?")

def test_crop_ocr_review_is_local_and_bounded(tmp_path):
    ctx=make_context(tmp_path,["Read the exact code on the label"],level="l2",privacy_mode="remote_visual")
    calls=[]
    def transport(body,*_):
        calls.append(body);ids=frame_ids(body)
        assert ids
        if len(calls)==1:
            r=answer(1,ids[:1],more=True)
            r.update({"region":[.2,.2,.6,.6],"seek_times":[1.0]})
            return reply([r])
        content=body["messages"][-1]["content"]
        assert any(x["type"]=="text" and "Crop region" in x["text"] for x in content)
        return reply([answer(1,ids[:1],"ABC")])
    agent=HybridAgent(ctx,config=CONFIG,transport=transport)
    assert agent.run()
    assert ctx.avis["answers"][0]["answer"]=="ABC"
    assert agent.sent_frames<=24

def test_pure_audio_without_optional_asr_does_not_call_provider(tmp_path):
    ctx=make_context(tmp_path,["What did the narrator say?"],level="l2",privacy_mode="remote_visual")
    ctx.avis["transcript"]=[]
    agent=HybridAgent(ctx,config=CONFIG,transport=lambda *_:pytest.fail("no evidence should not call API"))
    assert agent.run()
    assert ctx.avis["answers"][0]["answer_status"]=="insufficient_evidence"
    assert agent.meter.calls==0

def test_brief_static_fact_does_not_force_two_evidence_ids():
    from engine.hybrid_agent import sequence_required
    assert not sequence_required("What color is the briefly appearing diamond?")
    assert sequence_required("At what second does the diamond first appear?")
    assert sequence_required("How many disks cross the line?")
