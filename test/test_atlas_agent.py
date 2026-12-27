"""Offline product Atlas tests: real input frames, mock transport and policy boundaries."""
import json,sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine.atlas_agent import AtlasAgent,eligible,initial_ocr,structured_tracks
from engine.context import ProcessingContext
from engine.provider import DEEPSEEK_URL,FLASH
from engine.result_schema import validate_result
from engine.time_atlas import build
CFG=("fake",DEEPSEEK_URL,FLASH)
FIX=Path(__file__).parent/"fixtures"/"scene-switch-5s.mp4"
def ctx(tmp,q,**kw):
    c=ProcessingContext(target=str(FIX),questions=q,work_dir=str(tmp),cache_dir=str(tmp/"cache"),
        level="l2",hybrid=True,privacy_mode="remote_visual",no_download=True,**kw)
    c.video_metadata.update(duration_s=5,width=640,height=360)
    c.local_video_path=str(FIX)
    return c
def images(body):
    return [x for m in body["messages"] if isinstance(m["content"],list) for x in m["content"] if x.get("type")=="image_url"]
def response(entries,usage=True):
    return {"choices":[{"message":{"content":json.dumps({"answers":entries})}}],"usage":{"prompt_tokens":100,"completion_tokens":10} if usage else {}}
def answer(i,ts,val="red",more=False):
    return {"id":i,"answer":val,"status":"answered","evidence_s":ts,"needs_more":more}

def test_atlas_pipeline_one_call(tmp_path,monkeypatch):
    from engine.pipeline import run_pipeline
    c=ctx(tmp_path,["What color is the screen?"])
    calls=[]
    def transport(body,*_):
        calls.append(body);assert len(images(body))==1
        return response([answer(1,[0.0])])
    monkeypatch.setattr("engine.atlas_agent.AtlasAgent",lambda c,layer=None:AtlasAgent(c,layer,config=CFG,transport=transport))
    result=run_pipeline(c)
    assert not result["errors"] and not validate_result(result)
    assert len(calls)==1 and result["answers"][0]["answer_status"]=="answered"
    assert result["avis"]["metadata"]["hybrid"]["mode"]=="atlas_first"
    assert result["routing"]["frames_sent"]==1
    assert not list(tmp_path.glob("**/time_atlas_*"))

def test_ocr_first_call(tmp_path):
    c=ctx(tmp_path,["Read the exact small text in the panel"])
    calls=[]
    def transport(body,*_):
        calls.append(body);assert 2<=len(images(body))<=3
        return response([answer(1,[0.0],"ABC")])
    AtlasAgent(c,config=CFG,transport=transport).run()
    assert len(calls)==1 and c.avis["answers"][0]["answer"]=="ABC"

def test_multi_evidence_first_no_redundant_review(tmp_path):
    c=ctx(tmp_path,["How many distinct screen transitions occurred?"])
    calls=[]
    def transport(body,*_):
        calls.append(body)
        return response([answer(1,[0.0,2.5],"1")])
    AtlasAgent(c,config=CFG,transport=transport).run()
    assert len(calls)==1 and c.avis["answers"][0]["answer_status"]=="answered"

def test_only_unresolved_review_and_unknown_budget(tmp_path):
    c=ctx(tmp_path,["What color is the screen?","When did the background change?"])
    calls=[]
    def transport(body,*_):
        calls.append(body)
        if len(calls)==1:
            return response([answer(1,[0.0]),dict(answer(2,[0.0],more=True),seek_times=[2.0,3.0])])
        assert len(images(body))<=6
        assert '"id":1,"question"' not in body["messages"][-1]["content"][-1]["text"]
        import re
        rr=[float(re.search(r"timestamp=([0-9.]+)s",x["text"]).group(1)) for x in body["messages"][-1]["content"] if x.get("type")=="text" and x["text"].startswith("Frame evidence_id=")]
        assert rr
        assert "Prior candidates (not facts)" in body["messages"][-1]["content"][-1]["text"]
        # No valid narrow temporal bracket: remain insufficient rather than
        # accepting arbitrary far-apart samples.
        return response([answer(2,[0.0,rr[-1]],"2.0")])
    AtlasAgent(c,config=CFG,transport=transport).run()
    assert len(calls)==2
    assert c.avis["answers"][0]["answer"]=="red"
    assert c.avis["metadata"]["hybrid"]["rounds"][1]["questions"]==[2]
    assert c.avis["answers"][1]["answer_status"]=="insufficient_evidence"
    c=ctx(tmp_path,["What color is the screen?","When did the background change?"])
    calls.clear()
    def unknown(body,*_):
        calls.append(body)
        return response([answer(1,[0.0]),answer(2,[0.0],more=True)],usage=False)
    AtlasAgent(c,config=CFG,transport=unknown).run()
    assert len(calls)==1 and c.avis["answers"][1]["answer_status"]=="insufficient_evidence"

def test_policy_fallback(tmp_path):
    c=ctx(tmp_path,["What color is the screen?"],window="1-2")
    assert not eligible(c)
    c.window=None;c.video_metadata["duration_s"]=400
    assert not eligible(c)
    c.video_metadata["duration_s"]=5;c.privacy_mode="remote_answer"
    assert not eligible(c)
    c.privacy_mode="remote_visual";c.questions=["What does the narrator say?"]
    assert not eligible(c)
    c.questions=["What color is the screen?"];c.budget_cny=0
    AtlasAgent(c,config=CFG,transport=lambda *_:pytest.fail("paid call")).run()
    assert c.avis["metadata"]["agent_usage"]["requests"]==0

def test_atlas_real_image_and_bounded_sources(tmp_path):
    o=tmp_path/"atlas.jpg";m=build(FIX,5,o,tracking=True)
    assert o.is_file() and 0<o.stat().st_size<=2*1024*1024
    assert m["samples"]<=720 and m["states_displayed"]<=12
    assert all(0<=t<5 for t in m["base_times"]+m["crop_times"])

def test_timestamp_not_displayed_is_not_evidence(tmp_path):
    c=ctx(tmp_path,["What color is the screen?"],max_rounds=1)
    def transport(body,*_):
        prompt=body["messages"][-1]["content"][-1]["text"]
        assert "short exact value" in prompt and "ONLY the concise answer value" in prompt
        assert "evidence_ids" not in prompt
        return response([answer(1,[4.91],"red")])
    AtlasAgent(c,config=CFG,transport=transport).run()
    assert c.avis["answers"][0]["answer_status"]=="insufficient_evidence"

def test_onset_review_keeps_candidate_and_brackets(tmp_path):
    c=ctx(tmp_path,["At what second does the blue screen first appear?"])
    calls=[]
    def transport(body,*_):
        calls.append(body)
        content=body["messages"][-1]["content"]
        if len(calls)==1:
            return response([dict(answer(1,[2.5],"2.5"),seek_times=[2.5])])
        assert images(body)[0]==images(calls[0])[0]
        prompt=content[-1]["text"]
        assert '"candidate":"2.5"' in prompt and "UNBRACKETED_TRANSITION" in prompt
        import re
        rr=[float(re.search(r"timestamp=([0-9.]+)s",x["text"]).group(1)) for x in content if x.get("type")=="text" and x["text"].startswith("Frame evidence_id=")]
        assert 2.3 in rr and 2.5 in rr
        assert len(images(body))<=6
        # The mock supplies semantic roles. FFmpeg actual before/after frame
        # pixel values verify that the fixture indeed contains this transition.
        import base64, io
        from PIL import Image
        frames={float(re.search(r"timestamp=([0-9.]+)s",x["text"]).group(1)): Image.open(io.BytesIO(base64.b64decode(content[j+1]["image_url"]["url"].split(",")[1]))).getpixel((10,10)) for j,x in enumerate(content) if x.get("type")=="text" and x["text"].startswith("Frame evidence_id=")}
        assert frames[2.3]!=frames[2.5]
        return response([dict(answer(1,[2.3,2.5],"2.5"),boundary_s=[2.3,2.5])])
    AtlasAgent(c,config=CFG,transport=transport).run()
    a=c.avis["answers"][0]
    assert len(calls)==2 and a["answer"]=="2.5"
    d=c.avis["metadata"]["hybrid"]["evidence_diagnostics"]
    assert d["screen"][1]["reason"]=="UNBRACKETED_TRANSITION"
    assert d["final"][1]=="ACCEPTED"
    assert "2.5" not in json.dumps(d)

def test_temporal_policy_and_timestamp_matching():
    from engine.atlas_evidence import kind,match,validate_boundary,review_plan
    def e(t,reason="Full sampled image."):
        return {"id":str(t),"start_s":t,"end_s":t,"reason":reason,"source":"visual_l2"}
    assert kind("At what second does the card first appear?")=="onset"
    assert kind("When did the lamp turn off?")=="offset"
    assert kind("哪个符号最先出现？")=="order"
    assert kind("What exact code is shown on the card?")=="fact"
    pool=[e(63.3),e(63.5),e(63.8)]
    assert match(63.48,pool,100) is None
    assert match(63.5,[e(63.48)],100)==e(63.48)
    assert match(63.6,pool,100) is None
    assert validate_boundary({"boundary_s":[63.3,63.5]},pool,100,6,"63.5","onset")==pool[:2]
    assert validate_boundary({"boundary_s":[63.3,63.8]},pool,100,6,"63.5","onset") is None
    assert validate_boundary({"boundary_s":[63.3,63.5]},pool,100,6,"64","onset") is None
    assert validate_boundary({"boundary_s":[63.3,63.5]},[e(63.3,"Atlas original crop"),pool[1]],100,6,"63.5","onset") is None
    assert validate_boundary({"boundary_s":[63.3,63.5]},[pool[0],e(63.5,"Atlas approximate matching sampled state")],100,6,"63.5","onset") is None
    assert validate_boundary({"boundary_s":[None,0]},[e(0)],100,6,"0","onset")==[e(0)]
    plan=review_plan({"fps":6,"shown_regions":[{"t":63.8,"runs_shown":[(63.5,64.0)]}]},[1],[{"question":"At what second does the card first appear?"}],{1:{"answer":"63.8"}},{1:{"evidence":[]}},100,[],3)
    assert plan==[63.3,63.5,63.7]

def test_unrelated_temporal_observations_rejected(tmp_path):
    c=ctx(tmp_path,["Which color appeared first?"],max_rounds=1)
    def transport(body,*_):
        return response([dict(answer(1,[0.0,2.5],"red"),events=[{"t":0.0,"observation":"same red"},{"t":2.5,"observation":"same red"}])])
    AtlasAgent(c,config=CFG,transport=transport).run()
    assert c.avis["answers"][0]["answer_status"]=="insufficient_evidence"
    assert c.avis["metadata"]["hybrid"]["evidence_diagnostics"]["screen"][1]["reason"]=="MISSING_DISTINCT_EVENT_OBSERVATIONS"

def test_order_requires_relevant_distinct_observations(tmp_path):
    c=ctx(tmp_path,["Which color appeared first?"],max_rounds=1)
    def transport(body,*_):
        return response([dict(answer(1,[0.0,2.5],"red"),events=[{"t":0.0,"observation":"red background"},{"t":2.5,"observation":"blue background"}])])
    AtlasAgent(c,config=CFG,transport=transport).run()
    assert c.avis["answers"][0]["answer"]=="red"
    assert c.avis["metadata"]["hybrid"]["evidence_diagnostics"]["final"][1]=="ACCEPTED"

def test_pts_are_actual_source_frame_not_requested_seek(tmp_path):
    c=ctx(tmp_path,["What color is the screen?"])
    agent=AtlasAgent(c,config=CFG,transport=lambda *_:pytest.fail("no API"))
    # 3fps video has no frame at requested 2.1. Raw evidence must name
    # the actual decoded frame at 2.333 rather than the requested seek.
    import subprocess
    sparse=tmp_path/"sparse.mp4"
    subprocess.run(["ffmpeg","-v","error","-i",str(FIX),"-vf","fps=3","-an","-c:v","libx264","-threads","1",str(sparse)],check=True)
    c.local_video_path=str(sparse)
    content,rows=agent.make_frames([2.1],"high",exact_pts=True)
    assert rows and rows[0][0]["start_s"]==pytest.approx(2.333,abs=.001)
    assert "timestamp=2.333s" in content[0]["text"]
