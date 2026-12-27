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
        return response([answer(2,[0.0,rr[-1]],"2.0")])
    AtlasAgent(c,config=CFG,transport=transport).run()
    assert len(calls)==2
    assert c.avis["answers"][0]["answer"]=="red"
    assert c.avis["metadata"]["hybrid"]["rounds"][1]["questions"]==[2]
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
