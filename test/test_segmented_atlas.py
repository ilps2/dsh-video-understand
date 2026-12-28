"""Offline checks for long-video locator routing and bounded evidence recovery."""
import json
from pathlib import Path
import numpy as np
import pytest
from engine.segmented_atlas import (select_tiles,build_overview,eligible_long,
    parse_locators,target_groups,SegmentedAtlasAgent,W,H,MAX_SEGMENTS,TILES_PER_SEGMENT)
from engine.context import ProcessingContext
from engine.provider import DEEPSEEK_URL,FLASH
from engine.result_schema import validate_result
FIX=Path(__file__).parent/"fixtures"/"scene-switch-5s.mp4"
CFG=("fake",DEEPSEEK_URL,FLASH)

def ctx(tmp,questions=None):
    c=ProcessingContext(target=str(FIX),questions=questions or ["What exact code is shown on the sign?"],work_dir=str(tmp),cache_dir=str(tmp/"cache"),
        level="l2",hybrid=True,privacy_mode="remote_visual",no_download=True)
    c.local_video_path=str(FIX);c.video_metadata.update(duration_s=200,width=640,height=360)
    return c

def response(obj,usage=True):
    return {"choices":[{"message":{"content":json.dumps(obj)}}],"usage":{"prompt_tokens":100,"completion_tokens":10} if usage else {}}

def test_segment_diversity_and_rare_state():
    rate=2.;duration=201.;n=round(duration*rate)
    f=np.full((n,H,W,3),110,dtype=np.uint8)
    # A frequently repeated background and five independent short visuals.
    events=[40,75,112,150,180]
    colors=[[200,20,20],[30,180,30],[30,30,220],[230,210,30],[180,30,180]]
    for t,col in zip(events,colors):f[int(t*rate):int(t*rate)+2]=col
    tiles,segments,cuts=select_tiles(f,rate,duration)
    assert len(segments)<=MAX_SEGMENTS and len(tiles)<=MAX_SEGMENTS*TILES_PER_SEGMENT
    assert all(any(t<=x["t"]<t+1 for x in tiles) for t in events)
    assert segments[0]["start_s"]==0 and segments[-1]["end_s"]==duration
    assert all(segments[i]["end_s"]==segments[i+1]["start_s"] for i in range(len(segments)-1))

def test_overview_page_bounds(monkeypatch):
    f=np.zeros((402,H,W,3),dtype=np.uint8)
    f[10:12]=200
    monkeypatch.setattr("engine.segmented_atlas.scan",lambda *_:(f,2.))
    m=build_overview("unused",201)
    assert 1<=len(m["pages"])<=4 and all(0<len(p)<=2*1024*1024 for p in m["pages"])
    assert all(t["id"]==i+1 for i,t in enumerate(m["tiles"]))

def test_eligibility_restricted(tmp_path):
    c=ctx(tmp_path);assert eligible_long(c)
    c.questions=["How many distinct people appear throughout the video?"];assert not eligible_long(c)
    c.questions=["When did the light first appear?"];assert not eligible_long(c)
    c.questions=["What exact code is shown on the sign?"];c.window="1-10";assert not eligible_long(c)
    c.window=None;c.level="l0";assert not eligible_long(c)
    c.level="l2";c.privacy_mode="local_only";assert not eligible_long(c)

def test_locator_validation_and_fairness():
    tiles=[{"id":i+1,"segment":i+1,"t":float(i+1)} for i in range(9)]
    rows={"locations":[{"id":1,"tile_ids":[1,2,99]},{"id":2,"tile_ids":[99,3]},{"id":3,"tile_ids":[True,8]},{"id":99,"tile_ids":[1]}]}
    found=parse_locators(rows,[1,2,3,4],tiles)
    assert [[t["id"] for t in found[i]] for i in found]==[[1,2],[3],[8],[]]
    assert target_groups(found,[1,2,3,4],2)==([1,2],[1.,3.])
    assert target_groups(found,[1,2,3,4],2,1)==([1],[2.])

def mock_overview():
    return {"pages":[b"preview"],"tiles":[{"id":1,"segment":1,"t":12.0,"index":24},{"id":2,"segment":2,"t":100.0,"index":200}],
            "segments":[{"id":1},{"id":2}],"cuts":2,"samples":400,"fps":2.,"elapsed_s":.1}

def test_two_level_uses_raw_actual_refs(tmp_path,monkeypatch):
    c=ctx(tmp_path,["What exact code is shown on the sign?","What color is the object?"])
    monkeypatch.setattr("engine.segmented_atlas.build_overview",lambda *_:mock_overview())
    calls=[]
    def transport(body,*_):
        calls.append(body)
        if len(calls)==1:
            assert "Do not answer" in body["messages"][0]["content"][-1]["text"]
            return response({"locations":[{"id":1,"tile_ids":[2]},{"id":2,"tile_ids":[1]}]})
        assert "overview locator is NOT evidence" in body["messages"][0]["content"][-1]["text"]
        return response({"answers":[{"id":1,"answer":"ABC","status":"answered","evidence_s":[100],"needs_more":False},{"id":2,"answer":"red","status":"answered","evidence_s":[12],"needs_more":False}]})
    agent=SegmentedAtlasAgent(c,config=CFG,transport=transport)
    def frames(times,detail,**kw):
        assert kw["exact_pts"] and detail=="high"
        rows=[(agent.item("visual_l2",t,t,"Full sampled image."),(t,detail)) for t in times]
        content=[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,raw","detail":"high"}} for _ in rows]
        return content,rows
    monkeypatch.setattr(agent,"make_frames",frames)
    assert agent.run()
    assert len(calls)==2 and agent.sent_frames==3
    assert all(a["answer_status"]=="answered" for a in c.avis["answers"])
    assert len(c.evidence)==2 and {e["start_s"] for e in c.evidence}=={12.,100.}
    assert c.avis["metadata"]["hybrid"]["mode"]=="segmented_atlas"

def test_bad_locator_and_unknown_usage_do_not_spend_again(tmp_path,monkeypatch):
    c=ctx(tmp_path)
    monkeypatch.setattr("engine.segmented_atlas.build_overview",lambda *_:mock_overview())
    for payload,usage in [({"locations":[{"id":1,"tile_ids":[99]}]},True),({"locations":[{"id":1,"tile_ids":[1]}]},False)]:
        calls=[]
        def transport(body,*_):
            calls.append(body);return response(payload,usage)
        a=SegmentedAtlasAgent(c,config=CFG,transport=transport)
        monkeypatch.setattr(a,"make_frames",lambda *a,**k:pytest.fail("No verifier should be called"))
        a.run()
        assert len(calls)==1 and not c.evidence
        assert c.avis["answers"][0]["answer_status"]=="insufficient_evidence"

def test_run_hybrid_selects_long_path(tmp_path,monkeypatch):
    from engine.hybrid_agent import run_hybrid
    c=ctx(tmp_path)
    called=[]
    class Fake:
        def __init__(self,c,layer):called.append(c)
        def run(self):return True
    monkeypatch.setattr("engine.segmented_atlas.SegmentedAtlasAgent",Fake)
    assert run_hybrid(c) and called==[c]

def test_time_balanced_selection_reserves_early_distinct_state():
    rate=2.;duration=210.;n=int(rate*duration)
    f=np.full((n,H,W,3),100,dtype=np.uint8)
    # A short distinct view early in the first chapter, then many colorful cuts
    # in its later third. A pure diversity rank must not erase the earlier one.
    f[6:8]=[220,15,20]
    for j,color in enumerate(([20,200,30],[30,50,220],[240,220,10],[180,15,220],[200,100,35],[10,210,210])):
        f[40+j*3:42+j*3]=color
    tiles,segments,_=select_tiles(f,rate,duration)
    assert any(3<=t["t"]<4 for t in tiles)
    assert len([t for t in tiles if t["segment"]==1])<=TILES_PER_SEGMENT

def test_recovery_neighbors_are_bounded_and_require_new_raw_evidence(tmp_path,monkeypatch):
    c=ctx(tmp_path)
    def overview(*_):
        m=mock_overview()
        m["tiles"][0]["neighbors"]=[13.0,11.0]
        return m
    monkeypatch.setattr("engine.segmented_atlas.build_overview",overview)
    calls=[]
    def transport(body,*_):
        calls.append(body)
        if len(calls)==1:return response({"locations":[{"id":1,"tile_ids":[1]}]})
        if len(calls)==2:return response({"answers":[{"id":1,"answer":"","status":"insufficient_evidence","evidence_s":[],"needs_more":True}]})
        return response({"answers":[{"id":1,"answer":"ABC","status":"answered","evidence_s":[13],"needs_more":False}]})
    agent=SegmentedAtlasAgent(c,config=CFG,transport=transport)
    def frames(times,detail,**kw):
        assert kw["exact_pts"]
        rows=[(agent.item("visual_l2",t,t,"Full sampled image."),(t,detail)) for t in times]
        return [{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,raw","detail":"high"}} for _ in rows],rows
    monkeypatch.setattr(agent,"make_frames",frames)
    agent.run()
    assert len(calls)==3 and agent.sent_frames==4
    a=c.avis["answers"][0];assert a["answer_status"]=="answered" and a["evidence"][0]["start_s"]==13
