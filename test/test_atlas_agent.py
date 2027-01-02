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
        # A real nearby sample but no valid boundary pair: preserve an
        # explicitly tentative estimate rather than claiming exact onset.
        t=min(rr,key=lambda t:abs(t-2.0))
        return response([answer(2,[t],str(t))])
    AtlasAgent(c,config=CFG,transport=transport).run()
    assert len(calls)==2
    assert c.avis["answers"][0]["answer"]=="red"
    assert c.avis["metadata"]["hybrid"]["rounds"][1]["questions"]==[2]
    assert c.avis["answers"][1]["answer_status"]=="partially_answered"
    assert c.avis["answers"][1]["evidence_quality"]=="partial"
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
    assert plan==[63.4,63.5,63.6]

def test_unrelated_temporal_observations_mark_partial(tmp_path):
    c=ctx(tmp_path,["Which color appeared first?"],max_rounds=1)
    def transport(body,*_):
        return response([dict(answer(1,[0.0,2.5],"red"),events=[{"t":0.0,"observation":"same red"},{"t":2.5,"observation":"same red"}])])
    AtlasAgent(c,config=CFG,transport=transport).run()
    assert c.avis["answers"][0]["answer_status"]=="partially_answered"
    assert c.avis["answers"][0]["answer"]=="red"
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

def test_local_pixel_sequence_without_optional_prose_not_forced_to_review(tmp_path):
    c=ctx(tmp_path,["Which color appeared first?"])
    calls=[]
    def transport(body,*_):
        calls.append(body)
        return response([answer(1,[0.0,2.5],"red")])
    AtlasAgent(c,config=CFG,transport=transport).run()
    a=c.avis["answers"][0]
    assert len(calls)==1
    assert a["answer"]=="red" and a["answer_status"]=="answered"
    assert a["evidence_quality"]=="supported" and "共同可见区域" in a["evidence_note"]
    assert c.avis["metadata"]["hybrid"]["evidence_diagnostics"]["screen"][1]["temporal_method"]=="local_distinct_states"
    assert a["confidence"] is None

def test_reject_wrong_time_and_unproved_absence(tmp_path):
    c=ctx(tmp_path,["At what second did the screen change?","Does a TARGET card appear? If not answer ABSENT."],max_rounds=1)
    def transport(body,*_):
        return response([answer(1,[0.0],"4.8"),answer(2,[0.0,2.5],"ABSENT")])
    AtlasAgent(c,config=CFG,transport=transport).run()
    a,b=c.avis["answers"]
    assert a["answer_status"]==b["answer_status"]=="insufficient_evidence"
    assert a["evidence_reason"]=="TIMING_NOT_NEAR_EVIDENCE"
    assert b["evidence_reason"]=="ABSENCE_NOT_PROVEN"

def test_choose_review_preserves_valid_evidence_without_new_image():
    from engine.atlas_evidence import row_for,choose_review
    def e(t):return {"id":str(t),"start_s":t,"end_s":t,"source":"visual_l1","reason":"Atlas original sampled scene image"}
    old=row_for("Which event came first?","red",[e(0),e(2.5)],"MISSING_DISTINCT_EVENT_OBSERVATIONS")
    same=row_for(old["question"],"red",[e(0),e(2.5)],None)
    assert choose_review(old,same,set())["answer_status"]=="answered"
    different=row_for(old["question"],"blue",[e(0),e(2.5)],None)
    assert choose_review(old,different,set())["evidence_reason"]=="CONFLICTING_CANDIDATES"
    different["evidence"].append(e(3.0))
    assert choose_review(old,different,{"3.0"})["answer"]=="blue"
    partial=row_for(old["question"],"blue",[e(3.0)],"MISSING_DISTINCT_EVENT_OBSERVATIONS")
    assert choose_review(old,partial,{"3.0"})["answer_status"]=="insufficient_evidence"
    retract=row_for(old["question"],"",[e(3.0)],"MODEL_NEEDS_MORE")
    assert choose_review(old,retract,{"3.0"})["evidence_reason"]=="REVIEW_MODEL_UNCERTAIN"

def test_partial_visible_through_pipeline(tmp_path,monkeypatch):
    from engine.pipeline import run_pipeline
    c=ctx(tmp_path,["Which color appeared first?"],max_rounds=1)
    def transport(body,*_):return response([answer(1,[0.0],"red")])
    monkeypatch.setattr("engine.atlas_agent.AtlasAgent",lambda c,layer=None:AtlasAgent(c,layer,config=CFG,transport=transport))
    result=run_pipeline(c)
    assert not result["errors"] and not validate_result(result)
    a=result["answers"][0]
    assert a["answer"]=="red" and a["answer_status"]=="partially_answered"
    assert a["evidence_quality"]=="partial" and a["evidence_note"]
    a["evidence_quality"]="supported"
    assert any("evidence_quality" in x for x in validate_result(result))

def test_approximate_state_cannot_be_literal_frame():
    agent=object.__new__(AtlasAgent)
    agent.duration=5
    agent.items={}
    refs=agent._atlas_refs({"base_times":[0.0],"shown_regions":[{"t":2.5,"roi":[0,0,.5,.5],"runs_shown":[(2.0,3.0)]}]})
    agent.questions=[{"id":1,"question":"What color is shown?"}]
    agent.call=lambda *a,**kw:{"content":json.dumps({"answers":[answer(1,[2.0],"blue")]})}
    out,_=agent._query([1],[],{e["id"] for e in refs},{"atlas_fps":6})
    assert out[1]["answer_status"]=="partially_answered"
    assert any("Atlas original crop" in e["reason"] and e["start_s"]==2.5 for e in out[1]["evidence"])

def test_occlusion_color_is_tracking_not_order():
    from engine.atlas_evidence import kind
    assert kind("Which color disk emerges on the right after passing behind the gray barrier?")=="count_or_motion"
    assert kind("Which symbol appears first in the central panel?")=="order"

def test_model_partial_is_not_promoted_to_confirmed(tmp_path):
    c=ctx(tmp_path,["What color is the screen?"],max_rounds=1)
    def transport(body,*_):return response([dict(answer(1,[0.0],"red"),status="partially_answered")])
    AtlasAgent(c,config=CFG,transport=transport).run()
    a=c.avis["answers"][0]
    assert a["answer"]=="red" and a["evidence_quality"]=="partial"
    assert a["evidence_reason"]=="MODEL_PARTIAL"

def test_local_state_pair_rejects_repeated_nonoverlap_and_approximate():
    import numpy as np
    from engine.atlas_evidence import displayed_state_change,temporal_observations
    full=(0,0,1,1)
    red=np.zeros((72,128,3),dtype=np.uint8);red[...,0]=200
    blue=np.zeros_like(red);blue[...,2]=200
    assert displayed_state_change((full,red),(full,blue))
    assert not displayed_state_change((full,red),(full,red.copy()))
    assert not displayed_state_change((full,red),(full,red+3))
    assert not displayed_state_change(((0,0,.4,1),red),((.6,0,1,1),blue))
    def e(i,t,reason="Atlas original sampled scene image"):
        return {"id":i,"start_s":t,"end_s":t,"reason":reason,"source":"visual_l1"}
    a,b=e("a",1),e("b",3)
    pixels={"a":(full,red),"b":(full,blue)}
    assert temporal_observations({},[a,b],[a,b],5,pixels,"order","red")==([a,b],"local_distinct_states")
    assert temporal_observations({},[a],[a,b],5,pixels,"order","red")==([],None)
    approx=e("b",3,"Atlas approximate matching sampled state")
    assert temporal_observations({},[a,approx],[a,approx],5,pixels,"order","red")==([],None)
    assert temporal_observations({},[a,b],[a,b],5,{"a":(full,red),"b":(full,red.copy())},"order","red")==([],None)
    assert temporal_observations({},[a,b],[a,b],5,pixels,"duration","2")==([],None)
    ev={"events":[{"t":1,"observation":"red"},{"t":3,"observation":"blue"}]}
    assert temporal_observations(ev,[],[a,b],5,pixels,"duration","2")==([a,b],"explicit_roles")
    assert temporal_observations(ev,[],[a,b],5,pixels,"duration","4")==([],None)
    bad={"events":[{"t":1,"observation":"same"},{"t":3,"observation":"same"}]}
    assert temporal_observations(bad,[a,b],[a,b],5,pixels,"order","red")==([],None)

def test_event_times_can_be_literal_evidence_without_repeated_field(tmp_path):
    c=ctx(tmp_path,["Which color appeared first?"],max_rounds=1)
    def transport(body,*_):
        return response([dict(answer(1,[],"red"),events=[{"t":0,"observation":"red"},{"t":2.5,"observation":"blue"}])])
    AtlasAgent(c,config=CFG,transport=transport).run()
    assert c.avis["answers"][0]["answer_status"]=="answered"
    assert len(c.avis["answers"][0]["evidence"])==2

def test_close_timing_estimates_remain_partial_not_conflict():
    from engine.atlas_evidence import row_for,choose_review,kind
    def e(t):return {"id":str(t),"start_s":t,"end_s":t,"source":"visual_l2","reason":"Full sampled image."}
    q="When did the lamp turn on?"
    first=row_for(q,"2.5",[e(2.55)],"UNBRACKETED_TRANSITION")
    second=row_for(q,"2.6",[e(2.55)],"UNBRACKETED_TRANSITION")
    got=choose_review(first,second,set(),6)
    assert got["answer_status"]=="partially_answered"
    far=row_for(q,"2.9",[e(2.55)],"UNBRACKETED_TRANSITION")
    assert choose_review(first,far,set(),6)["evidence_reason"]=="CONFLICTING_CANDIDATES"
    different=row_for(q,"2.6",[e(2.7)],"UNBRACKETED_TRANSITION")
    assert choose_review(first,different,set(),6)["evidence_reason"]=="CONFLICTING_CANDIDATES"
    assert kind("How many seconds did the light stay on?")=="duration"

def test_disjoint_states_require_shared_earlier_same_scene_real_base():
    from engine.atlas_evidence import temporal_observations
    import numpy as np
    def e(i,t,reason="Atlas original crop"):
        return {"id":i,"start_s":t,"end_s":t,"reason":reason,"source":"visual_l1"}
    a,b,z=e("a",1),e("b",2),e("z",0,"Atlas original sampled scene image")
    black=np.zeros((72,128,3),dtype=np.uint8)
    red=black[:,:40].copy();red[...,0]=200
    blue=black[:,:40].copy();blue[...,2]=200
    pixels={"a":((0,0,.3,1),red,0),"b":((.7,0,1,1),blue,0),"z":((0,0,1,1),black,0)}
    assert temporal_observations({},[a,b],[a,b,z],5,pixels,"order","red")==([a,b,z],"local_common_baseline")
    assert temporal_observations({},[a,b],[a,b],5,pixels,"order","red")==([],None)
    later=e("z",3,"Atlas original sampled scene image")
    assert temporal_observations({},[a,b],[a,b,later],5,pixels,"order","red")==([],None)
    pixels["z"]=((0,0,1,1),black,1)
    assert temporal_observations({},[a,b],[a,b,z],5,pixels,"order","red")==([],None)

def test_precise_boundary_seek_uses_tight_neighbor_pair_and_no_more_frames():
    from engine.atlas_evidence import review_plan, validate_boundary
    q="At what second does the target first appear?"
    # First visible scan sample lands between two tenth-second grid points.
    # The old plan rounded outward to [63.1,63.4], too wide for its own
    # .25s validation gate even though both images show the transition.
    meta={"fps":6,"shown_regions":[{"t":63.333,"runs_shown":[(63.333,64.)]}]}
    plan=review_plan(meta,[1],[{"question":q}],{1:{"answer":"63.333","evidence_s":[63.333]}},{1:{"evidence":[]}},100,[],5)
    assert plan[:2]==[63.3,63.4] and len(plan)==5 and len(set(plan))==5
    def evidence(t):return {"id":str(t),"start_s":t,"end_s":t,"source":"visual_l2","reason":"Full sampled image."}
    pool=[evidence(t) for t in plan]
    assert validate_boundary({"boundary_s":[63.3,63.4]},pool,100,6,"63.4","onset")==pool[:2]

def test_first_state_run_is_locator_not_later_representative():
    from engine.atlas_evidence import transition_anchor,review_plan
    meta={"fps":6,"shown_regions":[{"t":97.0,"runs_shown":[(23.5,24.),(96.5,98.)],
                                    "local_state_runs":[(23.5,24.),(96.5,98.)]}]}
    # Link to the model-cited representative; search earliest matching run.
    assert transition_anchor(meta,97.,[97.],"onset",True)==23.5
    assert transition_anchor(meta,97.,[97.],"onset",False)==96.5
    # Without a model citation for that region, don't move to an unrelated
    # distant occurrence merely because the question says first.
    assert transition_anchor(meta,97.,[42.],"onset",True)==96.5
    q="At what second does the object first appear?"
    plan=review_plan(meta,[1],[{"question":q}],{1:{"answer":"97","evidence_s":[97.]}},{1:{"evidence":[]}},120,[],5)
    assert plan[:2]==[23.4,23.5] and len(plan)<=5
    assert 96.4 in plan and 96.5 in plan

def test_compound_order_brackets_two_relevant_events_with_same_budget():
    from engine.atlas_evidence import review_plan
    q="Which event happens immediately before the light comes on?"
    meta={"fps":6,"shown_regions":[{"t":3.0,"runs_shown":[(2.833,3.333)]},
                                   {"t":4.166,"runs_shown":[(4.166,4.833)]}]}
    mapped={1:{"evidence_s":[3.,4.166],"events":[{"t":3.,"observation":"switch"},{"t":4.166,"observation":"lamp"}]}}
    plan=review_plan(meta,[1],[{"question":q}],mapped,{1:{"evidence":[]}},10,[],5)
    assert plan[:4]==[2.8,2.9,4.1,4.2] and len(plan)==5
    assert review_plan(meta,[1],[{"question":q}],mapped,{1:{"evidence":[]}},10,[],3)==[]

def test_explicit_literal_boundary_is_citation_even_when_evidence_list_omitted(tmp_path):
    c=ctx(tmp_path,["At what second does the blue screen appear?"])
    calls=[]
    def transport(body,*_):
        calls.append(body)
        if len(calls)==1:return response([dict(answer(1,[2.5],"2.5"),seek_times=[2.5])])
        assert len(images(body))<=6
        return response([dict(answer(1,[],"2.5"),boundary_s=[2.4,2.5])])
    AtlasAgent(c,config=CFG,transport=transport).run()
    a=c.avis["answers"][0]
    assert len(calls)==2
    assert a["answer_status"]=="answered" and a["answer"]=="2.5"
    assert a["evidence_interval_s"]==[2.4,2.5]
    assert len(a["evidence"])==2
