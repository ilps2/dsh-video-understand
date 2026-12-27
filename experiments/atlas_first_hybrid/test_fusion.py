"""Free mocked regressions. No network."""
import json,sys
from pathlib import Path
from fusion import plan_review,adjudicate,combined_call,review_reasons
def row(answer="red",status="answered",times=[1.0],**kw):return dict(question_id="v-q1",answer=answer,status=status,evidence_s=times,review_s=[],region=None,line=None,needs_review=False,decision=None,**kw)
def meta():return {"shared_index":{"events":[{"t":1.0,"score":9,"roi":[.2,.2,.5,.5],"kind":"localized"},{"t":2.0,"score":8,"roi":[.3,.3,.7,.7],"kind":"localized"}],"tracks":[],"fps":6},"shown_regions":[{"t":1.0,"roi":[.2,.2,.5,.5]}]}
def test_route():
    qs=[{"question_en":"What color is the ball?"},{"question_en":"Read the exact small text on the screen."}]
    first={1:row(),2:row()}
    p,j=plan_review(qs,first,meta(),4)
    assert 1 not in p and "fine" in p[2]
    assert any(x["detail"]=="high" for x in j) and len(j)<=6
def test_adjudication():
    a={1:row()};b={1:dict(row("blue",times=[2]),decision="replace")}
    assert adjudicate(a,b,{1:["fine"]},[{"t":2}])[1]["answer"]=="blue"
    assert adjudicate(a,b,{1:["fine"]},[{"t":3}])[1]["answer"]=="red"
    assert adjudicate(a,{1:row("blue",status="insufficient_evidence")},{1:["fine"]},[{"t":2}])[1]["answer"]=="red"
def test_no_review_simple():
    p,j=plan_review([{"question_en":"What color is the ball?"}],{1:row()},meta(),4)
    assert not p and not j
def test_invalid_hints():
    r=dict(row(status="insufficient_evidence",times=[]),review_s=[1000])
    p,j=plan_review([{"question_en":"What color is the ball?"}],{1:r},meta(),4)
    assert len(j)<=6 and all(0<=x["t"]<4 for x in j)
def test_actual_video_mock(path,duration):
    calls=[]
    def fake(url,key,body,timeout):
        content=body["messages"][0]["content"];calls.append(content)
        if len(calls)==1:ans={"id":1,"answer":"BAD","status":"answered","evidence_s":[1.0],"needs_review":True,"review_s":[1.0],"region":[.1,.1,.7,.7]}
        else:
            assert len([x for x in content if x["type"]=="image_url"])<=6
            ans={"id":1,"answer":"GOOD","status":"answered","decision":"replace","evidence_s":[1.0]}
        return {"choices":[{"message":{"content":json.dumps({"answers":[ans]})}}],"usage":{"prompt_tokens":100,"completion_tokens":20,"prompt_cache_hit_tokens":0,"prompt_cache_miss_tokens":100}},None
    a,ar,f,fr,est=combined_call(path,{"id":"v","duration_s":duration},[{"question_id":"v-q1","question_en":"Read the exact text."}],"dummy",fake)
    assert len(calls)==2 and ar["frames"]==1 and f[0]["answer"]=="GOOD" and a[0]["answer"]=="BAD"
    assert fr["api_requests"]==2 and fr["frames"]<=7 and est>ar["conservative_cost_cny"]
if __name__=="__main__":
    test_route();test_adjudication();test_no_review_simple();test_invalid_hints()
    if len(sys.argv)>1:test_actual_video_mock(Path(sys.argv[1]),float(sys.argv[2]))
    print("Mocked routing, bounded original-frame extraction, shared call accounting and evidence-based adjudication passed.")
