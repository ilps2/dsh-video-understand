"""Question-specific temporal evidence and bounded review planning for Atlas.

Times identify observations, not continuous presence. The visual model supplies
semantic roles; local validation checks their provenance and temporal geometry,
not whether a semantic interpretation is true.
"""
import math
import re
from .hybrid_agent import track_needed, sequence_required

def kind(question):
    q=question.casefold()
    # Classify requested time, not merely a word such as "first" in an object question.
    if any(w in q for w in ("how long", "duration", "how many seconds", "time elapsed", "time between", "持续多久", "多长时间", "持续几秒", "相隔几秒", "间隔多久")):
        return "duration"
    time_request=bool(re.search(r"\b(?:at\s+(?:approximately\s+)?what\s+(?:time|second|timestamp)|what\s+(?:time|second|timestamp)\s+(?:did|does|was|is)|when\s+(?:did|does|was|is|do|will))\b",q))
    time_request |= any(w in q for w in ("什么时候","何时","第几秒","哪一秒","几秒时","什么时间","出现时间","消失时间"))
    if time_request:
        return "offset" if any(w in q for w in ("disappear","stop","end","turn off","last appear","消失","结束","熄灭","停止")) else "onset"
    if any(w in q for w in ("how many","count","多少","几个","几次","计数")):
        return "count_or_motion"
    if track_needed(question) and not any(w in q for w in ("which happened first","which event occurred first","which came first","in what order","先后顺序","哪个事件先","什么顺序")):
        return "count_or_motion"
    if any(w in q for w in ("before","after","first","last","order","sequence","先后","之前","之后","首先","最后","顺序","最先","最早")):
        return "order"
    if track_needed(question):
        return "count_or_motion"
    return "order" if sequence_required(question) else "fact"

def number(v):
    return type(v) in (int,float) and math.isfinite(v)

def match(t,pool,duration,actual=False,full=False):
    # Atlas labels have one or two decimals; raw frames can show three.
    # Only accept rounding of literal labels, not nearby unshown times.
    if not number(t) or not 0<=t<duration:return None
    pool=[e for e in pool if not actual or "approximate matching sampled state" not in e["reason"]]
    if full:pool=[e for e in pool if "Full sampled image" in e["reason"] or "Atlas original sampled scene image" in e["reason"]]
    if not pool:return None
    tolerance=.051 if abs(t-round(t,1))<1e-6 else .0051 if abs(t-round(t,2))<1e-6 else .00051
    near=min(pool,key=lambda e: (abs(e["start_s"]-t), "approximate matching sampled state" in e["reason"],e["id"]))
    return near if abs(near["start_s"]-t)<=tolerance else None

def validate_boundary(row,pool,duration,rate,answer,typ):
    pair=row.get("boundary_s")
    if not isinstance(pair,list) or len(pair)!=2:return None
    try:v=float(answer)
    except (ValueError,TypeError):return None
    if not math.isfinite(v):return None
    a,b=pair
    # Clip start is an observed onset within the clip, not proof of onset before it.
    if a is None:
        end=match(b,pool,duration,actual=True,full=True)
        if typ=="onset" and end and end["start_s"]<=.001 and abs(v)<=.051 and "Full sampled image" in end["reason"]:
            return [end]
        return None
    start=match(a,pool,duration,actual=True,full=typ=="onset");end=match(b,pool,duration,actual=True,full=typ=="offset")
    if not start or not end:return None
    l,r=start["start_s"],end["start_s"]
    # Two literal full-frame/region observations that bracket the semantic
    # transition, not merely two timestamps on a deduplicated state.
    # For absence, a crop by itself cannot certify the whole scene.
    if not 0<r-l<=max(.25,min(.50,1.5/max(rate,1)))+.002:return None
    if not l-.051<=v<=r+.051:return None
    return [start,end]


def displayed_state_change(first,second):
    """Check meaningful pixel change in the *common visible* source region.
    
    Inputs are (normalized ROI, downsampled actual pixels). This is structural
    corroboration of the model's chosen evidence, not semantic classification.
    Disjoint crops, near-duplicate pixels and matching state timestamps do not
    establish a sequence; never compare unshown portions of a source image.
    """
    if first is None or second is None:return False
    import numpy as np
    from PIL import Image
    a,x=first[:2];b,y=second[:2]
    common=(max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3]))
    if common[2]-common[0]<.025 or common[3]-common[1]<.025:return False
    def crop(roi,pixels):
        h,w=pixels.shape[:2]
        l,t,r,d=common
        rect=(max(0,math.ceil((l-roi[0])/(roi[2]-roi[0])*w-1e-6)),
              max(0,math.ceil((t-roi[1])/(roi[3]-roi[1])*h-1e-6)),
              min(w,math.floor((r-roi[0])/(roi[2]-roi[0])*w+1e-6)),
              min(h,math.floor((d-roi[1])/(roi[3]-roi[1])*h+1e-6)))
        if rect[2]-rect[0]<3 or rect[3]-rect[1]<3:return None
        return Image.fromarray(pixels).crop(rect)
    x,y=crop(a,x),crop(b,y)
    if x is None or y is None:return False
    width=min(x.width,y.width,64);height=min(x.height,y.height,36)
    if width*height<36:return False
    d=np.max(np.abs(np.asarray(x.resize((width,height),Image.Resampling.BOX),dtype=np.int16)-
                    np.asarray(y.resize((width,height),Image.Resampling.BOX),dtype=np.int16)),axis=-1)
    # Suppress isolated coding noise and require a spatially material change.
    return np.count_nonzero(d>=30)>=max(6,math.ceil(.025*d.size))

def temporal_observations(row,refs,pool,duration,pixels,typ,answer):
    """Resolve explicit semantic observations or ordered visual citations.
    
    Optional role descriptions should not be a mandatory output-format hurdle.
    In their absence accept only model-cited literal samples with independently
    detectable distinct visual states in their common visible region, or two
    disjoint changes against an earlier shown common-scene baseline. This
    measures structural evidence; it does not prove the model's interpretation.
    """
    events=row.get("events")
    observations=[]
    citations=[e for e in refs if literal(e)]
    for event in events[:12] if isinstance(events,list) else []:
        if not isinstance(event,dict) or not isinstance(event.get("observation"),str) or not event["observation"].strip():continue
        e=match(event.get("t"),pool,duration,actual=True)
        if e:
            observations.append((e,event["observation"].strip().casefold()))
    for j,(a,role_a) in enumerate(observations):
        for b,role_b in observations[j+1:]:
            if a["start_s"]==b["start_s"] or role_a==role_b:continue
            p,q=pixels.get(a["id"]),pixels.get(b["id"])
            if p is not None and q is not None:
                # Explicit distinct semantic roles can refer to disjoint actual
                # crops. For shared regions, reject near-identical evidence.
                ra,rb=p[0],q[0]
                overlapping=min(ra[2],rb[2])-max(ra[0],rb[0])>=.025 and min(ra[3],rb[3])-max(ra[1],rb[1])>=.025
                if overlapping and not displayed_state_change(p,q):continue
            if typ=="duration":
                try:value=float(answer)
                except (ValueError,TypeError):continue
                if not math.isfinite(value) or abs(abs(b["start_s"]-a["start_s"])-value)>.25:continue
            return [a,b],"explicit_roles"
    # If the model explicitly supplied roles but they were contradictory,
    # duplicate or unmatchable, don't silently discard them to pass the gate.
    if isinstance(events,list) and events:return [],None
    if typ!="order":return [],None
    for j,a in enumerate(citations):
        for b in citations[j+1:]:
            if a["start_s"]==b["start_s"]:continue
            x,y=pixels.get(a["id"]),pixels.get(b["id"])
            if displayed_state_change(x,y):
                return [a,b],"local_distinct_states"
            # Disjoint ROIs can depict separate events (e.g. a switch and lamp).
            # Require two model-cited actual crops and a *shown*, earlier,
            # same-scene full-frame baseline witnessing change in both ROIs.
            # Do not compare across scene cuts or infer that unseen frames agree.
            if not x or not y or len(x)<3 or len(y)<3 or x[2]!=y[2]:continue
            ra,rb=x[0],y[0]
            disjoint=min(ra[2],rb[2])<=max(ra[0],rb[0]) or min(ra[3],rb[3])<=max(ra[1],rb[1])
            if not disjoint:continue
            for base in pool:
                if not literal(base) or base["start_s"]>=min(a["start_s"],b["start_s"]):continue
                z=pixels.get(base["id"])
                if not z or len(z)<3 or z[2]!=x[2] or z[0]!=(0,0,1,1):continue
                if displayed_state_change(z,x) and displayed_state_change(z,y):
                    return [a,b,base],"local_common_baseline"
    return [],None

def transition_anchor(meta, hint, cited, typ, first=False):
    """Locate a state boundary from local matching-state runs, not semantic evidence.

    A model often cites a representative crop or an approximate sampled-state
    endpoint instead of the first occurrence. Match only runs linked to that
    hint; an unrelated state which happens at the same time is not a reliable
    semantic match. Prefer a model-cited literal representative over proximity.
    The returned time is only a seek target for original full-frame validation.
    """
    step=1/max(1,meta["fps"])
    candidates=[]
    for region in meta.get("shown_regions",[]):
        rep=region["t"]
        shown=region.get("runs_shown",[])
        runs=region.get("local_state_runs",shown)
        if not runs:continue
        displayed=[rep,*[t for pair in shown for t in pair]]
        rep_cited=any(abs(c-rep)<=.051 for c in cited)
        linked=rep_cited or any(abs(c-d)<=.051 for c in cited for d in displayed)
        # A representative can be safely linked when the model's numeric hint
        # is close to it OR inside a rendered run, not merely a coincident
        # unrelated local (unshown) run.
        nearby=[(a,b) for a,b in shown if a-step<=hint<=b+step]
        if abs(rep-hint)>max(.051,step) and not nearby:continue
        if not nearby:
            nearby=[(a,b) for a,b in runs if a-step<=rep<=b+step]
        if not nearby:continue
        # For an explicitly earliest occurrence, inspect the earliest matching
        # run of the same model-linked region. Never promote its semantics or
        # infer continuous presence from this local locator.
        relevant=runs if first and linked and typ=="onset" else nearby
        anchors=[a if typ=="onset" else b+step for a,b in relevant]
        anchor=min(anchors) if first and linked and typ=="onset" else min(anchors,key=lambda t:abs(t-hint))
        candidates.append((not linked,not rep_cited,abs(rep-hint),abs(anchor-hint),anchor))
    return min(candidates)[-1] if candidates else hint


def needs_compound_order_review(question):
    q=question.casefold()
    return any(w in q for w in ("immediately before","immediately after","just before","just after",
                                 "right before","right after","紧接着","紧挨着","紧邻"))


def review_plan(meta,pending,questions,mapped,answers,duration,existing,limit):
    """Reserve complete boundary pairs before generic ranked frame recovery."""
    if limit<=0:return []
    rate=max(1,meta["fps"]);step=max(.1,1/rate)
    seen={round(t,1) for t in existing};out=[]
    def add_group(points):
        group=list(dict.fromkeys(round(t,1) for t in points if 0<=round(t,1)<duration and round(t,1) not in seen))
        if len(group)+len(out)>limit:return False
        out.extend(group);seen.update(group);return True
    def valid(xs):
        return [float(t) for t in xs[:12] if number(t) and 0<=t<duration] if isinstance(xs,list) else []
    temporal=[]
    alternatives=[]
    compound=[]
    def around(t):
        # First reserve adjacent 0.1s seeks in the existing extraction grid.
        # The previous outward rounding sometimes made the two requested
        # samples >0.25s apart, causing the strict bracket gate to reject them.
        # The remaining slots expand the local window, not the uniform scan.
        lo=math.floor(t*10+1e-7)
        hi=math.ceil(t*10-1e-7)
        if lo==hi:lo-=1
        return ((lo/10,hi/10),((hi+1)/10,(lo-1)/10,(hi+2)/10,(lo-2)/10))
    for i in pending:
        q=questions[i-1]["question"]
        typ=kind(q)
        row=mapped.get(i,{})
        cited=valid(row.get("evidence_s")) + [e["start_s"] for e in answers[i]["evidence"] if literal(e)]
        if typ in ("onset","offset"):
            primary=valid(row.get("seek_times"))
            try:
                v=float(row.get("answer"))
                if math.isfinite(v) and 0<=v<duration:primary.insert(0,v)
            except (ValueError,TypeError):pass
            primary+=valid(row.get("boundary_s"))+cited
            if not primary:continue
            first=any(w in q.casefold() for w in ("first","earliest","开始","第一次","最早","首次"))
            anchor=transition_anchor(meta,primary[0],cited,typ,first)
            temporal.append(around(anchor))
            # When the earliest locally matching state and the candidate's
            # actual run differ substantially, inspect both when capacity
            # allows. Earlier resemblance is not proof of object identity.
            if first and typ=="onset":
                other=transition_anchor(meta,primary[0],cited,typ,False)
                if abs(other-anchor)>max(.3,2*step):
                    alternatives.append(around(other))
        elif typ=="order" and needs_compound_order_review(q):
            # A compound relation needs two separate event states; one nearby
            # frame from each isn't enough. Use explicit role timestamps first.
            roles=row.get("events")
            times=valid([e.get("t") for e in roles if isinstance(e,dict)]) if isinstance(roles,list) else []
            times+=cited
            distinct=[]
            for t in times:
                if all(abs(t-x)>max(.2,step) for x in distinct):distinct.append(t)
            if len(distinct)>=2:
                anchors=[transition_anchor(meta,t,[t],"onset") for t in distinct[:2]]
                if abs(anchors[0]-anchors[1])>max(.2,step):
                    compound.append([around(t) for t in anchors])
    # Prioritize complete precise timing brackets, then paired compound event
    # brackets; only use extra slots for neighboring samples. No extra upload
    # allowance or model round is created by this planner.
    additional=[]
    for pair,near in temporal:
        if add_group(pair):additional.append(near)
    for events in compound:
        points=[t for pair,_ in events for t in pair]
        if add_group(points):additional.extend(near for _,near in events)
    for pair,near in alternatives:
        if add_group(pair):additional.append(near)
    for j in range(4):
        for near in additional:add_group([near[j]])
    return out


PARTIAL_REASONS={"UNBRACKETED_TRANSITION","MISSING_DISTINCT_EVENT_OBSERVATIONS","MISSING_DISTINCT_TIMESTAMPS","APPROXIMATE_STATE_ONLY","MODEL_PARTIAL"}
NOTES={
    "UNBRACKETED_TRANSITION":"已观察到相关画面，所给时间仅为抽样估计；缺少紧邻的转变前后帧。",
    "MISSING_DISTINCT_EVENT_OBSERVATIONS":"有相关画面，但未完整确认各事件的先后或持续区间。",
    "MISSING_DISTINCT_TIMESTAMPS":"有相关画面，但不同物体身份、计数或连续运动的证据不完整。",
    "APPROXIMATE_STATE_ONLY":"引用的是近似重复状态的代表画面，不证明指定时刻的连续状态。",
    "MODEL_PARTIAL":"模型只确认部分视觉证据，回答为暂定结论。",
    "ABSENCE_NOT_PROVEN":"抽样画面不能证明目标在整段视频中从未出现。",
    "TIMING_NOT_NEAR_EVIDENCE":"所给时间与已展示画面时间无可验证的接近关系。",
    "CONFLICTING_CANDIDATES":"两轮候选互相矛盾，原帧未提供足够的新证据以解决冲突。",
    "REVIEW_MODEL_UNCERTAIN":"复核模型仍明确表示证据不足，不能将候选当成可靠回答。",
    "NO_VALID_TIMESTAMP":"没有可匹配的实际画面时间戳。",
    "MODEL_NEEDS_MORE":"模型明确要求更多证据，未确认候选。",
    "MODEL_INSUFFICIENT":"模型未确认有充分的视觉证据。",
}
def literal(e):
    return "approximate matching sampled state" not in e["reason"]

def absence_value(v):
    return isinstance(v,str) and v.strip().casefold().rstrip(".。") in {"absent","not present","never appears","not visible","not shown","未出现","从未出现","不存在","没有出现"}

def temporal_value_near(answer,refs,rate,duration):
    """A point estimate needs a nearby observed sample, not any video timestamp."""
    try:v=float(answer)
    except (ValueError,TypeError):return False
    if not math.isfinite(v) or not 0<=v<duration:return False
    # A first-visible estimate is not a certified boundary; retain this bound
    # independently of the stricter bracket check.
    gap=max(.30,min(1.0,2.0/max(rate,1)))
    return any(abs(e["start_s"]-v)<=gap+1e-6 for e in refs)

def row_for(question,value,refs,reason=None,interval=None):
    """Maintain schema-v1 status, exact answer value and explicit evidence quality."""
    if reason is None:
        quality,status="supported","answered"
        note="已匹配实际画面证据；不等同于独立验证答案正确。"
    elif reason in PARTIAL_REASONS:
        quality,status="partial","partially_answered"
        note=NOTES[reason]
    else:
        quality,status="insufficient","insufficient_evidence"
        value="现有证据不足，无法可靠回答。"
        note=NOTES.get(reason,"当前证据不足，未确认答案。")
    result={"question":question,"answer":value,"answer_status":status,"confidence":None,
            "evidence":refs,"evidence_quality":quality,"evidence_reason":reason or "ACCEPTED","evidence_note":note}
    if interval is not None:result["evidence_interval_s"]=interval
    return result

def choose_review(first,second,new_ids,rate=6):
    """Use visible evidence; do not require new references merely as a formality.

    Contradictions without stronger newly observed evidence are abstentions.
    A failed/missing-usage review outside this function leaves the first result.
    """
    a,b=first["answer_status"],second["answer_status"]
    usable={"answered","partially_answered"}
    has_new=any(e["id"] in new_ids and literal(e) for e in second.get("evidence",[]))
    # A direct model retraction with newly inspected evidence is meaningful.
    if b not in usable:
        if a in usable and second.get("evidence_reason") in {"MODEL_INSUFFICIENT","MODEL_NEEDS_MORE","ABSENCE_NOT_PROVEN"}:
            # A completed review explicitly expressing doubt contradicts the
            # earlier tentative conclusion, even if it cited only old images.
            return row_for(first["question"],"",second.get("evidence",[]),"REVIEW_MODEL_UNCERTAIN")
        return first if a in usable else second
    if a not in usable:return second
    same=first["answer"].strip().casefold()==second["answer"].strip().casefold()
    if not same and kind(first["question"]) in ("onset","offset","duration","count_or_motion"):
        try:same=math.isfinite(float(first["answer"])) and float(first["answer"])==float(second["answer"])
        except (ValueError,TypeError):pass
    if not same:
        # Different rounded point estimates within one local sampling interval
        # can describe the same observed transition. Do not manufacture an
        # exact onset; preserve a tentative estimate only with shared actual
        # observations and a bounded difference. Counts are never merged.
        if a==b=="partially_answered" and kind(first["question"]) in ("onset","offset") and first.get("evidence_reason")==second.get("evidence_reason")=="UNBRACKETED_TRANSITION":
            try:
                x,y=float(first["answer"]),float(second["answer"])
                times_a={e["start_s"] for e in first["evidence"] if literal(e)}
                times_b={e["start_s"] for e in second["evidence"] if literal(e)}
                gap=max(.10,min(.25,1/max(rate,1)))
                shared=times_a & times_b
                if math.isfinite(x) and math.isfinite(y) and abs(x-y)<=gap+1e-6 and any(max(abs(t-x),abs(t-y))<=gap+1e-6 for t in shared):
                    return second if min(abs(t-y) for t in shared)<min(abs(t-x) for t in shared) else first
            except (ValueError,TypeError):pass
        # Only a structurally supported replacement backed by genuinely new
        # actual picture can override a different tentative original answer.
        if b=="answered" and has_new:return second
        return row_for(first["question"],"",second.get("evidence",[]),"CONFLICTING_CANDIDATES")
    # Same answer: a better local evidence structure can reuse a valid original
    # atlas timestamp. Never claim this constituted new independent evidence.
    if b=="answered":return second
    if a=="answered":return first
    # Same tentative answer; preserve the stronger provenance rather than
    # discarding it because a second API response cites only old frames.
    return second if len({e["id"] for e in second["evidence"] if literal(e)})>len({e["id"] for e in first["evidence"] if literal(e)}) else first
