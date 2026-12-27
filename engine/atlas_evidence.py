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
    if any(w in q for w in ("how long", "duration", "持续多久", "多长时间", "持续几秒")):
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
    for i in pending:
        typ=kind(questions[i-1]["question"])
        if typ not in ("onset","offset"):continue
        row=mapped.get(i,{})
        primary=valid(row.get("seek_times"))
        candidate=row.get("answer")
        try:
            v=float(candidate)
            if math.isfinite(v) and 0<=v<duration:primary.insert(0,v)
        except (ValueError,TypeError):pass
        primary+=valid(row.get("boundary_s"))+valid(row.get("evidence_s"))
        primary += [e["start_s"] for e in answers[i]["evidence"]]
        if not primary:continue
        t=primary[0]
        # The visual-state run is a locator only. A representative sample may be
        # later than onset; prefer its nearest displayed run boundary.
        runs=[]
        for region in meta.get("shown_regions",[]):
            if abs(region["t"]-t)<=max(.051,step):
                runs.extend((a if typ=="onset" else b+step) for a,b in region.get("runs_shown",[]) if a-step<=t<=b+step)
        if runs:t=min(runs,key=lambda x:abs(x-t))
        # Quantize outward to ensure distinct samples on each side of the hint.
        before=max(0,math.floor((t-step)*10+1e-7)/10)
        center=max(0,math.ceil(t*10-1e-7)/10)
        after=math.ceil((t+step)*10-1e-7)/10
        temporal.append((before,center,after))
    # Fairness: first reserve before/after for each temporal question. Then
    # add the center where capacity remains; no lone boundary sample.
    for before,center,after in temporal:add_group([before,center] if center>before else [0,after])
    for before,center,after in temporal:add_group([after])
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

def choose_review(first,second,new_ids):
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
