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
    time_request=bool(re.search(r"\b(?:at\s+what\s+(?:time|second|timestamp)|what\s+(?:time|second|timestamp)\s+(?:did|does|was|is)|when\s+(?:did|does|was|is|do|will))\b",q))
    time_request |= any(w in q for w in ("什么时候","何时","第几秒","哪一秒","几秒时","什么时间","出现时间","消失时间"))
    if time_request:
        return "offset" if any(w in q for w in ("disappear","stop","end","turn off","last appear","消失","结束","熄灭","停止")) else "onset"
    if any(w in q for w in ("how many","count","多少","几个","几次","计数")):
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
