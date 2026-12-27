"""Lightweight video locator and motion-track hypotheses (FFmpeg + NumPy only).

No neural models, OpenCV, network or ground-truth data. Motion fragments and
change regions locate evidence; they are not semantic object identities.
"""
import math
import subprocess
import time
from collections import deque
import numpy as np
from .adaptive_frames import uniform

W,H=128,72
MAX_SAMPLES=4800
SCAN_RATE=6
MAX_SECONDS=45

def _components(mask,frame,max_count=24):
    # Small connected regions on downsampled RGB, 4-connectivity.
    visited=np.zeros(mask.shape,dtype=np.bool_)
    out=[]
    for y,x in np.argwhere(mask):
        y=int(y);x=int(x)
        if visited[y,x]:continue
        visited[y,x]=True
        todo=deque([(y,x)]); pts=[]
        while todo:
            i,j=todo.popleft();pts.append((i,j))
            for n,m in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
                if 0<=n<H and 0<=m<W and mask[n,m] and not visited[n,m]:
                    visited[n,m]=True;todo.append((n,m))
        if not 5<=len(pts)<=W*H*.12:continue
        yy,xx=np.array(pts).T
        width=int(xx.max()-xx.min()+1);height=int(yy.max()-yy.min()+1)
        if min(width,height)<2:continue
        rgb=frame[yy,xx].mean(axis=0)
        out.append({"x":float(xx.mean()/W),"y":float(yy.mean()/H),"bbox":[float(xx.min()/W),float(yy.min()/H),float((xx.max()+1)/W),float((yy.max()+1)/H)],"area":len(pts),"rgb":rgb.tolist()})
    return sorted(out,key=lambda d:-d["area"])[:max_count]

def track_fragments(frames,start,rate):
    if len(frames)<3:return []
    # A static-camera approximation; skip crowded/camera-motion frames.
    sample=frames[np.linspace(0,len(frames)-1,min(65,len(frames))).astype(int)]
    bg=np.median(sample,axis=0).astype(np.int16)
    active=[];finished=[];next_id=1
    stride=max(1,math.ceil(rate/6));gap_limit=1.6
    for i in range(0,len(frames),stride):
        t=start+i/rate;f=frames[i]
        delta=np.max(np.abs(f.astype(np.int16)-bg),axis=-1)
        mask=delta>35
        if mask.mean()>.35:continue
        dets=_components(mask,f);allowed=[]
        for tr in active:
            if t-tr["p"][-1][0]>gap_limit:finished.append(tr)
            else:allowed.append(tr)
        active=allowed
        pairs=[]
        for ti,tr in enumerate(active):
            last=tr["p"][-1];dt=t-last[0]
            vx=vy=0
            if len(tr["p"])>=2:
                prev=tr["p"][-2];elapsed=max(.01,last[0]-prev[0]);vx=(last[1]-prev[1])/elapsed;vy=(last[2]-prev[2])/elapsed
            px=last[1]+vx*dt;py=last[2]+vy*dt
            for di,d in enumerate(dets):
                dist=math.hypot(d["x"]-px,d["y"]-py)
                rgbdist=np.linalg.norm(np.array(d["rgb"])-np.array(tr["rgb"]))/441.7
                ratio=max(d["area"],tr["area"])/max(1,min(d["area"],tr["area"]))
                if dist<=min(.19,.045+.13*dt) and rgbdist<.32 and ratio<=4:
                    pairs.append((dist+rgbdist*.12+.015*abs(math.log(ratio)),ti,di))
        ut=set();ud=set()
        for _,ti,di in sorted(pairs):
            if ti in ut or di in ud:continue
            tr=active[ti];d=dets[di];prev=tr["p"][-1]
            if t-prev[0]>max(.4,2.2*stride/rate):tr["gaps"]+=1
            tr["p"].append([round(t,3),round(d["x"],4),round(d["y"],4)])
            tr["bbox"]=d["bbox"];tr["area"]=d["area"]
            tr["rgb"]=[.7*a+.3*b for a,b in zip(tr["rgb"],d["rgb"])]
            ut.add(ti);ud.add(di)
        for di,d in enumerate(dets):
            if di in ud or len(active)>=48 or next_id>256:continue
            active.append({"id":next_id,"p":[[round(t,3),round(d["x"],4),round(d["y"],4)]],"rgb":d["rgb"],"bbox":d["bbox"],"area":d["area"],"gaps":0});next_id+=1
    finished+=active;out=[]
    for tr in finished:
        p=tr["p"]
        if len(p)<3 or math.hypot(max(x[1] for x in p)-min(x[1] for x in p),max(x[2] for x in p)-min(x[2] for x in p))<.025:continue
        tr["rgb"]=[round(x) for x in tr["rgb"]]
        # Preserve full short tracks and bounded path resolution for long video.
        if len(p)>72:tr["p"]=[p[round(i*(len(p)-1)/71)] for i in range(72)]
        out.append(tr)
    return sorted(out,key=lambda x:(-len(x["p"]),x["id"]))[:28]

def line_candidates(tracks,line):
    """Approximate crossing events, if the image model located a specific line."""
    if not isinstance(line,dict):return []
    axis=line.get("axis");position=line.get("position")
    if axis not in ("x","y") or type(position) not in (int,float) or not math.isfinite(position) or not 0<position<1:return []
    k=1 if axis=="x" else 2;out=[]
    for tr in tracks:
        p=tr["p"];side=0;last=None
        for pt in p:
            curr=1 if pt[k]>position+.012 else -1 if pt[k]<position-.012 else 0
            if not curr:continue
            if side and curr!=side and last:
                dt=pt[0]-last[0]
                # No reliable identity claim across a prolonged gap.
                if 0<dt<=1.6:
                    fraction=(position-last[k])/(pt[k]-last[k])
                    out.append({"track_id":tr["id"],"time_s":round(last[0]+fraction*dt,3),"direction":"increasing" if curr>side else "decreasing","rgb":tr["rgb"],"gap_s":round(dt,3),"uncertain":dt>.5 or tr["gaps"]>0})
            side=curr;last=pt
    return sorted(out,key=lambda e:e["time_s"])[:48]

def _scan_window(video,start,end,tracking=False,rate_override=None,timeout=MAX_SECONDS):
    duration=end-start
    if duration<=0:return {"events":[],"tracks":[],"fps":0,"samples":0}
    rate=min(SCAN_RATE,MAX_SAMPLES/duration) if rate_override is None else rate_override
    cmd=["ffmpeg","-v","error","-ss",str(start),"-i",str(video),"-t",str(duration),"-an","-sn","-vf",
         f"fps={rate:.8f},scale={W}:{H}:flags=area,format=rgb24","-frames:v",str(MAX_SAMPLES),"-threads","1","-f","rawvideo","pipe:1"]
    raw=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=timeout,check=True).stdout
    n=len(raw)//(W*H*3)
    if n<2:return {"events":[],"tracks":[],"fps":rate,"samples":n}
    f=np.frombuffer(raw[:n*W*H*3],dtype=np.uint8).reshape(n,H,W,3)
    # Use 8x8 tiles; local baseline uses temporal block median of tile colors.
    tiles=f.reshape(n,H//8,8,W//8,8,3).mean(axis=(2,4)).astype(np.float32)
    transition=np.abs(np.diff(tiles,axis=0)).mean(axis=-1)
    # Baseline over 4-second neighborhoods to detect short rare states, not just
    # transitions. Overlap adjacent windows to avoid boundary artefacts.
    candidates=[]
    block=max(4,round(rate*4))
    for i in range(0,n,block):
        l=max(0,i-block//2);r=min(n,i+block+block//2)
        baseline=np.median(tiles[l:r],axis=0)
        novel=np.abs(tiles[i:min(n,i+block)]-baseline).mean(axis=-1)
        for j,delta in enumerate(novel,i):
            trans=transition[j-1] if j else np.zeros_like(delta)
            # localized novelty (sustained short object) + local onset, penalize
            # pure whole-screen motion; retain separate scene cuts.
            signal=.7*delta+.3*trans
            y,x=np.unravel_index(signal.argmax(),signal.shape)
            local=float(signal[y,x]);global_mean=float(signal.mean())
            score=max(local-.35*global_mean, float(trans.mean())*.75)
            if score<1.5:continue
            pad=2
            roi=[max(0,(x-pad)/signal.shape[1]),max(0,(y-pad)/signal.shape[0]),
                 min(1,(x+pad+1)/signal.shape[1]),min(1,(y+pad+1)/signal.shape[0])]
            candidates.append({"t":round(start+j/rate,3),"score":round(score,4),"roi":roi,"kind":"localized" if local>global_mean*1.7 else "scene"})
    # Repeated adjacent frames represent one event; keep one representative per
    # 0.33s interval; retain diverse candidates across chunks.
    selected=[];sep=max(.30,1/rate)
    for ev in sorted(candidates,key=lambda e:(-e["score"],e["t"])):
        if all(abs(ev["t"]-p["t"])>=sep for p in selected):
            selected.append(ev)
        if len(selected)>=160:break
    tracks=track_fragments(f,start,rate) if tracking and duration<=180 else []
    return {"events":sorted(selected,key=lambda e:e["t"]),"tracks":tracks,"fps":rate,"samples":n}

def scan_index(video,start,end,tracking=False):
    """Bound memory for long videos; time budget is shared across segments.
    Visit time windows in a coarse-to-fine order, preserving coverage metadata.
    Partial scans are explicit, not equivalent to watching the entire video.
    """
    duration=end-start
    if duration<=180:
        r=_scan_window(video,start,end,tracking)
        return dict(r,windows_scanned=1,windows_total=1,scan_complete=True)
    count=math.ceil(duration/180)
    edges=np.linspace(start,end,count+1)
    rate=min(SCAN_RATE,MAX_SAMPLES/duration)
    # Interleave windows across the timeline until the time cap, not just the start.
    order=[]
    for step in [2**i for i in range(math.ceil(math.log2(count)),-1,-1)]:
        for j in range(0,count,step):
            if j not in order:order.append(j)
    began=time.monotonic();events=[];samples=0;done=0
    for i in order:
        remaining=MAX_SECONDS-(time.monotonic()-began)
        if remaining<1:break
        try:
            part=_scan_window(video,float(edges[i]),float(edges[i+1]),False,rate_override=rate,timeout=min(remaining,20))
        except (OSError,subprocess.SubprocessError):continue
        done+=1;samples+=part["samples"];events.extend(part["events"])
    # Keep a few high-scoring events in each scanned segment, then rank globally.
    ranked=sorted(events,key=lambda e:(-e["score"],e["t"]))
    kept=[];buckets=set()
    for e in ranked:
        k=int((e["t"]-start)/max(1,duration/64))
        if k not in buckets:buckets.add(k);kept.append(e)
    for e in ranked:
        if len(kept)>=160:break
        if e not in kept:kept.append(e)
    return {"events":sorted(kept,key=lambda e:e["t"]),"tracks":[],"fps":rate,"samples":samples,
            "windows_scanned":done,"windows_total":count,"scan_complete":done==count}


def plan_event_frames(start,end,index,limit,existing=(),hints=(),initial=False,tracking=False):
    """Frame plans include event centers and compact brackets; no answer keys."""
    if limit<=0 or end<=start:return []
    seen={round(float(t),1) for t in existing};chosen=[]
    def add(t):
        t=round(float(t),1)
        if start<=t<end and t not in seen and len(chosen)<limit:
            seen.add(t);chosen.append(t)
    events=index.get("events",[])
    if initial:
        base=4 if tracking else 2
        for t in uniform(start,end,min(base,limit)):add(t)
    for t in hints:
        if isinstance(t,(int,float)) and math.isfinite(t):
            for x in ((t-.30,t,t+.30) if not initial and tracking else (t,)):add(x)
    if tracking and not initial and len(chosen)<limit:
        # Reserve at least half of the review for other event candidates. Compact
        # consecutive groups around motion midpoints or gaps make identity
        # comparisons more useful than isolated distant path samples.
        track_cap=min(limit,len(chosen)+max(3,limit//2))
        anchors=[]
        for tr in index.get("tracks",[])[:6]:
            p=tr["p"]
            for a,b in zip(p,p[1:]):
                if b[0]-a[0]>.45:anchors.append((a[0]+b[0])/2)
            anchors.append(p[len(p)//2][0])
        for t in anchors:
            for v in (t-.30,t,t+.30):
                if len(chosen)>=track_cap:break
                add(v)
            if len(chosen)>=track_cap:break
    # Rank novelty in temporal buckets, first spread among windows, then use
    # remaining highest-ranked distinct event centers.
    ranked=sorted(events,key=lambda x:(-x["score"],x["t"]))
    width=max(1.0,(end-start)/max(3,min(12,limit)))
    used=set();diverse=[]
    for e in ranked:
        bucket=int((e["t"]-start)/width)
        if bucket not in used:used.add(bucket);diverse.append(e)
    if not initial:
        ranked=sorted(ranked,key=lambda e:(min((abs(e["t"]-t) for t in seen),default=1)<.28,-e["score"]))
    order=diverse+ranked if initial else ranked+diverse
    for ev in order:
        t=ev["t"]
        if initial:add(t)
        else:
            # Evidence frame first; adjacent observations second, so an odd
            # residual budget still includes the event rather than only prelude.
            add(t);add(t-.30);add(t+.30)
        if len(chosen)>=limit:break
    for t in uniform(start,end,limit*3):add(t)
    return sorted(chosen)

def cached_index(video,start,end,tracking,cache_dir=None):
    """Cache only compact locator/trajectory JSON, never pixels or model weights."""
    import hashlib
    import json
    from pathlib import Path
    import tempfile
    import os
    if not cache_dir:return scan_index(video,start,end,tracking)
    try:
        h=hashlib.sha256()
        with open(video,"rb") as f:
            for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
        identity=json.dumps(["event-index-v3",h.hexdigest(),round(start,3),round(end,3),bool(tracking)])
        root=Path(cache_dir)/"event_index"
        root.mkdir(parents=True,exist_ok=True)
        p=root/(hashlib.sha256(identity.encode()).hexdigest()+".json")
        if p.is_file() and p.stat().st_size<512*1024:
            data=json.loads(p.read_text(encoding="utf-8"))
            if data.get("identity")==identity:
                idx=data["index"]
                if isinstance(idx.get("events"),list) and isinstance(idx.get("tracks"),list):
                    return dict(idx,cache_hit=True)
    except (OSError,ValueError,KeyError,TypeError):
        p=None
    result=scan_index(video,start,end,tracking)
    if p is not None and result.get("scan_complete",True):
        tmp=None
        try:
            payload=json.dumps({"identity":identity,"index":result},separators=(",",":"))
            if len(payload.encode())<512*1024:
                with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=p.parent,delete=False) as f:
                    tmp=f.name;f.write(payload)
                os.replace(tmp,p);tmp=None
        except OSError:pass
        finally:
            if tmp:
                try:os.unlink(tmp)
                except OSError:pass
    return dict(result,cache_hit=False)
