"""Experimental visual atlas: original ROI pixels + sampled time-state counts.
No semantic detection, no ground truth, no API, no neural models.
Pillow is only used for layout/JPEG encoding; FFmpeg and NumPy perform scanning."""
from __future__ import annotations
import argparse, json, math, subprocess, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .event_index import track_fragments, line_candidates
W,H=384,216
RATE=6
MAX_FRAMES=720
MAX_STATES=12
FONT="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
def font(n):
    for path in (FONT,"DejaVuSans.ttf","Arial.ttf","arial.ttf"):
        try:return ImageFont.truetype(path,n)
        except OSError:pass
    return ImageFont.load_default(size=n)
def decode(p,d):
    fps=min(RATE,MAX_FRAMES/max(d,1))
    cmd=["ffmpeg","-v","error","-i",str(p),"-an","-sn","-vf",f"fps={fps:.9f},scale={W}:{H}:flags=area,format=rgb24","-frames:v",str(MAX_FRAMES),"-threads","1","-f","rawvideo","pipe:1"]
    raw=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=45,check=True).stdout
    count=len(raw)//(W*H*3)
    if not count:raise ValueError("empty video")
    return np.frombuffer(raw,dtype=np.uint8).reshape(count,H,W,3),fps
def intervals(indices,rate):
    if not indices:return []
    out=[];s=e=indices[0]
    for i in indices[1:]:
        if i==e+1:e=i
        else:out.append((s/rate,e/rate));s=e=i
    out.append((s/rate,e/rate))
    return out
def paste_fit(canvas,img,box):
    x,y,w,h=box;img=img.copy();scale=min(w/img.width,h/img.height);img=img.resize((max(1,round(img.width*scale)),max(1,round(img.height*scale))),Image.Resampling.LANCZOS);canvas.paste(img,(x+(w-img.width)//2,y+(h-img.height)//2))
def smooth_box(a):
    # 8x8 tiles at 128x72; avoid classifying single codec artifacts as objects.
    z=a.reshape(9,8,16,8).mean(axis=(1,3))
    ys,xs=np.where(z>9)
    if not len(xs): return None
    bx=(max(0,(xs.min()-1)*24),max(0,(ys.min()-1)*24),min(W,(xs.max()+2)*24),min(H,(ys.max()+2)*24))
    # preserve whole view for global changes
    if (bx[2]-bx[0])*(bx[3]-bx[1])>W*H*.72:return (0,0,W,H)
    return tuple(int(v) for v in bx)
def boundary_hypotheses(frame, tracks):
    """Thin contrasting stationary vertical/horizontal lines, not semantically identified gates.
    Only return candidates having observed motion-fragment crossings; no final counts.
    """
    f=frame.astype(np.int16);candidates=[]
    for axis,arr in (("x",f),("y",f.transpose(1,0,2))):
        width=arr.shape[1]
        contrast=np.minimum(np.max(np.abs(arr[:,2:-2]-arr[:,:-4]),axis=-1),
                            np.max(np.abs(arr[:,2:-2]-arr[:,4:]),axis=-1))
        coverage=(contrast>32).mean(axis=0)
        selected=[]
        for j in np.argsort(coverage)[::-1]:
            x=(int(j)+2+.5)/width
            if coverage[j]<.24:break
            if not .06<x<.94 or any(abs(x-y)<.05 for y in selected):continue
            selected.append(x)
            line={"axis":axis,"position":round(x,4)}
            hits=line_candidates(tracks,line)
            if hits:candidates.append({"line":line,"crossing_hypotheses":hits[:12]})
            if len(selected)>=2:break
    return candidates[:4]

def build(p,d,out,tracking=True,cancelled=lambda:False,temporal_pixels=False):
    start=time.monotonic(); frames,rate=decode(p,d); n=len(frames)
    if cancelled():raise InterruptedError("cancelled")
    low=(frames.reshape(n,72,3,128,3,3).sum(axis=(2,4),dtype=np.uint16)//9).astype(np.uint8)
    # Detect abrupt global changes but do not split merely on small moving regions.
    diff=np.abs(np.diff(low.astype(np.int16),axis=0)).max(axis=-1)
    cuts=[0]
    for i,delta in enumerate(diff,1):
        if i-cuts[-1]>=max(1,round(rate*.5)) and (delta>45).mean()>.57 and delta.mean()>28:cuts.append(i)
    cuts.append(n); scenes=[]; states=[]
    for s,e in zip(cuts,cuts[1:]):
        seg=low[s:e]; median=np.median(seg[::max(1,len(seg)//60)],axis=0).astype(np.int16)
        deltas=np.max(np.abs(seg.astype(np.int16)-median),axis=-1)
        rep=s+int(np.argmin(deltas.mean(axis=(1,2))))
        scenes.append({"start":s,"end":e,"base":rep})
        # Group nearly-identical whole sampled states, then keep actual ROI pixels.
        # Time counts are of sampled visual states, NOT semantic object identities.
        groups=[]
        for j,delta in enumerate(deltas,s):
            if j%24==0 and cancelled():raise InterruptedError("cancelled")
            box=smooth_box(delta)
            if box is None:continue
            # Compare at downsampled spatial locations; a moving target is NOT merged just by color.
            lo=low[j].astype(np.int16); x1,y1,x2,y2=(v//3 for v in box)
            sal=float(np.percentile(delta,98))+.25*float(delta.mean())
            match=None
            for g in reversed(groups[-48:]):
                b=g["box"]
                if max(abs(a-c) for a,c in zip(box,b))>24:continue
                region=np.abs(lo[y1:y2,x1:x2]-low[g["rep"],y1:y2,x1:x2].astype(np.int16)).max(axis=-1)
                if region.mean()<5 and (region>25).mean()<.045:match=g;break
            if match is not None:
                match["indices"].append(j)
                if sal>match["score"]:match.update(rep=j,box=box,score=sal)
            else:groups.append({"rep":j,"indices":[j],"box":box,"score":sal,"scene":len(scenes)-1})
        states.extend(groups)
    # Select actual crop states by salience, temporal diversity, then chronology.
    # Unique states that do not fit are explicitly discarded.
    ranks=sorted(states,key=lambda g:(-g["score"],len(g["indices"]),g["rep"]))
    chosen=[]; buckets=set(); width=max(rate, n/10)
    for g in ranks:
        k=int(g["rep"]/width)
        if k not in buckets:
            chosen.append(g);buckets.add(k)
        if len(chosen)==MAX_STATES:break
    for g in ranks:
        if len(chosen)>=MAX_STATES:break
        if g not in chosen and all(abs(g["rep"]-p["rep"])>=max(1,rate*.25) for p in chosen):chosen.append(g)
    chosen.sort(key=lambda g:g["rep"])
    # Motion fragments are strictly hypotheses. Separate by scene, no cross-cut identity.
    tracks=[];boundaries=[]
    if tracking and len(scenes)<=4 and d<=180:
        for sc in scenes:
            frag=track_fragments(low[sc["start"]:sc["end"]],sc["start"]/rate,rate)
            for tr in frag:tr["id"]=len(tracks)+1;tracks.append(tr)
            if len(scenes)==1:boundaries=boundary_hypotheses(low[sc["base"]],frag)
            if cancelled():raise InterruptedError("cancelled")
    display_scenes=sorted(sorted(scenes,key=lambda sc:-(sc["end"]-sc["start"]))[:3],key=lambda sc:sc["start"])
    canvas=Image.new("RGB",(1536,1104),(16,24,38)); pen=ImageDraw.Draw(canvas)
    pen.text((20,10),f"TIME ATLAS  |  {d:.1f}s  |  {rate:.1f} sample/s  |  {len(scenes)} scene(s)",font=font(29),fill="white")
    pen.text((20,48),"Original image crops, sampled state times; paths are hypotheses, not object IDs.",font=font(20),fill=(180,198,220))
    tw=496; top=88
    # The first scene is displayed with actual unmodified base frame. Second panel overlays motion tracks.
    if len(display_scenes)==1:
        sc=display_scenes[0]; base=Image.fromarray(frames[sc["base"]])
        paste_fit(canvas,base,(20,top,tw,279))
        pen.text((20,top+281),f"BASE sample {sc['base']/rate:.2f}s",font=font(20),fill="white")
        overlay=base.resize((496,279)); op=ImageDraw.Draw(overlay)
        for tr in tracks[:10]:
            pts=tr["p"];rgb=tuple(int(c) for c in tr["rgb"])
            color=tuple(int(c*.6+255*.4) for c in rgb)
            xy=[(round(x*495),round(y*278)) for _,x,y in pts]
            for k in range(len(xy)-1):
                if pts[k+1][0]-pts[k][0]<max(.4,2.2/rate):op.line((xy[k],xy[k+1]),fill=color,width=3)
            for k in (0,len(xy)-1):
                x,y=xy[k];op.ellipse((x-4,y-4,x+4,y+4),fill=color,outline="black",width=1)
                op.text((max(0,min(x+4,405)),max(0,min(y+4,255))),f"{pts[k][0]:.1f}s",font=font(14),fill="white",stroke_width=2,stroke_fill="black")
        canvas.paste(overlay,(520,top));pen.text((520,top+281),"PATHS (approximate motion fragments)",font=font(20),fill="white")
        # Third panel shows track duration and observed sample seconds, not count of people.
        pen.text((1030,top),"OBSERVED TRACK FRAGMENTS",font=font(19),fill="white")
        for k,tr in enumerate(tracks[:9]):
            pts=tr["p"];rgb=tuple(int(c) for c in tr["rgb"])
            y=top+32+k*25;pen.rectangle((1032,y+3,1048,y+18),fill=rgb)
            dx=pts[-1][1]-pts[0][1];dy=pts[-1][2]-pts[0][2]
            direction=("right" if dx>0 else "left") if abs(dx)>=abs(dy) else ("down" if dy>0 else "up")
            pen.text((1058,y),f"{pts[0][0]:.1f}-{pts[-1][0]:.1f}s | {len({int(t) for t,_,_ in pts})} sec | {direction}",font=font(17),fill="white")
    else:
        for k,sc in enumerate(display_scenes):
            x=20+k*500;paste_fit(canvas,Image.fromarray(frames[sc["base"]]),(x,top,tw,279))
            pen.text((x,top+281),f"SCENE {sc['start']/rate:.1f}-{sc['end']/rate:.1f}s | sample {sc['base']/rate:.1f}s",font=font(16),fill="white")
    # Actual crops only; common background rendered only once in static scenes.
    pen.text((20,404),"DISTINCT VISUAL STATES  |  label = sample time, sampled seconds, runs",font=font(22),fill="white")
    for k,g in enumerate(chosen):
        row,col=divmod(k,4);x=20+col*379;y=445+row*215
        box=g["box"];img=Image.fromarray(frames[g["rep"]]).crop(box)
        pen.rectangle((x,y,x+365,y+207),outline=(72,92,112),width=2)
        paste_fit(canvas,img,(x+4,y+4,357,140))
        runs=intervals(g["indices"],rate); secs=len({int(i/rate) for i in g["indices"]})
        pen.text((x+8,y+146),f"{g['rep']/rate:.2f}s | {secs} sampled sec | {len(runs)} run(s)",font=font(16),fill="white")
        span=", ".join(f"{a:.1f}-{b:.1f}" if b>a else f"{a:.1f}" for a,b in runs[:2])+ (f" +{len(runs)-2}" if len(runs)>2 else "")
        pen.text((x+8,y+165),f"observed: {span}s",font=font(15),fill=(220,231,243))
        x1,y1,x2,y2=box
        pen.text((x+8,y+183),f"region {x1/W:.2f},{y1/H:.2f} - {x2/W:.2f},{y2/H:.2f}",font=font(15),fill=(180,198,220))
    canvas.save(out,quality=83,optimize=True)
    # Source timestamps for actual bitmap evidence only, not every deduplicated sighting.
    result={"duration_s":d,"fps":rate,"samples":n,"scenes":len(scenes),"states_total":len(states),"states_displayed":len(chosen),
            "base_times":[sc["base"]/rate for sc in display_scenes],
            "crop_times":[g["rep"]/rate for g in chosen],"state_sample_times":[i/rate for g in chosen for i in g["indices"]],
            "tracks":len(tracks),"bytes":Path(out).stat().st_size,"elapsed_s":time.monotonic()-start,
            "shared_index":{"events":[{"t":round(g["rep"]/rate,3),"score":g["score"],"roi":[g["box"][0]/W,g["box"][1]/H,g["box"][2]/W,g["box"][3]/H],"kind":"localized"} for g in ranks[:160]],
                    "tracks":tracks[:28],"boundary_hypotheses":boundaries,"fps":rate,"samples":n},
            "shown_regions":[{"t":round(g["rep"]/rate,3),"roi":[g["box"][0]/W,g["box"][1]/H,g["box"][2]/W,g["box"][3]/H],
                    "runs_shown":intervals(g["indices"],rate)[:2],
                    "local_state_runs":intervals(g["indices"],rate)} for g in chosen]}

    # Private pixel thumbnails of precisely the displayed samples. Never send
    # these extra images, approximate run endpoints, or the entire scan to an API.
    # Only retain pixels within the crop actually shown to the vision model.
    if temporal_pixels:
        def state(i,box,scene):
            x1,y1,x2,y2=box
            return (tuple(v/z for v,z in zip(box,(W,H,W,H))),
                    low[i,y1//3:y2//3,x1//3:x2//3].copy(),scene)
        result["temporal_base_pixels"]=[state(sc["base"],(0,0,W,H),scenes.index(sc)) for sc in display_scenes]
        result["temporal_crop_pixels"]=[state(g["rep"],g["box"],g["scene"]) for g in chosen]
    return result
