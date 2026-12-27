"""Model-free locator and track hypotheses, no online model or benchmark labels."""
from pathlib import Path
import subprocess
import sys
import math
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine.event_index import W,H,scan_index,cached_index,plan_event_frames,track_fragments,line_candidates

def test_segment_locator_and_cache(tmp_path):
    p=tmp_path/"rare.mp4"
    subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=c=black:s=640x360:r=20:d=24",
                    "-vf","drawbox=x=320:y=100:w=70:h=70:color=white:t=fill:enable='between(t,17.20,17.65)'",
                    "-c:v","libx264","-pix_fmt","yuv420p",str(p)],check=True)
    idx=cached_index(p,0,24,False,tmp_path/"cache")
    assert idx["events"] and not idx["cache_hit"]
    plan=plan_event_frames(0,24,idx,8,initial=True)
    assert len(plan)==8 and any(17.2<=t<=17.65 for t in plan),plan
    again=cached_index(p,0,24,False,tmp_path/"cache")
    assert again["cache_hit"] and idx["events"]==again["events"]
    assert sum(x.stat().st_size for x in (tmp_path/"cache").rglob("*.json"))<512*1024
    more=plan_event_frames(0,24,idx,16,existing=plan,hints=[17.4],tracking=True)
    assert len(more)<=16 and not set(plan)&set(more)

def test_two_crossing_tracks_without_cv2():
    rate=6;frames=np.zeros((30,H,W,3),dtype=np.uint8)
    frames[:,:,:,0:3]=20
    # Static guide; red and blue rectangles cross it in opposite directions.
    frames[:,:,W//2:W//2+1,:]=180
    for i in range(len(frames)):
        xa=12+i*3;xb=105-i*3
        frames[i,14:21,xa:xa+7]=[238,45,52]
        frames[i,45:52,xb:xb+7]=[40,110,230]
    tracks=track_fragments(frames,0,rate)
    crossings=line_candidates(tracks,{"axis":"x","position":.5})
    assert len(crossings)==2,crossings
    assert {x["direction"] for x in crossings}=={"increasing","decreasing"}
    assert all(1.8<x["time_s"]<3.5 for x in crossings)
    assert not line_candidates(tracks,{"axis":"bad","position":.5})
    assert not line_candidates(tracks,{"axis":"x","position":100})

def test_long_scan_segmented_and_partial_explicit(monkeypatch):
    import engine.event_index as e
    calls=[]
    def fake(video,start,end,tracking,rate_override=None,timeout=45):
        calls.append((start,end,rate_override,timeout))
        if start==180:raise subprocess.TimeoutExpired("ffmpeg",timeout)
        return {"events":[{"t":start+1,"score":7.0,"roi":None,"kind":"scene"}],"tracks":[],"fps":rate_override,"samples":int((end-start)*rate_override)}
    monkeypatch.setattr(e,"_scan_window",fake)
    r=e.scan_index("not-a-real-file",0,540,False)
    assert r["windows_total"]==3 and r["windows_scanned"]==2 and not r["scan_complete"]
    assert all(y-x<=180 for x,y,_,_ in calls)
    assert 0<r["samples"]<=e.MAX_SAMPLES
