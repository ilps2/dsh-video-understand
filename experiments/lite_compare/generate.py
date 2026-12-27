#!/usr/bin/env python3
"""DynamicVideoBench v0.1 — deterministic procedural diagnostic video generator.

50 clips, 25 controlled A/B pairs, 100 bilingual questions.
No network calls, external media, paid model calls or music.
Requires Python 3.10+, Pillow, ffmpeg + ffprobe + flite filter for speech samples.
"""
from __future__ import annotations
import argparse
import array
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import random
import secrets
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont, ImageStat

VERSION = "0.1.0"
W, H, FPS = 960, 540, 20
BG = (18, 25, 39)
PANEL = (28, 39, 55)
GRID = (48, 62, 77)
INK = (235, 244, 249)
COLORS = {
    "red": (236, 66, 71), "blue": (49, 133, 237),
    "green": (34, 181, 100), "yellow": (247, 211, 65),
    "purple": (162, 92, 223), "orange": (247, 146, 54),
    "cyan": (35, 203, 218), "pink": (238, 118, 177),
}
ZH = {"red":"红色","blue":"蓝色","green":"绿色","yellow":"黄色","purple":"紫色",
      "orange":"橙色","cyan":"青色","pink":"粉色","circle":"圆形","square":"正方形",
      "triangle":"三角形","diamond":"菱形","star":"星形","left":"左","right":"右",
      "A":"A","B":"B"}
FAMILIES = {"flash":"瞬时物体","count_track":"计数与遮挡追踪","sequence":"时序及状态变化",
            "ocr":"精细文字","av_conflict":"音画冲突","long_retrieval":"长视频关键信息"}
FONT_CANDIDATES = [os.environ.get("DVB_FONT", ""),
                   str(Path(__file__).resolve().parent/"assets"/"DejaVuSans-Bold.ttf"),
                   "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                   "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                   "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                   "C:/Windows/Fonts/arialbd.ttf"]

@lru_cache(None)
def font(size):
    for p in FONT_CANDIDATES:
        if p and Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)

def rng_for(seed, name):
    return random.Random(int.from_bytes(hashlib.sha256(f"{VERSION}:{seed}:{name}".encode()).digest(), "big"))

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def round_s(n):
    return round(n/FPS, 3)

def ev(start, end, detail):
    return {"start_frame":start,"end_frame_exclusive":end,"start_s":round_s(start),
            "end_s_exclusive":round_s(end),"description":detail}

def categorical(v):
    return {"type":"choice" if v in COLORS or v in ("left","right","A","B") else "exact",
            "canonical":v,"aliases":list(dict.fromkeys([v, ZH.get(v,v)]))}

def numeric(value, tol=0):
    return {"type":"number","canonical":value,"absolute_tolerance":tol}

def qa(qid, en, zh, ans, evidence, modality="visual", primary=False):
    return {"qid":qid,"question_en":en,"question_zh":zh,"answer":ans,"evidence":evidence,
            "modality":modality,"primary":primary}

def code(r, n=5):
    return "".join(r.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(n))

def distinct_codes(r,n=5):
    a=code(r,n)
    i=r.randrange(n)
    opts=[x for x in "ABCDEFGHJKLMNPQRSTUVWXYZ23456789" if x!=a[i]]
    return a, a[:i]+r.choice(opts)+a[i+1:]

def spec_pairs(seed):
    specs=[]
    families=[("flash",4),("count_track",4),("sequence",4),("ocr",4),("av_conflict",4),("long_retrieval",5)]
    for family,n in families:
      for j in range(n):
        pid=f"P{len(specs)//2+1:02d}"
        r=rng_for(seed,pid)
        p={"family":family,"pair_id":pid,"difficulty":["easy","medium","hard","medium","hard"][j],
           "duration":14,"resolution":[W,H],"fps":FPS,"background":r.choice(["grid","dots","plain"]),
           "audio":False}
        c1,c2=r.sample(list(COLORS),2)
        variant_order=[0,1]; r.shuffle(variant_order)
        if family=="flash":
            start=r.randint(75,220)
            duration_frames=[20,12,8,10][j]  # 1.0/0.6/0.4/0.5s
            xy=r.choice([(280,218),(480,218),(680,218)])
            shape=r.choice(["triangle","diamond","square","star"])
            p.update(start=start,span=duration_frames,xy=list(xy),shape=shape,target_colors=[c1,c2],
                     distractor=r.choice([c for c in COLORS if c not in (c1,c2)]),radius=[43,38,30,36][j])
            for k in variant_order:
                q=[qa("q1",f"What color is the briefly appearing {shape} inside the outlined target area?",
                      f"目标区域里短暂出现的{ZH[shape]}是什么颜色？",categorical([c1,c2][k]),
                      [ev(start,start+duration_frames,"brief target visible")],primary=True),
                   qa("q2", "At what time in seconds does that object first appear? Answer to one decimal place.",
                      "该物体第一次出现是第几秒？保留一位小数。",numeric(round_s(start),.2),
                      [ev(start,start+1,"first visible frame")])]
                specs.append(dict(p,variant=k,questions=q))
        elif family=="count_track" and j<2:
            p.update(duration=16,subtype="count",target_colors=[c1,c2],
                     crossing_starts=[40,100,160,220],crossing_span=44,
                     counts=[1+j,2+j])
            for k in variant_order:
                count=p["counts"][k]
                # Same four identical-speed paths, only one disk changes its color.
                perm=random.Random(rng_for(seed,pid+"-count").getrandbits(64))
                idx=list(range(4));perm.shuffle(idx)
                selected=set(idx[:count])
                cs=[c1 if i in selected else c2 for i in range(4)]
                crossings=[ev(st+22,st+24,f"disk {i+1} crosses center line")
                           for i,st in enumerate(p["crossing_starts"])]
                q=[qa("q1",f"How many {c1} disks cross the vertical line from left to right?",
                      f"有几个{ZH[c1]}圆盘从左向右穿过竖线？",numeric(count),
                      [crossings[i] for i in range(4) if i in selected],primary=True),
                   qa("q2","How many disks of both colors cross the line in total?",
                      "两种颜色的圆盘总共几次穿过竖线？",numeric(4),crossings)]
                specs.append(dict(p,variant=k,disk_colors=cs,questions=q))
        elif family=="count_track":
            p.update(duration=16,subtype="occlusion",target_colors=[c1,c2],start=40,
                     span=170,occluder_width=[0,0,210,260][j])
            # one disk travels left->right behind barrier; other moves only on left, different level
            for k in variant_order:
                moving=[c1,c2][k]; distract=[c2,c1][k]
                enter=40+round((480-p["occluder_width"]/2-75-170)/(790-170)*170)
                emerge=40+round((480+p["occluder_width"]/2+25-170)/(790-170)*170)
                q=[qa("q1","Which color disk emerges on the right after passing behind the gray barrier?",
                      "从灰色遮挡物后方穿出到右侧的是哪个颜色的圆盘？",categorical(moving),
                      [ev(emerge,emerge+20,"moving disk identified on far side")],primary=True),
                   qa("q2","In which direction does that disk travel, left or right?",
                      "这个圆盘向左还是向右移动？",categorical("right"),
                      [ev(40,enter,"approach"),ev(emerge,210,"emerge and continue right")])]
                specs.append(dict(p,variant=k,moving=moving,distractor=distract,questions=q))
        elif family=="sequence" and j<2:
            p.update(duration=15,subtype="order",first=r.randint(40,70),second=r.randint(150,185),
                     span=45,labels=list(r.sample(["K","M","R","T","X","Z"],2)),target_colors=[c1,c2])
            for k in variant_order:
                order=[0,1] if k==0 else [1,0]
                e1=ev(p["first"],p["first"]+p["span"],"first symbol")
                e2=ev(p["second"],p["second"]+p["span"],"second symbol")
                q=[qa("q1","Which symbol appears first in the central panel?",
                      "中央面板最先出现哪个字母？",categorical(p["labels"][order[0]]),[e1,e2],primary=True),
                   qa("q2","Which symbol appears last in the central panel?",
                      "中央面板最后出现哪个字母？",categorical(p["labels"][order[1]]),[e1,e2])]
                specs.append(dict(p,variant=k,order=order,questions=q))
        elif family=="sequence":
            p.update(duration=15,subtype="switches",first=55+10*j,second=150+8*j,
                     lamp_delay=6,span=25,target_colors=[c1,c2])
            for k in variant_order:
                order=[0,1] if k==0 else [1,0]
                lamp=p["second"]+p["lamp_delay"]
                q=[qa("q1","Which labeled switch, A or B, activates immediately before the lamp turns on?",
                      "灯点亮之前紧接着启动的是 A 还是 B 开关？",categorical(["A","B"][order[1]]),
                      [ev(p["second"],p["second"]+p["span"],"second switch activated"),ev(lamp,lamp+25,"lamp lights")],primary=True),
                   qa("q2","When does the lamp first light up, in seconds? Answer to one decimal place.",
                      "灯第一次亮起是第几秒？保留一位小数。",numeric(round_s(lamp),.2),[ev(lamp,lamp+1,"lamp on")])]
                specs.append(dict(p,variant=k,order=order,questions=q))
        elif family=="ocr":
            target=distinct_codes(r,5)
            decoy=code(r,5)
            while decoy in target:decoy=code(r,5)
            st=r.randint(65,145)
            p.update(duration=14,start=st,span=[52,40,32,40][j],font_size=[30,24,18,22][j],
                     target_codes=list(target),decoy=decoy,big_code=code(r,7))
            for k in variant_order:
                q=[qa("q1","Read the exact five-character code in the small panel labeled AUX at the bottom right.",
                      "请准确读出右下角 AUX 小面板中的五位代码。",categorical(target[k]),
                      [ev(st,st+p["span"],"AUX target code is visible")],primary=True),
                   qa("q2","Read the code in the small panel labeled REF at the bottom left.",
                      "请读出左下角 REF 小面板中的代码。",categorical(decoy),
                      [ev(0,p["duration"]*FPS,"REF panel visible")])]
                specs.append(dict(p,variant=k,target_code=target[k],questions=q))
        elif family=="av_conflict":
            a,b=r.sample([c for c in COLORS if c not in ("cyan","pink")],2)
            p.update(duration=14,audio=True,visual_start=35,visual_span=125,audio_start=45,
                     target_colors=[a,b],voice="slt")
            for k in variant_order:
                visual=[a,b][k]; spoken=[b,a][k]
                q=[qa("q1","What color is the large disk actually shown on screen, ignoring the narration?",
                      "忽略旁白，屏幕上实际显示的大圆盘是什么颜色？",categorical(visual),
                      [ev(35,160,"visual disk")],primary=True),
                   qa("q2","Which color does the narrator say, regardless of the disk on screen?",
                      "不管画面颜色，旁白说的是什么颜色？",categorical(spoken),
                      [ev(45,45+100,"synthetic speech cue; end conservatively bounded")],modality="audio")]
                specs.append(dict(p,variant=k,visual=visual,spoken=spoken,
                                  speech=f"The spoken color is {spoken}.",questions=q))
        elif family=="long_retrieval":
            dur=[45,60,75,90,105][j]
            events=[]
            # 8 distractor cards plus one target. One target appears during 65%-85% of clip.
            chosen_slot=6+r.randrange(2)
            times=[round((i+0.5)*dur/9*FPS) for i in range(9)]
            labels=["ALPHA","BRAVO","CHARLIE","DELTA","ECHO","FOXTROT","HOTEL","INDIA"]
            r.shuffle(labels)
            lab_i=0
            for i,st in enumerate(times):
                label="TARGET" if i==chosen_slot else labels[lab_i]
                if label!="TARGET":lab_i+=1
                events.append({"start":st,"end":st+[35,45,30,40,35][j],"label":label,"code":code(r,5)})
            target_codes=distinct_codes(r,5)
            p.update(duration=dur,events=events,target_slot=chosen_slot,target_codes=list(target_codes))
            for k in variant_order:
                ec=[dict(e) for e in events];ec[chosen_slot]["code"]=target_codes[k]
                e=ec[chosen_slot]
                q=[qa("q1","What exact code is shown on the card labeled TARGET?",
                      "带有 TARGET 标签的卡片显示的准确代码是什么？",categorical(target_codes[k]),
                      [ev(e["start"],e["end"],"target card")],primary=True),
                   qa("q2","At what second does the TARGET card first appear? Answer to one decimal place.",
                      "TARGET 卡片第一次出现是第几秒？保留一位小数。",numeric(round_s(e["start"]),.5),
                      [ev(e["start"],e["start"]+1,"first target frame")])]
                specs.append(dict(p,variant=k,events=ec,questions=q))
    # Public IDs randomized independently from pair and answer labels.
    rng_for(seed,"public-file-order").shuffle(specs)
    for i,s in enumerate(specs,1):
        s["id"]=f"DVB{i:03d}"
        s["video"]=f"videos/{s['id']}.mp4"
    return specs

def style(s):
    im=Image.new("RGB",(W,H),BG);d=ImageDraw.Draw(im)
    if s["background"]=="grid":
        for x in range(0,W,48):d.line((x,0,x,H),fill=(28,39,53),width=1)
        for y in range(0,H,48):d.line((0,y,W,y),fill=(28,39,53),width=1)
    elif s["background"]=="dots":
        for x in range(24,W,48):
            for y in range(24,H,48):d.ellipse((x-2,y-2,x+2,y+2),fill=(43,58,73))
    return im,d

def panel(d,box,fill=PANEL,outline=GRID,width=2):
    d.rounded_rectangle(box,radius=16,fill=fill,outline=outline,width=width)

def center(d,xy,string,size,color=INK):
    d.text(xy,string,font=font(size),fill=color,anchor="mm",stroke_width=0)

def shape(d,x,y,r,typ,col):
    fill=COLORS[col] if isinstance(col,str) else col
    if typ=="circle":d.ellipse((x-r,y-r,x+r,y+r),fill=fill)
    elif typ=="square":d.rectangle((x-r,y-r,x+r,y+r),fill=fill)
    elif typ=="triangle":d.polygon([(x,y-r),(x+r,y+r),(x-r,y+r)],fill=fill)
    elif typ=="diamond":d.polygon([(x,y-r),(x+r,y),(x,y+r),(x-r,y)],fill=fill)
    else:
        pts=[]
        for k in range(10):
            a=-math.pi/2+k*math.pi/5; rr=r if k%2==0 else r*.45
            pts.append((x+rr*math.cos(a),y+rr*math.sin(a)))
        d.polygon(pts,fill=fill)

def lit(d,x,y,active,col,label):
    panel(d,(x-90,y-80,x+90,y+80),fill=(39,48,64))
    shape(d,x,y-8,44,"circle",col if active else (68,79,92))
    center(d,(x,y+59),label,26)

def frame_state(s,n):
    """Static frames are memoizable; dynamic frames draw by frame index."""
    fam=s["family"]
    if fam=="flash":return int(s["start"]<=n<s["start"]+s["span"])
    if fam=="count_track":return n
    if fam=="sequence":
        if s["subtype"]=="order":
            return 1 if s["first"]<=n<s["first"]+s["span"] else 2 if s["second"]<=n<s["second"]+s["span"] else 0
        return (int(s["first"]<=n<s["first"]+s["span"]),int(s["second"]<=n<s["second"]+s["span"]),int(n>=s["second"]+s["lamp_delay"]))
    if fam=="ocr":return int(s["start"]<=n<s["start"]+s["span"])
    if fam=="av_conflict":return int(s["visual_start"]<=n<s["visual_start"]+s["visual_span"])
    if fam=="long_retrieval":
        return next((i for i,e in enumerate(s["events"]) if e["start"]<=n<e["end"]),-1)

def draw_frame(s,state):
    im,d=style(s);fam=s["family"]
    if fam=="flash":
        x,y=s["xy"];panel(d,(x-110,y-95,x+110,y+95),fill=(30,43,58),outline=(127,153,174),width=3)
        center(d,(x,y-116),"TARGET AREA",20)
        for dx,dy,typ in [(158,420,"circle"),(480,420,"square"),(802,420,"diamond")]:
            shape(d,dx,dy,28,typ,s["distractor"])
        if state:shape(d,x,y,s["radius"],s["shape"],s["target_colors"][s["variant"]])
    elif fam=="count_track":
        panel(d,(70,100,890,440))
        if s["subtype"]=="count":
            d.line((480,128,480,420),fill=(192,210,216),width=4)
            center(d,(480,108),"GATE",22)
            for i,st in enumerate(s["crossing_starts"]):
                if st<=state<st+s["crossing_span"]:
                    p=(state-st)/s["crossing_span"];x=150+660*p
                    shape(d,x,270,35,"circle",s["disk_colors"][i])
        else:
            t=state;st=s["start"];en=st+s["span"]
            if st<=t<=en:
                x=170+620*(t-st)/s["span"]
                shape(d,x,230,27,"circle",s["moving"])
            if 70<=t<140:
                x=290-105*(t-70)/70
                shape(d,x,350,27,"circle",s["distractor"])
            left=480-s["occluder_width"]/2
            d.rounded_rectangle((left,135,left+s["occluder_width"],315),radius=8,fill=(120,131,146))
            center(d,(480,225),"BARRIER",23,(34,44,53))
    elif fam=="sequence":
        if s["subtype"]=="order":
            panel(d,(220,112,740,428))
            if state:
                idx=s["order"][state-1];color=s["target_colors"][idx]
                panel(d,(310,155,650,385),fill=COLORS[color])
                center(d,(480,270),s["labels"][idx],140,(16,20,28))
        else:
            a,b,lamp=state;on=[False,False]
            on[s["order"][0]]=bool(a);on[s["order"][1]]=bool(b)
            for i in range(2):
                x=280+400*i
                d.line((x,290,x,365,480,365,480,205),fill=(91,111,126),width=4)
                lit(d,x,250,on[i],s["target_colors"][i],["A","B"][i])
            shape(d,480,122,46,"circle","yellow" if lamp else (64,74,86))
            center(d,(480,62),"LAMP",20)
    elif fam=="ocr":
        panel(d,(105,65,855,360))
        center(d,(480,105),"DISPLAY",26)
        center(d,(480,217),s["big_code"],90)
        for x,label,text in [(100,"REF",s["decoy"]),(635,"AUX",s["target_code"] if state else "")]:
            panel(d,(x,375,x+230,490))
            center(d,(x+115,401),label,20,(161,179,194))
            if text:center(d,(x+115,449),text,s["font_size"],INK)
    elif fam=="av_conflict":
        panel(d,(205,90,755,450))
        if state:shape(d,480,270,113,"circle",s["visual"])
    elif fam=="long_retrieval":
        # Static neutral card between short data-bearing events.
        panel(d,(225,110,735,430))
        if state>=0:
            e=s["events"][state]
            center(d,(480,174),e["label"],44,(152,183,210))
            center(d,(480,300),e["code"],90)
        else:
            center(d,(480,270),"+",50,(92,109,127))
    return im

def runs(s):
    n_total=s["duration"]*FPS
    prev=frame_state(s,0);start=0
    for n in range(1,n_total):
        st=frame_state(s,n)
        if st!=prev:
            yield start,n,prev;start=n;prev=st
    yield start,n_total,prev

def render(s,root):
    out=root/s["video"];out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix(".tmp.mp4")
    cmd=["ffmpeg","-y","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","pipe:0"]
    if s["audio"]:
        delay=round(s["audio_start"]*1000/FPS)
        # Original scripted speech only, no music. ffmpeg flite generated locally.
        cmd+=["-f","lavfi","-i",f"flite=text='{s['speech']}':voice={s['voice']}",
              "-af",f"adelay={delay}:all=1,apad","-map","0:v","-map","1:a","-c:a","aac","-b:a","64k"]
    else:cmd+=["-an"]
    cmd+=["-t",str(s["duration"]),"-c:v","libx264","-preset","ultrafast","-crf","24","-threads","2",
          "-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    # Store stderr to avoid pipe deadlocks while streaming frames.
    with tempfile.TemporaryFile() as stderr:
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=stderr)
        try:
            for a,b,state in runs(s):
                pixels=draw_frame(s,state).tobytes()
                count=b-a
                # Chunk repeated static frames; avoid unbounded allocation.
                while count:
                    batch=min(count,4);proc.stdin.write(pixels*batch);count-=batch
            proc.stdin.close();code_=proc.wait()
        except BaseException:
            proc.kill();proc.wait();raise
        if code_:
            stderr.seek(0);raise RuntimeError(f"ffmpeg {s['id']} failed: {stderr.read().decode(errors='replace')[-1000:]}")
    os.replace(tmp,out)
    return out

def ffprobe(path):
    p=subprocess.run(["ffprobe","-v","error","-show_entries","format=duration:stream=codec_type,width,height,nb_frames,r_frame_rate,codec_name",
                      "-of","json",str(path)],check=True,capture_output=True,text=True)
    return json.loads(p.stdout)

def decode_frame(path,sec):
    p=subprocess.run(["ffmpeg","-v","error","-ss",f"{sec:.5f}","-i",str(path),"-frames:v","1","-f","rawvideo","-pix_fmt","rgb24","pipe:1"],
                     check=True,capture_output=True)
    if len(p.stdout)!=W*H*3:raise ValueError(f"no decoded frame at {sec}s")
    return Image.frombytes("RGB",(W,H),p.stdout)

def verify(s,path):
    info=ffprobe(path);streams=info["streams"];v=next(x for x in streams if x["codec_type"]=="video")
    assert (v["width"],v["height"])==(W,H) and v["codec_name"]=="h264"
    assert int(v["nb_frames"])==s["duration"]*FPS
    assert abs(float(info["format"]["duration"])-s["duration"])<.1
    assert any(x["codec_type"]=="audio" for x in streams)==s["audio"]
    # Verify decoded target evidence frames match intended render; compare full-image RMSE as a
    # compression sanity check, plus a local pixel patch where the target has known color.
    frames=set()
    for q in s["questions"]:
        for e in q["evidence"]:
            if q["modality"]!="audio":
                frames.add((e["start_frame"]+e["end_frame_exclusive"]-1)//2)
    # Transient boundaries checked before/on/last/after; long target similarly.
    for st in ([s["start"]] if s["family"] in ("flash","ocr") else []):
        span=s["span"];frames.update([st-1,st,st+span-1,st+span])
    frames=sorted(x for x in frames if 0<=x<s["duration"]*FPS)
    errors=[]
    from PIL import ImageChops
    for n in frames:
        actual=decode_frame(path,n/FPS)
        ref=draw_frame(s,frame_state(s,n))
        rmse=max(ImageStat.Stat(ImageChops.difference(actual,ref)).rms)
        if rmse>13:raise AssertionError(f"{s['id']} decoded frame {n} RMSE {rmse:.1f}")
        # For small text / transient target, full image average alone may miss a local mismatch.
        if s["family"]=="flash":
            x,y=s["xy"];box=(x-45,y-45,x+46,y+46)
            if max(ImageStat.Stat(ImageChops.difference(actual.crop(box),ref.crop(box))).rms)>35:
                raise AssertionError("transient target mismatch")
        if s["family"]=="ocr":
            box=(635,375,865,490)
            if max(ImageStat.Stat(ImageChops.difference(actual.crop(box),ref.crop(box))).rms)>32:
                raise AssertionError("OCR panel mismatch")
        errors.append(round(rmse,3))
    audio_check=verify_audio(s,path) if s["audio"] else None
    return {"id":s["id"],"duration_s":float(info["format"]["duration"]),"frames":int(v["nb_frames"]),
            "audio":s["audio"],"decoded_evidence_frames":len(frames),"max_decoded_rmse":max(errors,default=0),
            "sha256":sha(path),"bytes":path.stat().st_size,"audio_verification":audio_check}

@lru_cache(None)
def speech_pcm(text,voice):
    raw=subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i",f"flite=text='{text}':voice={voice}",
                        "-ar","16000","-ac","1","-f","s16le","pipe:1"],check=True,capture_output=True).stdout
    vals=array.array("h");vals.frombytes(raw)
    if sys.byteorder!="little":vals.byteswap()
    return vals

def finalize_audio_specs(specs):
    for s in specs:
        if s["audio"]:
            expected=speech_pcm(s["speech"],s["voice"])
            speech_frames=math.ceil(len(expected)/16000*FPS)
            s["audio_end"]=s["audio_start"]+speech_frames
            assert s["audio_end"] < s["visual_start"]+s["visual_span"],"speech must overlap visual event"
            s["questions"][1]["evidence"]=[ev(s["audio_start"],s["audio_end"],"rendered original TTS phrase")]

def verify_audio(s,path):
    raw=subprocess.run(["ffmpeg","-v","error","-i",str(path),"-vn","-ac","1","-ar","16000","-f","s16le","pipe:1"],
                       check=True,capture_output=True).stdout
    observed=array.array("h");observed.frombytes(raw)
    if sys.byteorder!="little":observed.byteswap()
    source=speech_pcm(s["speech"],s["voice"])
    src=source[::8]
    energy=sum(x*x for x in src)
    start=round(s["audio_start"]/FPS*16000)
    # Search a few AAC encoder-delay samples; no language model or paid call required.
    peak=0.0;lag=0
    for offset in range(-640,641,8):
        a=start+offset
        o=observed[a:a+len(source):8]
        if len(o)!=len(src):continue
        denom=math.sqrt(energy*sum(x*x for x in o))
        corr=sum(x*y for x,y in zip(src,o))/denom if denom else 0.0
        if corr>peak:peak,lag=corr,offset
    if peak<.85:raise AssertionError(f"Audio rendered waveform mismatch {s['id']}: {peak:.3f}")
    return {"source_waveform_correlation":round(peak,5),"offset_ms":round(lag/16,2),
            "speech_start_s":round_s(s["audio_start"]),"speech_end_s_exclusive":round_s(s["audio_end"])}

def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def write_jsonl(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("".join(json.dumps(x,ensure_ascii=False,separators=(",",":"))+"\n" for x in rows),encoding="utf-8")

def public_rows(specs):
    for s in specs:
        for q in s["questions"]:
            yield {"video_id":s["id"],"video":s["video"],"question_id":s["id"]+"-"+q["qid"],
                   "question_en":q["question_en"],"question_zh":q["question_zh"],"modality":q["modality"]}
def gold_rows(specs):
    for s in specs:
        for q in s["questions"]:
            yield {"video_id":s["id"],"question_id":s["id"]+"-"+q["qid"],"family":s["family"],
                   "difficulty":s["difficulty"],"pair_id":s["pair_id"],"primary":q["primary"],
                   "answer":q["answer"],"evidence":q["evidence"],"modality":q["modality"]}

def validate_pairs(specs):
    pairs=defaultdict(list)
    for s in specs:pairs[s["pair_id"]].append(s)
    assert len(pairs)==25 and all(len(v)==2 for v in pairs.values())
    for v in pairs.values():
        a,b=v
        assert a["family"]==b["family"] and a["difficulty"]==b["difficulty"] and a["duration"]==b["duration"]
        assert a["questions"][0]["question_en"]==b["questions"][0]["question_en"]
        assert a["questions"][0]["answer"]["canonical"]!=b["questions"][0]["answer"]["canonical"]
    assert len(specs)==50 and sum(len(x["questions"]) for x in specs)==100
    return {k:[a["id"] for a in v] for k,v in pairs.items()}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",help="Use identical seed for reproducibility; omit for fresh secret seed")
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--preview",action="store_true",help="Render one example per family for development")
    parser.add_argument("--skip-verify",action="store_true",help="Skip decoded evidence verification (not recommended)")
    args=parser.parse_args()
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):parser.error("ffmpeg and ffprobe are required")
    if not 1<=args.workers<=8:parser.error("workers must be 1..8")
    seed=args.seed or secrets.token_hex(16)
    specs=spec_pairs(seed);pairs=validate_pairs(specs)
    finalize_audio_specs(specs)
    if args.preview:
        specs=[next(s for s in specs if s["family"]==f) for f in FAMILIES]
    root=args.out.resolve();root.mkdir(parents=True,exist_ok=True)
    # Private specifications are stored separately; do not pass to models.
    write_json(root/"private"/"generation.json",{"version":VERSION,"seed":seed,"specs":specs})
    write_jsonl(root/"questions.jsonl",public_rows(specs))
    write_jsonl(root/"private"/"answers.jsonl",gold_rows(specs))
    write_json(root/"private"/"pairs.json",pairs if not args.preview else {})
    def work(s):
        path=render(s,root)
        result=verify(s,path) if not args.skip_verify else {"id":s["id"],"sha256":sha(path),"bytes":path.stat().st_size}
        print(f"OK {s['id']} {s['family']} {s['duration']}s",flush=True)
        return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as exe:
        checks=list(exe.map(work,specs))
    by_id={x["id"]:x for x in checks}
    manifest=[{"id":s["id"],"video":s["video"],"resolution":s["resolution"],"fps":FPS,
               "duration_s":s["duration"],"has_audio":s["audio"],"sha256":by_id[s["id"]]["sha256"]} for s in specs]
    write_json(root/"manifest.json",{"version":VERSION,"videos":manifest,"count":len(specs)})
    write_json(root/"verification.json",{"checks":checks,"decoded_verification":not args.skip_verify,
               "families":dict(Counter(s["family"] for s in specs)),"questions":sum(len(s["questions"]) for s in specs),
               "duration_total_s":sum(s["duration"] for s in specs)})
    print("Complete:",len(specs),"clips",sum(len(s["questions"]) for s in specs),"questions",flush=True)
if __name__=="__main__":main()
