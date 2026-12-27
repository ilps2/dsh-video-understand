"""Fetch public Bilibili visual-only DASH stream for a single authorized benchmark.
Do not download audio, log private URLs, upload video, or bypass access restrictions.
"""
import argparse,json,subprocess,urllib.parse,urllib.request
from pathlib import Path
BVID="BV1oc2jzzEcR"
CID=44830034335
PAGE=f"https://www.bilibili.com/video/{BVID}/"
UA="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
def probe(path):
    return json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration,size:stream=codec_type,width,height","-of","json",str(path)],text=True))
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    url="https://api.bilibili.com/x/player/playurl?"+urllib.parse.urlencode(dict(bvid=BVID,cid=CID,qn=80,fnval=16,fourk=1))
    try:
        req=urllib.request.Request(url,headers={"User-Agent":UA,"Referer":PAGE,"Accept":"application/json"})
        with urllib.request.urlopen(req,timeout=25) as r:x=json.load(r)
    except Exception as e:raise SystemExit(f"Public playback API unavailable ({type(e).__name__}, HTTP {getattr(e,'code','unknown')}); no model calls.")
    if x.get("code")!=0:raise SystemExit(f"Public playback API code {x.get('code')}; no model calls.")
    dash=x.get("data",{}).get("dash",{})
    videos=[v for v in dash.get("video",[]) if v.get("mimeType","video/mp4")=="video/mp4" and int(v.get("height",0))>=360]
    if not videos:raise SystemExit("No public visual-only stream; no model calls.")
    v=max(videos,key=lambda z:(int(z.get("height",0)),z.get("codecs","").startswith("avc"),int(z.get("bandwidth",0))))
    urls=[v.get("baseUrl") or v.get("base_url"),*(v.get("backupUrl") or v.get("backup_url") or [])]
    visual=a.out/"visual.m4s";mp4=a.out/"visual.mp4";errors=[]
    for u in urls:
        if not u or urllib.parse.urlsplit(u).scheme!="https":continue
        try:
            r=subprocess.run(["curl","-L","--fail","--silent","--show-error","--max-time","180","-A",UA,"-e",PAGE,"-o",str(visual),"-w","%{http_code}",u],capture_output=True,text=True,timeout=190)
            if r.returncode!=0:
                errors.append(r.stdout[-3:] or "transport");continue
            data=probe(visual)
            if not data.get("streams") or any(s.get("codec_type")=="audio" for s in data["streams"]):raise ValueError("expected visual-only stream")
            subprocess.run(["ffmpeg","-v","error","-y","-i",str(visual),"-map","0:v:0","-an","-c:v","copy",str(mp4)],check=True,capture_output=True,timeout=120)
            meta=probe(mp4);duration=float(meta["format"]["duration"]);stream=next(s for s in meta["streams"] if s["codec_type"]=="video")
            if abs(duration-651.319728)>2 or stream['width']<640 or stream['height']<360:raise ValueError("unexpected video")
            out={"source":BVID,"cid":CID,"duration":duration,"width":stream["width"],"height":stream["height"],"video_only":True}
            (a.out/"source.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
            visual.unlink(missing_ok=True)
            print("Verified public source:",json.dumps(out));return
        except Exception as e:errors.append(type(e).__name__)
    raise SystemExit("Public visual stream unavailable ("+", ".join(errors)+"); no model calls.")
if __name__=="__main__":main()
