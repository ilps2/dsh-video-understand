#!/usr/bin/env python3
"""Blind, nested 8/24-frame evaluation; budget guarded. Never send gold or seed."""
import argparse, base64, collections, concurrent.futures, hashlib, json, math, os, statistics, subprocess, sys, tempfile, threading, time, urllib.request, urllib.error
from pathlib import Path
from datetime import datetime, timezone
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from score import read_jsonl, score, ledger
BASE='https://api.deepseek.com/v1'
BUDGET=3.0
MAX_OUT=384
LIMIT_SEARCH=.025
lock=threading.Lock()
spent=0.0
held=0.0
uncertain=0.0
stop=False

def api(path,body=None):
    req=urllib.request.Request(BASE+path,data=None if body is None else json.dumps(body,ensure_ascii=False).encode(),headers={'Authorization':'Bearer '+os.environ['DEEPSEEK_API_KEY'],'Content-Type':'application/json'})
    t=time.monotonic()
    try:
        with urllib.request.urlopen(req,timeout=90) as r: return json.load(r),None,time.monotonic()-t
    except urllib.error.HTTPError as e: return None,f'HTTP {e.code}',time.monotonic()-t
    except Exception as e: return None,type(e).__name__,time.monotonic()-t

def extract(video,v):
    n=round(v['fps']*v['duration_s']); idx=[int((i+.5)*n/24) for i in range(24)]
    assert len(set(idx))==24 and all(0<=i<n for i in idx)
    with tempfile.TemporaryDirectory() as d:
        select='+'.join(f'eq(n\\,{i})' for i in idx)
        subprocess.run(['ffmpeg','-v','error','-threads','1','-i',str(video),'-an','-vf','select='+select,'-fps_mode','passthrough','-q:v','2','-threads','1',str(Path(d)/'%03d.jpg')],check=True,capture_output=True)
        files=sorted(Path(d).glob('*.jpg')); assert len(files)==24,(v['id'],len(files))
        return [(i/v['fps'],base64.b64encode(p.read_bytes()).decode()) for i,p in zip(idx,files)]

def price(usage):
    hit=usage.get('prompt_cache_hit_tokens',0); miss=usage.get('prompt_cache_miss_tokens',usage['prompt_tokens']-hit); out=usage['completion_tokens']; assert hit+miss==usage['prompt_tokens']
    off=(.02*hit+1*miss+4*out)/1e6
    return off,off*2

def item(v,qs,all_frames,k):
    global spent, held, uncertain, stop
    visual=[q for q in qs if q['modality']=='visual']; frames=all_frames if k==24 else all_frames[1::3]
    # Upper bound (image max 1024 tokens; generous text margin). Reserve PEAK cost even on weekend.
    maximum=(len(frames)*1024+2500)*2/1e6+MAX_OUT*8/1e6
    with lock:
        if stop or spent+uncertain+held+maximum+LIMIT_SEARCH>BUDGET:return k,v['id'],[],{'error':'budget_or_auth_stop'}
        held+=maximum
    content=[]
    for sec,b64 in frames:
        content.extend([{'type':'text','text':f'Frame at {sec:.2f} seconds:'},{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+b64,'detail':'high'}}])
    content.append({'type':'text','text':'Answer only from these sampled frames, without web search or external knowledge. Do not assume unobserved events. Return a JSON object with key answers, array of {question_id, answer, status, evidence_s}; status answered or insufficient_evidence. Use exact short English answers or numeric seconds/counts. evidence_s is a list of displayed timestamps. For unknown, answer null. Questions:\n'+json.dumps([{'question_id':q['question_id'],'question':q['question_en']} for q in visual],ensure_ascii=False)})
    body={'model':'deepseek-flash','messages':[{'role':'system','content':'You are a video-frame understanding evaluator. JSON only.'},{'role':'user','content':content}],'thinking':{'type':'disabled'},'response_format':{'type':'json_object'},'max_tokens':MAX_OUT,'temperature':0}
    data,error,elapsed=api('/chat/completions',body)
    rows=[]; info={'request_id':f'{k}-{v["id"]}','video_id':v['id'],'frames':k,'timestamps_s':[seconds for seconds,_ in frames],'elapsed_s':elapsed,'error':error}
    with lock:
        held-=maximum
        if error:
            if error in ('HTTP 401','HTTP 403','HTTP 402'): stop=True
            elif error not in ('HTTP 400','HTTP 422','HTTP 429'):uncertain+=maximum
        else:
            try:
                u=data['usage']; off,peak=price(u); spent+=peak
                info.update(input_tokens=u['prompt_tokens'],output_tokens=u['completion_tokens'],cache_hit_tokens=u.get('prompt_cache_hit_tokens',0),cost_cny=off,cost_cny_peak=peak,model=data.get('model'))
            except Exception:
                uncertain+=maximum; info['error']='missing_usage'
    if data:
        try:
            raw=json.loads(data['choices'][0]['message']['content'])['answers']; by={r['question_id']:r for r in raw if isinstance(r,dict)}
            for q in visual:
                r=by.get(q['question_id'],{}); status=r.get('status','insufficient_evidence'); answer=r.get('answer'); times=r.get('evidence_s',[])
                if status!='answered' or answer is None: status='insufficient_evidence';answer=None
                # Evidence can only cite sampled frame times, not guessed times.
                times=[x for x in times if type(x) in (float,int) and any(abs(x-s)<.051 for s,_ in frames)] if isinstance(times,list) else []
                rows.append({'question_id':q['question_id'],'status':status,'answer':answer,'evidence_s':times})
        except Exception: info['parse_error']=True
    for q in qs:
        if q['modality']=='audio':rows.append({'question_id':q['question_id'],'status':'unsupported','answer':None,'evidence_s':[]})
    return k,v['id'],rows,info

def do_search():
    result=[]
    text_result,err,elapsed=api('/tools/search',{'type':'text_to_image','query':'Eiffel Tower Paris France landmark exterior view','count':5})
    def summarize(d,e,t,typ):
        rs=d.get('results',[]) if d else []
        return {'type':typ,'error':e,'elapsed_s':t,'count':len(rs),'results':[{'title':r.get('title'),'source_url':r.get('url'),'site_name':r.get('site_name'),'image_returned':bool(r.get('image'))} for r in rs[:5]]}
    result.append(summarize(text_result,err,elapsed,'text_to_image'))
    rs=(text_result or {}).get('results',[])
    # Use a public result image (no private user footage) for reverse search.
    url=next((r.get('image',{}).get('url') for r in rs if isinstance(r.get('image'),dict) and str(r['image'].get('url','')).startswith('https://')),None)
    if url:
        d,e,t=api('/tools/search',{'type':'image_to_image','image':{'url':url},'count':5});result.append(summarize(d,e,t,'image_to_image'))
        d,e,t=api('/tools/search',{'type':'image_to_image','image':{'url':url,'region':{'x_min':.15,'y_min':.10,'x_max':.85,'y_max':.90}},'query':'landmark architecture','count':5});result.append(summarize(d,e,t,'region_plus_text'))
    else:result.append({'type':'image_to_image','error':'no_image_url'})
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--dry-run',action='store_true');a=ap.parse_args()
    vs=json.loads((a.dataset/'manifest.json').read_text())['videos']; q=read_jsonl(a.dataset/'questions.jsonl'); qs=collections.defaultdict(list)
    for x in q:qs[x['video_id']].append(x)
    if a.dry_run:
        for v in vs[:3]: assert len(extract(a.dataset/v['video'],v))==24
        print('Dry run passed. No API calls.');return
    a.out.mkdir(parents=True,exist_ok=True)
    if not os.environ.get('DEEPSEEK_API_KEY'):raise SystemExit('Missing benchmark secret; no calls made')
    m,e,_=api('/models');print('Auth/model probe:',e or 'OK',flush=True)
    if e or not any(x.get('id')=='deepseek-flash' for x in m.get('data',[])):raise SystemExit('Flash unavailable; no billed calls made')
    started=time.monotonic(); records={8:[],24:[]}; calls={8:[],24:[]}; fails=[]
    # Process a few clips concurrently, with peak-price budget reservation and no retries.
    def process(v):
        frames=extract(a.dataset/v['video'],v)
        return [item(v,qs[v['id']],frames,k) for k in [8,24]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for done in pool.map(process,vs):
            for k,vid,rows,info in done:
                records[k]+=rows
                if 'request_id' in info:calls[k].append(info)
                if info.get('error') or info.get('parse_error'):fails.append({'video_id':vid,'k':k,'error':info.get('error') or 'parse_error'})
            print('Clip',done[0][1], 'complete; estimated peak committed',round(spent+uncertain,4),flush=True)
    gold=read_jsonl(a.dataset/'private'/'answers.jsonl'); reports={}
    for k in [8,24]:
        summary,detail=score(gold,records[k]); visual,_=score([g for g in gold if g['modality']=='visual'],[r for r in records[k] if '-q' in r['question_id'] and r['status']!='unsupported'])
        summary['visual_only']=visual; summary['request_ledger']=ledger(calls[k],summary['correct']); summary['peak_price_estimate']=sum(c.get('cost_cny_peak',0) for c in calls[k]); reports[str(k)]={'summary':summary,'per_question':detail,'calls':calls[k]}
    sr=do_search() if not stop and spent+uncertain+LIMIT_SEARCH<=BUDGET else []
    # Store no gold answers, frame pixels, private seed, or temporary image links.
    final={'model':'deepseek-flash','dataset_version':'0.1.0','dataset_public_questions_sha256':hashlib.sha256((a.dataset/'questions.jsonl').read_bytes()).hexdigest(),'video_count':len(vs),'reports':reports,'search':sr,'errors':fails,'estimated_search_fee_cny':.005*sum(x.get('count',0)>0 and not x.get('error') for x in sr),'peak_spend_with_uncertainty':spent+uncertain,'wall_s':time.monotonic()-started,'observed_at_utc':datetime.now(timezone.utc).isoformat()}
    (a.out/'results.json').write_text(json.dumps(final,indent=2));print('Completed.',len(fails),'errors',flush=True)
if __name__=='__main__':main()
