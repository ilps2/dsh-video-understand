"""Offline only. Render before opening private answers. Compare temporal source coverage,
not semantic correctness; a crop timestamp is not proof that the crop contains the answer."""
import argparse, collections, concurrent.futures, json, statistics, subprocess, tempfile, time
from pathlib import Path
from atlas import build
from engine.event_index import scan_index,plan_event_frames
from engine.hybrid_agent import track_needed,fine
def run(root,out):
    videos=json.loads((root/'manifest.json').read_text())['videos']
    questions=collections.defaultdict(list)
    for line in (root/'questions.jsonl').read_text().splitlines():
        q=json.loads(line)
        if q['modality']=='visual':questions[q['video_id']].append(q['question_en'])
    out.mkdir(exist_ok=True,parents=True)
    def one(v):
        p=root/v['video'];d=v['duration_s'];qs=questions[v['id']]
        tracking=any(track_needed(q) for q in qs)
        a=build(p,d,out/(v['id']+'.jpg'),tracking=tracking)
        t=time.monotonic();idx=scan_index(p,0,d,tracking=tracking)
        ts=plan_event_frames(0,d,idx,8,initial=True,tracking=tracking)
        extra=plan_event_frames(0,d,idx,16,existing=ts,tracking=tracking)
        with tempfile.TemporaryDirectory() as tmp:
            edge=1800 if any(fine(q) for q in qs) else 512
            def extract(pair):
                k,stamp=pair;path=Path(tmp)/f'f{k}.jpg'
                subprocess.run(['ffmpeg','-v','error','-threads','1','-ss',str(stamp),'-i',str(p),'-frames:v','1','-vf',f'scale=min(iw\\,{edge}):min(ih\\,{edge}):force_original_aspect_ratio=decrease:force_divisible_by=2','-filter_threads','1','-threads','1','-q:v','3',str(path)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=20,check=True)
                return path.stat().st_size
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex: sizes=list(ex.map(extract,enumerate(ts)))
        local=time.monotonic()-t
        return v['id'],{'atlas':a,'lite8':ts,'lite24':ts+extra,'lite_bytes':sum(sizes),'lite_local_s':local,'duration':d}
    plans={}
    # sequential clips, same benchmark environment; each Lite extraction uses four threads as in product.
    for v in videos:
        k,value=one(v);plans[k]=value
        print('done',k,round(value['atlas']['elapsed_s'],3),flush=True)
    # Open gold only after each image and baseline plan is materialized.
    gold=[json.loads(line) for line in (root/'private'/'answers.jsonl').read_text().splitlines()]
    stats=collections.defaultdict(lambda:collections.defaultdict(lambda:{'n':0,'any':0,'all':0}))
    for g in gold:
        if g['modality']!='visual':continue
        p=plans[g['video_id']];a=p['atlas']
        for mode,times in [('lite8',p['lite8']),('lite24',p['lite24']),('atlas_bitmap',a['base_times']+a['crop_times']),('atlas_state_metadata',a['base_times']+a['state_sample_times'])]:
            hits=[any(e['start_s']<=t<e['end_s_exclusive'] for t in times) for e in g['evidence']]
            for key in ['overall',g['family']]:
                r=stats[key][mode];r['n']+=1;r['any']+=bool(hits and any(hits));r['all']+=bool(hits and all(hits))
    summary={'clips':len(plans),'coverage':stats,'atlas_images':len(plans),'lite8_images':sum(len(p['lite8']) for p in plans.values()),
             'atlas_bytes':sum(p['atlas']['bytes'] for p in plans.values()),'lite8_bytes':sum(p['lite_bytes'] for p in plans.values()),
             'atlas_mean_s':statistics.mean(p['atlas']['elapsed_s'] for p in plans.values()),'lite8_mean_s':statistics.mean(p['lite_local_s'] for p in plans.values()),
             'mean_states':statistics.mean(p['atlas']['states_total'] for p in plans.values()),'mean_displayed':statistics.mean(p['atlas']['states_displayed'] for p in plans.values())}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    (out/'plans.json').write_text(json.dumps(plans,indent=2))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('root',type=Path);pa.add_argument('out',type=Path);a=pa.parse_args();run(a.root,a.out)
