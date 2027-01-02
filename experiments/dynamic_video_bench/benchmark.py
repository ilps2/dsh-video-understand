"""User-facing DynamicVideoBench: offline generation and opt-in single-model evaluation."""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from compare import run_clip, grade_tiers
from no_video import train, prior_predictions
from score import read_jsonl, score, ledger

ROOT=Path(__file__).resolve().parents[2]

def validated_dataset(root):
    root=root.resolve()
    manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    videos=manifest["videos"]
    for key,filename in (("questions_sha256","questions.jsonl"),("answers_sha256","private/answers.jsonl")):
        if key in manifest and hashlib.sha256((root/filename).read_bytes()).hexdigest()!=manifest[key]:
            raise ValueError("Question or private answer hash mismatch")
    if manifest.get("decoded_verification") is False:
        raise ValueError("Decoded frame verification was skipped; regenerate a verified dataset")
    profile=manifest.get("profile","full")
    expected={"quick":(12,22,6),"full":(50,92,25)}
    if profile not in expected:raise ValueError("Only complete quick or full counterfactual datasets are supported")
    nv,nq,np=expected[profile]
    qs=collections.defaultdict(list)
    public=[q for q in read_jsonl(root/"questions.jsonl") if q["modality"]=="visual"]
    gold=[g for g in read_jsonl(root/"private/answers.jsonl") if g["modality"]=="visual"]
    gmap={g["question_id"]:g for g in gold}
    for q in public:qs[q["video_id"]].append(q)
    vids={v["id"] for v in videos}
    if len(videos)!=nv or len(vids)!=nv or set(qs)!=vids or len(public)!=nq or len(gold)!=nq or len(gmap)!=nq or set(gmap)!={q["question_id"] for q in public}:
        raise ValueError("Dataset video/question/answer counts or IDs do not match")
    pairs=collections.Counter(g["pair_id"] for g in gold if g["primary"])
    if len(pairs)!=np or any(n!=2 for n in pairs.values()):raise ValueError("Counterfactual pairs incomplete")
    paths=set()
    for v in videos:
        p=(root/v["video"]).resolve()
        if p.parent!=(root/"videos").resolve() or p.suffix.lower()!=".mp4" or p in paths or not p.is_file():
            raise ValueError("Invalid dataset video path")
        paths.add(p)
        if hashlib.sha256(p.read_bytes()).hexdigest()!=v["sha256"]:raise ValueError("Video hash mismatch")
    # Only this public subset is sent to the worker; no private paths, specs or seed.
    return manifest,videos,qs,public,gold,gmap

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True,help="Generated full or quick dataset")
    p.add_argument("--out",type=Path,help="New directory for reports; required for paid test")
    p.add_argument("--run",action="store_true",help="Explicitly permit paid calls with synthetic frame evidence")
    p.add_argument("--budget-cny",type=float,help="Estimated peak RMB spending ceiling (not a hard provider limit)")
    p.add_argument("--provider",choices=["deepseek","compatible"],default="deepseek",help="Production Flash or experimental external image model")
    p.add_argument("--model",help="Exact compatible image model ID")
    p.add_argument("--url",help="Complete HTTPS chat/completions URL for compatible provider")
    p.add_argument("--price-in",type=float,help="CNY per million input tokens, highest applicable rate")
    p.add_argument("--price-out",type=float,help="CNY per million output tokens, highest applicable rate")
    p.add_argument("--image-tokens",type=int,default=4096,help="Conservative reservation tokens per image; adjust to provider")
    a=p.parse_args(argv)
    if a.run and (a.out is None or a.budget_cny is None or not math.isfinite(a.budget_cny) or a.budget_cny<=0):
        p.error("--run requires --out and finite positive --budget-cny")
    if a.provider=="deepseek" and any(v is not None for v in (a.url,a.model,a.price_in,a.price_out)):
        p.error("Official mode always uses DeepSeek Flash; use --provider compatible for another model")
    settings={"benchmark_official":True}
    model="deepseek-flash"
    if a.run:
        if a.provider=="deepseek" and not os.getenv("DEEPSEEK_API_KEY"):p.error("Set DEEPSEEK_API_KEY in your environment; no paid calls")
        if a.provider=="compatible":
            from compatible import validate
            c={"url":a.url or "", "model":a.model,"price_in":a.price_in,"price_out":a.price_out,"image_tokens":a.image_tokens}
            try:validate(c)
            except ValueError as e:p.error(str(e))
            settings={"compatible":c};model=a.model
    manifest,videos,qs,public,gold,gmap=validated_dataset(a.dataset)
    prior=score(gold,prior_predictions(public,train()))[0]
    base={"dataset_version":manifest["version"],"dataset_profile":manifest.get("profile","full"),
          "dataset_hash":hashlib.sha256((a.dataset/"manifest.json").read_bytes()+(a.dataset/"questions.jsonl").read_bytes()).hexdigest(),
          "decoded_verification":manifest.get("decoded_verification"),"visual_only":manifest.get("visual_only"),
          "clips":len(videos),"visual_questions":len(gold),"offline_question_only_prior":prior}
    if not a.run:
        print(json.dumps({**base,"paid_calls":0,"note":"Validated locally. Add --run and explicit budget to test AVIS."},ensure_ascii=False,indent=2))
        return 0
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):p.error("--out must be new or empty; reports are never overwritten")
    preds=[];calls=[];spent=0.;reserved_unknown=0.;started=time.monotonic();stopped=None
    valid_modes={"deepseek":"production_official_flash","compatible":"experimental_benchmark_adapter"}
    def save():
        strict,inclusive,breakdown,details=grade_tiers(gold,preds)
        valid=[c for c in calls if c.get("cost_cny") is not None]
        lat=[c["elapsed_s"] for c in calls]
        result={**base,"model":model,"provider_mode":valid_modes[a.provider],"budget_cny":a.budget_cny,
            "pricing_cny_per_million":({"input_uncached_peak":2,"input_cached_peak":.04,"output_peak":8} if a.provider=="deepseek" else
                {"input":a.price_in,"output":a.price_out,"reserved_image_tokens":a.image_tokens}),
            "pricing_note":"Estimated CNY, not provider invoice/hard cap; unknown usage reserves full remaining clip allowance",
            "conservative_spend_cny":round(spent,8),"unknown_reserved_cny":round(reserved_unknown,8),
            "stopped":stopped,"complete":stopped is None and len(valid)==len(videos) and strict["missing"]==0,
            "completed_clips":sum(c.get("error") is None for c in valid),
            "wall_s":time.monotonic()-started,"mean_end_to_end_s":statistics.mean(lat) if lat else None,
            "p95_end_to_end_s":sorted(lat)[math.ceil(.95*len(lat))-1] if lat else None,
            "images_sent":sum(c.get("frames",0) for c in calls),
            "strict":strict,"inclusive":inclusive,"answer_breakdown":breakdown,
            "request_ledger":ledger(valid,strict["correct"]),
            "peak_cny_per_strict_correct":round(spent/strict["correct"],8) if strict["correct"] else None,
            "per_question":details,"calls":calls}
        tmp=out/"results.tmp";tmp.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8");tmp.replace(out/"results.json")
        return result
    for v in videos:
        remaining=a.budget_cny-spent
        # Reserve at most the remaining allowance. DeepSeek uses the prior
        # validated per-clip cap; other vendors can have larger prices.
        hold=min(.18,remaining) if a.provider=="deepseek" else remaining
        if hold<=0:stopped="budget";break
        rows,rec,est=run_clip(a.dataset.resolve()/v["video"],qs[v["id"]],ROOT,hold,"model",v,gmap,settings)
        calls.append(rec);preds.extend(rows)
        if est is None:
            spent+=hold;reserved_unknown+=hold
        else:spent+=est
        if est is None or rec.get("error") or est>hold+1e-8:
            stopped=rec.get("error") or "reservation_exceeded";break
        save()
        print(f"{v['id']}: {len(rows)} answers; peak estimate CNY {spent:.4f}",flush=True)
    report=save()
    print(json.dumps({k:report[k] for k in ("model","complete","stopped","completed_clips","strict","answer_breakdown","conservative_spend_cny","mean_end_to_end_s","images_sent")},ensure_ascii=False,indent=2))
    return 0 if report["complete"] else 2

if __name__=="__main__":sys.exit(main())
