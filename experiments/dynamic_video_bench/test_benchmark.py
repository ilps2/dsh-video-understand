"""Free deterministic tests for the procedural benchmark, not model accuracy."""
import collections,json,unittest
from generate import spec_pairs,validate_pairs,frame_state,draw_frame
from no_video import audit_seeds,build_body
from score import score,exact
class TestBenchmark(unittest.TestCase):
    def test_many_seeds(self):
        distributions=collections.defaultdict(set)
        for i in range(250):
            clips=spec_pairs(f"invariant-{i}");validate_pairs(clips)
            for c in clips:
                for q in c["questions"]:
                    if c["pair_type"] in ("total_count","lamp_timing","occlusion_direction") and q["qid"]=="q2":
                        distributions[c["pair_type"]].add(q["answer"]["canonical"])
        self.assertGreaterEqual(len(distributions["total_count"]),4)
        self.assertGreater(len(distributions["lamp_timing"]),30)
        self.assertEqual(distributions["occlusion_direction"],{"left","right"})
    def test_pairs_and_controls(self):
        s=spec_pairs("test-controls");validate_pairs(s)
        grouped=collections.defaultdict(list)
        for c in s:grouped[c["pair_id"]].append(c)
        for a,b in grouped.values():
            t=a["pair_type"]
            if t=="flash_timing":
                self.assertEqual(a["target_colors"],b["target_colors"])
                self.assertNotEqual(a["start"],b["start"])
                self.assertEqual(draw_frame(a,frame_state(a,0)).tobytes(),draw_frame(b,frame_state(b,0)).tobytes())
            elif t=="lamp_timing":
                self.assertEqual(a["order"],b["order"]);self.assertEqual(a["second"],b["second"])
                self.assertNotEqual(a["lamp_delay"],b["lamp_delay"])
            elif t=="long_onset":
                ta=[e for e in a["events"] if e["label"]=="TARGET"][0]
                tb=[e for e in b["events"] if e["label"]=="TARGET"][0]
                self.assertEqual(ta["code"],tb["code"])
                self.assertEqual(ta["end"]-ta["start"],tb["end"]-tb["start"])
                self.assertGreater(abs(ta["start"]-tb["start"]),20)
                self.assertEqual([e for e in a["events"] if e["label"]!="TARGET"],[e for e in b["events"] if e["label"]!="TARGET"])
            elif t=="long_early_fleeting":
                ea=[e for e in a["events"] if e["label"]=="TARGET"];eb=[e for e in b["events"] if e["label"]=="TARGET"]
                self.assertEqual(len(ea),2);self.assertEqual(len(eb),2)
                self.assertEqual(ea[-1],eb[-1]);self.assertEqual(ea[0]["code"],ea[-1]["code"])
                self.assertEqual(ea[0]["end"]-ea[0]["start"],10)
                self.assertGreater(abs(ea[0]["start"]-eb[0]["start"]),20)
            elif t=="long_presence":
                pair=sorted((a,b),key=lambda x:x["variant"])
                self.assertTrue(any(e["label"]=="TARGET" for e in pair[0]["events"]))
                self.assertFalse(any(e["label"]=="TARGET" for e in pair[1]["events"]))
                for q in pair[1]["questions"]:
                    self.assertEqual(q["answer"]["canonical"],"ABSENT");self.assertEqual(q["evidence"],[])
    def test_prior_not_perfect_pairs(self):
        a=audit_seeds(32,16)
        self.assertEqual(a["paired_primary"]["correct"],0)
        self.assertLess(a["accuracy"],.25)
        self.assertLess(a["by_type_question"]["lamp_timing/q2"]["accuracy"],.4)
    def test_no_video_request_no_private_data(self):
        q={"video_id":"SECRET_VIDEO","question_id":"SECRET_ID","video":"SECRET_PATH","question_en":"What color?","duration":42,"gold":"SECRET_ANSWER","seed":"SECRET_SEED"}
        s=json.dumps(build_body([q]))
        self.assertIn("What color?",s)
        self.assertNotIn("SECRET_",s)
        self.assertNotIn("image_url",s);self.assertNotIn("video_url",s)
    def test_absence_not_equivalent_to_abstention(self):
        gold=[{"question_id":"1","family":"long_retrieval","modality":"visual","pair_id":"p","primary":True,"pair_type":"long_presence","answer":{"type":"exact","canonical":"ABSENT"},"evidence":[]}]
        summary,_=score(gold,[{"question_id":"1","status":"insufficient_evidence","answer":"ABSENT"}])
        self.assertEqual(summary["correct"],0)
        summary,_=score(gold,[{"question_id":"1","status":"answered","answer":"ABSENT"}])
        self.assertEqual(summary["correct"],1)
        self.assertEqual(summary["evidence_eligible"],0)
        self.assertEqual(summary["absence_controls"]["false_claims"],0)
    def test_tentative_answers_separate_metrics(self):
        from compare import grade_tiers
        def g(i):
            return {"question_id":str(i),"family":"flash","modality":"visual","pair_id":"p","primary":False,
                    "answer":{"type":"exact","canonical":"red"},"evidence":[]}
        preds=[{"question_id":"1","status":"answered","answer":"red"},{"question_id":"2","status":"partially_answered","answer":"red"},
               {"question_id":"3","status":"partially_answered","answer":"blue"},{"question_id":"4","status":"insufficient_evidence","answer":"red"}]
        strict,incl,b,d=grade_tiers([g(i) for i in range(1,5)],preds)
        self.assertEqual(strict["correct"],1);self.assertEqual(incl["correct"],2)
        self.assertEqual(b,{"confirmed":1,"confirmed_correct":1,"confirmed_wrong":0,"tentative":2,"tentative_correct":1,"tentative_wrong":1,"true_abstentions":1,"missing":0})
        self.assertEqual(d[1]["answer_status"],"partially_answered")
        self.assertFalse(d[1]["correct"]);self.assertTrue(d[1]["candidate_correct"])
    def test_full_compare_entrypoint_no_network(self):
        # Execute preflight and all 100 benchmark worker calls with a synthetic
        # worker response. Distinct roots reproduce the prior directory bug.
        import hashlib, os, sys, tempfile, contextlib, io
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        import compare
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve(); dataset=root/"dataset"; dataset.mkdir()
            (dataset/"private").mkdir();(dataset/"videos").mkdir()
            old=root/"published";old.mkdir();new=root/"candidate";new.mkdir()
            shas={str(old):"a"*40,str(new):"b"*40}
            vids=[];qs=[];gold=[]
            for i in range(50):
                v=f"v{i:02d}";path=f"videos/{v}.mp4";data=v.encode()
                (dataset/path).write_bytes(data)
                vids.append({"id":v,"video":path,"duration_s":1,"sha256":hashlib.sha256(data).hexdigest()})
                for j in range(2 if i<42 else 1):
                    qid=f"{v}-q{j}";q={"video_id":v,"question_id":qid,"question_en":"What color?","modality":"visual"}
                    qs.append(q);gold.append(dict(q,family="flash",pair_type="flash_color",pair_id=str(i//2),primary=j==0,
                         answer={"type":"exact","canonical":"red"},evidence=[]))
            (dataset/"manifest.json").write_text(json.dumps({"videos":vids}))
            for file,rows in [(dataset/"questions.jsonl",qs),(dataset/"private/answers.jsonl",gold)]:
                file.write_text("".join(json.dumps(x)+"\n" for x in rows))
            worker_calls=[]
            errors=[]
            def fake_subprocess_inner(args,**kwargs):
                if args[0]=="git":
                    return SimpleNamespace(stdout=shas[args[2]]+"\n" if args[3]=="rev-parse" else "")
                self.assertEqual(Path(args[1]).name,"worker.py")
                self.assertIn(args[2],shas)
                body=json.loads(kwargs["input"]);path=Path(body["path"])
                self.assertEqual(path.resolve().parent,(dataset/"videos").resolve())
                self.assertTrue(path.is_file());self.assertEqual(set(body),{"path","questions","budget","benchmark_official"})
                worker_calls.append((path.name,args[2]))
                data={"elapsed_s":0.1,"usage":{"requests":1,"unknown_usage_requests":0,
                    "estimated_cost_cny_peak":.001,"estimated_cost_cny_offpeak":.0005,
                    "prompt_tokens":100,"completion_tokens":5,"prompt_cache_hit_tokens":0},
                    "frames":1,"scan_s":.05,"engine_mode":"atlas_first","reviewed_questions":0,
                    "warnings":[],"errors":[],"diagnostics":{},"stages":[],
                    "answers":[{"answer":"red","status":"answered","evidence_s":[0.1]} for _ in body["questions"]]}
                return SimpleNamespace(stdout=json.dumps(data))
            def fake_subprocess(args,**kwargs):
                try:return fake_subprocess_inner(args,**kwargs)
                except Exception as exc:errors.append(repr(exc));raise
            args=["compare.py","--dataset",str(dataset),"--out",str(root/"out"),"--old-root",str(old),"--new-root",str(new),
                  "--old-sha",shas[str(old)],"--new-sha",shas[str(new)]]
            with patch.object(compare.subprocess,"run",side_effect=fake_subprocess),contextlib.redirect_stdout(io.StringIO()):
                with patch.object(sys,"argv",args+["--preflight"]),patch.dict(os.environ,{},clear=True):
                    compare.main()
                self.assertEqual(worker_calls,[])
                with patch.object(sys,"argv",args+["--run","--budget-cny","1.0"]),patch.dict(os.environ,{"DEEPSEEK_API_KEY":"offline-test-key"},clear=True):
                    compare.main()
            self.assertEqual(errors,[])
            self.assertEqual(len(worker_calls),100)
            self.assertEqual(len(set(worker_calls)),100)
            data=json.loads((root/"out/results.json").read_text())
            self.assertIsNone(data["stopped"]);self.assertAlmostEqual(data["conservative_spend_cny"],.1)
            for report in data["reports"].values():
                self.assertEqual(report["summary"]["completed_clips"],50)
                self.assertEqual(report["summary"]["correct"],92)
                self.assertEqual(report["summary"]["missing"],0)
if __name__=="__main__":unittest.main()
