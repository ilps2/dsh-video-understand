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
if __name__=="__main__":unittest.main()
