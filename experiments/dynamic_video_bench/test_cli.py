"""Offline tests for public benchmark, provider isolation, scoring and budget."""
import json
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from score import evidence_scores,score
from generate import spec_pairs,gold_rows,public_rows,FAMILIES
import benchmark
import compatible

class BenchmarkPublic(unittest.TestCase):
    def test_distinct_events_and_alternatives(self):
        def e(a,b):return {"start_s":a,"end_s_exclusive":b}
        g={"evidence":[e(1.8,2.01),e(2.09,2.2)]}
        self.assertEqual(evidence_scores({"literal_evidence_s":[2.05,2.05]},g),(True,False))
        self.assertEqual(evidence_scores({"literal_evidence_s":[1.9,2.15]},g),(True,True))
        self.assertEqual(evidence_scores({"evidence_s":[1.9,2.15]},g),(None,None))
        alternative=dict(g,evidence_groups=[g["evidence"]])
        self.assertEqual(evidence_scores({"literal_evidence_s":[2.05]},alternative),(True,True))
        self.assertEqual(evidence_scores({"literal_evidence_s":[]},g),(False,False))
        # Augmenting assignment: one observation matches both groups, another only the first.
        self.assertEqual(evidence_scores({"literal_evidence_s":[1.8,2.05]},g),(True,True))

    def dataset(self,tmp):
        root=Path(tmp)/"dataset";(root/"private").mkdir(parents=True);(root/"videos").mkdir()
        specs=spec_pairs("unit-test")
        chosen={min(s["pair_id"] for s in specs if s["family"]==f) for f in FAMILIES}
        specs=[s for s in specs if s["pair_id"] in chosen]
        videos=[]
        for s in specs:
            data=s["id"].encode()
            (root/s["video"]).write_bytes(data)
            videos.append({"id":s["id"],"video":s["video"],"duration_s":s["duration"],"sha256":hashlib.sha256(data).hexdigest()})
        (root/"manifest.json").write_text(json.dumps({"version":"0.2.0","profile":"quick","videos":videos}))
        for p,rows in [("questions.jsonl",public_rows(specs)),("private/answers.jsonl",gold_rows(specs))]:
            (root/p).write_text("".join(json.dumps(q)+"\n" for q in rows),encoding="utf-8")
        return root

    def test_public_cli_no_spend_and_budget_stop(self):
        import contextlib,io
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root=self.dataset(tmp); out=Path(tmp)/"result"
            args=["--dataset",str(root)]
            with patch.object(benchmark,"run_clip",side_effect=AssertionError("No paid call")):
                self.assertEqual(benchmark.main(args),0)
                with self.assertRaises(SystemExit):
                    benchmark.main(args+["--run","--out",str(out)])
            calls=[]
            def fake(path,qs,root,hold,mode,v,gmap,settings):
                self.assertTrue(path.is_file())
                self.assertEqual(settings,{"benchmark_official":True})
                calls.append(v["id"])
                return [],{"request_id":v["id"],"error":"unknown_usage","elapsed_s":.1},None
            with patch.dict(os.environ,{"DEEPSEEK_API_KEY":"never-sent"},clear=True),patch.object(benchmark,"run_clip",side_effect=fake):
                self.assertEqual(benchmark.main(args+["--run","--out",str(out),"--budget-cny","0.1"]),2)
            self.assertEqual(len(calls),1)
            report=json.loads((out/"results.json").read_text())
            self.assertFalse(report["complete"]);self.assertEqual(report["conservative_spend_cny"],.1)
            self.assertEqual(report["strict"]["missing"],22)

    def test_compatible_model_settings(self):
        settings={"url":"https://example.invalid/v1/chat/completions","model":"test-image-model","price_in":2.0,"price_out":8.0,"image_tokens":4096}
        with patch.dict(os.environ,{"DEEPSEEK_API_KEY":"wrong-provider"},clear=True):
            with self.assertRaises(ValueError):compatible.validate(settings)
        with patch.dict(os.environ,{"AVIS_BENCHMARK_API_KEY":"test-only"},clear=True):
            compatible.validate(settings)
            for url in ("http://example.invalid/v1/chat/completions","https://key@example.invalid/v1/chat/completions","https://example.invalid/v1/chat/completions?secret=x"):
                with self.assertRaises(ValueError):compatible.validate(dict(settings,url=url))
            with self.assertRaises(ValueError):compatible.validate(dict(settings,price_in=float("nan")))

    def test_custom_adapter_meter_and_protocol_no_network(self):
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
        from engine.evidence_agent import EvidenceAgent
        from engine.context import ProcessingContext
        settings={"url":"https://example.invalid/v1/chat/completions","model":"test-image-model","price_in":2.0,"price_out":8.0,"image_tokens":4096}
        original=EvidenceAgent.__init__
        calls=[]
        def transport(body,key,url):
            self.assertEqual(key,"test-only");self.assertEqual(url,settings["url"]);self.assertEqual(body["model"],settings["model"])
            self.assertNotIn("thinking",body);self.assertNotIn("response_format",body)
            calls.append(body)
            return {"choices":[{"message":{"content":"{}"}}],"usage":{"prompt_tokens":100,"completion_tokens":10}}
        ctx=ProcessingContext(target="fake.mp4",questions=["What color?"],privacy_mode="remote_visual",level="l2",hybrid=True,budget_cny=.1)
        ctx.video_metadata["duration_s"]=3.
        with patch.dict(os.environ,{"AVIS_BENCHMARK_API_KEY":"test-only"},clear=True):
            try:
                compatible.install(settings)
                agent=EvidenceAgent(ctx,transport=transport)
                agent.call([{"role":"user","content":"Original question"}],max_tokens=512)
                self.assertEqual(len(calls),1)
                self.assertAlmostEqual(agent.meter.summary()["estimated_cost_cny_peak"],.00028)
            finally:
                EvidenceAgent.__init__=original

if __name__=="__main__":unittest.main()
