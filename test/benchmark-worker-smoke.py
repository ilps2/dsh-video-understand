"""Exercise the exact shipped worker/pipeline with a real generated clip and fake HTTP."""
import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
DATASET=Path(sys.argv[1])
WORKER=ROOT/"experiments/dynamic_video_bench/worker.py"
rows=[json.loads(l) for l in (DATASET/"questions.jsonl").read_text(encoding="utf-8").splitlines()]
question=next(q for q in rows if "color" in q["question_en"].lower() and q["modality"]=="visual")
questions=[question["question_en"]]
video=DATASET/question["video"]
calls=[]
class Response:
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def read(self):
        return json.dumps({"choices":[{"message":{"content":json.dumps({"answers":[{"id":1,"answer":"red","status":"answered","evidence_s":[0],"needs_more":False}]})}}],
                          "usage":{"prompt_tokens":800,"completion_tokens":20}}).encode()
class Opener:
    def open(self,req,timeout):
        payload=json.loads(req.data)
        assert req.full_url=="https://example.invalid/v1/chat/completions"
        assert req.get_header("Authorization")=="Bearer offline-smoke"
        assert payload["model"]=="fixture-image"
        assert "thinking" not in payload and "response_format" not in payload
        text=" ".join(item.get("text","") for m in payload["messages"] for item in m["content"] if isinstance(item,dict) and item.get("type")=="text")
        assert questions[0] in text
        assert "private/answers" not in text and "generation.json" not in text and "seed" not in text
        assert "data:image/jpeg;base64," in json.dumps(payload)
        calls.append(payload)
        return Response()
settings={"url":"https://example.invalid/v1/chat/completions","model":"fixture-image","price_in":2.0,"price_out":8.0,"image_tokens":4096}
body={"path":str(video),"questions":questions,"budget":.5,"compatible":settings}
sys.path.insert(0,str(WORKER.parent))
sink=io.StringIO()
with patch("urllib.request.build_opener",return_value=Opener()),patch.dict("os.environ",{"AVIS_BENCHMARK_API_KEY":"offline-smoke"},clear=False),patch.object(sys,"argv",[str(WORKER),str(ROOT)]),patch.object(sys,"stdin",io.StringIO(json.dumps(body))),contextlib.redirect_stdout(sink):
    runpy.run_path(str(WORKER),run_name="__main__")
result=json.loads(sink.getvalue())
assert calls and result["usage"]["requests"]==len(calls)
assert result["engine_mode"]=="atlas_first",result["engine_mode"]
assert len(result["answers"])==1
assert result["answers"][0]["observed_s"]
assert result["usage"]["unknown_usage_requests"]==0
print("Real generated MP4 -> AVIS Atlas -> mocked compatible model -> usage + observation trace: OK")
