"""The standard Linux/Windows CI and publish gate exercise the public benchmark.
No paid calls, no keys, no private datasets or media in npm.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import pytest

ROOT=Path(__file__).resolve().parents[1]
BENCH=ROOT/"experiments/dynamic_video_bench"

def test_offline_benchmark_unit_suite():
    subprocess.run([sys.executable,"-B","-m","unittest","discover","-s",str(BENCH),"-p","test*.py"],
        cwd=ROOT,check=True,timeout=120)

@pytest.mark.skipif(not shutil.which("node") or not shutil.which("ffmpeg") or not shutil.which("ffprobe"),reason="Requires Node and FFmpeg")
def test_public_benchmark_cli_quick():
    env={**os.environ,"VIDEO_UNDERSTAND_PYTHON":sys.executable}
    subprocess.run(["node",str(ROOT/"test/benchmark-cli.test.mjs")],cwd=ROOT,env=env,check=True,timeout=360)

@pytest.mark.skipif(not shutil.which("npm"),reason="Requires npm")
def test_public_benchmark_npm_contents():
    # npm is npm.cmd on Windows; subprocess may use the supported cmd wrapper.
    npm=shutil.which("npm.cmd") if os.name=="nt" else shutil.which("npm")
    if not npm:pytest.skip("npm executable not available")
    with tempfile.TemporaryDirectory() as tmp:
        result=subprocess.run([npm,"pack","--ignore-scripts","--dry-run","--json","--cache",tmp],
            cwd=ROOT,check=True,capture_output=True,encoding="utf-8",timeout=90)
    files={f["path"] for f in json.loads(result.stdout)[0]["files"]}
    for required in ("bin/benchmark.mjs","experiments/dynamic_video_bench/benchmark.py",
            "experiments/dynamic_video_bench/generate.py","experiments/dynamic_video_bench/compatible.py",
            "experiments/dynamic_video_bench/score.py","experiments/dynamic_video_bench/README.md"):
        assert required in files
    assert not any("private/" in p or p.endswith((".mp4",".pyc","generation.json","answers.jsonl")) for p in files)

def test_ledger_counts_api_calls_not_video_records():
    from pathlib import Path
    import sys
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/"experiments/dynamic_video_bench"))
    from score import ledger
    calls=[{"request_id":"v1","api_requests":1,"elapsed_s":2.0,"cost_cny":.002},
           {"request_id":"v2","api_requests":2,"elapsed_s":4.0,"cost_cny":.004}]
    out=ledger(calls,2)
    assert out["records"]==2 and out["requests"]==3
    assert out["request_count_kind"]=="api_requests"
    assert out["mean_record_elapsed_s"]==3 and out["mean_request_latency_s"] is None
    assert out["cost_cny_reported"]==.006
    assert out["cost_cny_per_correct_answer"]==.003
    assert ledger([calls[0],{"request_id":"unknown"}],1)["requests"] is None
