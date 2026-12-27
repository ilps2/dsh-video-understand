"""Protocol, budget, privacy and evidence-grounding tests using a fake API only."""
import json
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from engine.context import ProcessingContext
from engine.evidence_agent import EvidenceAgent, Meter, BudgetStop, dumps
from engine.provider import load_config, DEEPSEEK_URL, FLASH
from engine.pipeline import run_pipeline
from engine.result_schema import validate_result

CONFIG = ("fake-key", DEEPSEEK_URL, FLASH)
FIXTURE = Path(__file__).parent / "fixtures" / "scene-switch-5s.mp4"


def context(tmp_path, **kw):
    ctx = ProcessingContext(target=str(FIXTURE), work_dir=str(tmp_path), cache_dir=str(tmp_path/"cache"),
                            questions=["他说了什么？", "画面是什么颜色？"], **kw)
    ctx.local_video_path = str(FIXTURE)
    ctx.video_metadata["duration_s"] = 5.0
    ctx.avis["transcript"] = [{"start": i/100, "end": (i+1)/100, "text": f"segment {i}"} for i in range(250)]
    ctx.avis["transcript"][-1]["text"] = "独特答案 final phrase"
    return ctx


def reply(content=None, tools=None, usage=None):
    return {"choices": [{"message": {"content": content, **({"tool_calls": tools} if tools else {})}}],
            "usage": usage if usage is not None else {"prompt_tokens": 100, "prompt_cache_hit_tokens": 40,
                                                       "prompt_cache_miss_tokens": 60, "completion_tokens": 20}}


def tool(i, name, args):
    return {"id": str(i), "type": "function", "function": {"name": name, "arguments": dumps(args)}}


def test_multiqu_question_parallel_tools_and_real_frames(tmp_path):
    ctx = context(tmp_path, level="l2", privacy_mode="remote_visual")
    bodies = []
    stage = 0
    def transport(body, *_):
        nonlocal stage
        bodies.append(body)
        msg = body["messages"][-1]
        if isinstance(msg["content"], list):
            images = [i for i in msg["content"] if i["type"] == "image_url"]
            assert len(images) == 1, "overlap should send one image"
            assert images[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
            return reply(dumps({"observations": [{"time_s": 1.0, "description": "blue"}]}))
        stage += 1
        if stage == 1:
            return reply(tools=[
                tool(1, "search_subtitles", {"query": "独特答案"}),
                tool(2, "inspect_frames", {"times": [1, 1.04, -1, 7], "detail": "low"}),
                tool(3, "inspect_frames", {"times": [1], "detail": "low"}),
            ])
        if stage == 2:
            return reply(tools=[tool(4, "inspect_frames", {"times": [1], "detail": "high"})])
        msgs = {m["tool_call_id"]: json.loads(m["content"]) for m in body["messages"] if m["role"] == "tool"}
        asr = msgs["1"]["evidence"][0]
        assert asr["reason"] == "独特答案 final phrase"
        assert msgs["2"]["observations"] == msgs["3"]["observations"]
        frame = msgs["4"]["observations"][0]
        return reply(dumps({"answers": [
            {"id": 1, "answer": "独特答案", "status": "answered", "evidence_ids": [asr["id"]]},
            {"id": 2, "answer": "蓝色", "status": "answered", "evidence_ids": [frame["id"]]},
        ]}))
    agent = EvidenceAgent(ctx, transport=transport, config=CONFIG)
    assert agent.run()
    assert [a["answer_status"] for a in ctx.avis["answers"]] == ["answered", "answered"]
    assert ctx.avis["answers"][1]["evidence"][0]["start_s"] == 1
    assert agent.sent_frames == 2
    details = [i["image_url"]["detail"] for b in bodies for m in b["messages"] if isinstance(m["content"], list)
               for i in m["content"] if i["type"] == "image_url"]
    assert details == ["low", "high"]
    u = ctx.avis["metadata"]["agent_usage"]
    assert u["requests"] == 5 and u["prompt_cache_hit_tokens"] == 200 and u["completion_tokens"] == 100
    assert u["estimated_cost_cny_peak"] == pytest.approx((200*.04 + 300*2 + 100*8)/1e6)
    assert agent.frame_dir is not None and not agent.frame_dir.exists()


def test_remote_answer_never_sends_frames_and_forged_evidence_rejected(tmp_path):
    ctx = context(tmp_path, level="l2", privacy_mode="remote_answer")
    num = 0
    def transport(body, *_):
        nonlocal num
        num += 1
        assert all(t["function"]["name"] != "inspect_frames" for t in body.get("tools", []))
        assert not any(isinstance(m["content"], list) for m in body["messages"])
        if num == 1:
            return reply(tools=[tool(1, "inspect_frames", {"times": [1], "detail": "high"}),
                                tool(2, "read_file", {"path": "/etc/passwd"})])
        assert all("error" in json.loads(m["content"]) for m in body["messages"] if m["role"] == "tool")
        return reply(dumps({"answers": [{"id": 2, "answer": "red", "status": "answered",
                                         "evidence_ids": ["made-up"]}]}))
    agent = EvidenceAgent(ctx, transport=transport, config=CONFIG)
    agent.run()
    assert all(a["answer_status"] == "insufficient_evidence" for a in ctx.avis["answers"])
    assert agent.sent_frames == 0


@pytest.mark.parametrize("mode", ["local_extract", "fully_local"])
def test_local_pipeline_never_calls_remote(tmp_path, monkeypatch, mode):
    import engine.pipeline as p
    ctx = context(tmp_path, level="l2", privacy_mode=mode, evidence_agent=True)
    for stage in ("resolve_target", "probe_media", "extract_audio", "transcribe", "build_avis"):
        monkeypatch.setattr(p, stage, lambda ctx: True)
    def fail(*args, **kwargs):
        pytest.fail("remote model used")
    monkeypatch.setattr("engine.evidence_agent.run_agent", fail)
    monkeypatch.setattr("engine.pipeline.focused_answer_loop", fail)
    result = run_pipeline(ctx)
    assert result["answers"] == [] and result["cost_cny"] == 0


def test_budget_zero_and_missing_usage(tmp_path):
    ctx = context(tmp_path, budget_cny=0)
    def fail(*_):
        pytest.fail("API called over zero budget")
    agent = EvidenceAgent(ctx, transport=fail, config=CONFIG)
    agent.run()
    assert ctx.avis["metadata"]["agent_usage"]["requests"] == 0
    assert ctx.warnings
    meter = Meter(1)
    meter.record({})
    with pytest.raises(BudgetStop):
        meter.reserve({"max_tokens": 1, "messages": []})


def test_config_pairing_and_overrides(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_URL", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake")
    monkeypatch.setenv("LLM_MODEL", "deepseek-v4-pro")
    monkeypatch.delenv("VLM_MODEL", raising=False)
    assert load_config() == ("fake", DEEPSEEK_URL, "deepseek-v4-pro")
    monkeypatch.setenv("VLM_MODEL", FLASH)
    assert load_config("VLM_MODEL") == ("fake", DEEPSEEK_URL, FLASH)


def test_cache_prefix_is_question_independent(tmp_path):
    ctx = context(tmp_path)
    a = EvidenceAgent(ctx, config=CONFIG)
    x = a.prefix()
    ctx.questions = ["different question"]
    b = EvidenceAgent(ctx, config=CONFIG)
    assert x == b.prefix()
    assert x["sampled_transcript"][-1]["reason"] == "独特答案 final phrase"


def test_warm_layer_skips_extraction(tmp_path, monkeypatch):
    import engine.pipeline as p
    ctx = context(tmp_path, evidence_agent=True)
    for stage in ("resolve_target", "probe_media"):
        monkeypatch.setattr(p, stage, lambda ctx: True)
    monkeypatch.setattr("engine.stages._layer_dir", lambda ctx: str(tmp_path))
    monkeypatch.setattr("engine.evidence_agent.load_layer", lambda ctx, layer: setattr(ctx, "cache_hit", True))
    monkeypatch.setattr("engine.evidence_agent.run_agent", lambda ctx, layer: True)
    monkeypatch.setattr(p, "extract_audio", lambda ctx: pytest.fail("warm layer re-extracted"))
    assert run_pipeline(ctx)["processing"]["cache_hit"]


def test_result_valid_with_evidence(tmp_path):
    from engine.stages import assemble_result
    ctx = context(tmp_path)
    agent = EvidenceAgent(ctx, config=CONFIG, transport=lambda *_: reply(dumps({"answers": []})))
    agent.run()
    assert not validate_result(assemble_result(ctx))

def test_cli_local_extract_silent_video(tmp_path):
    import subprocess
    path = FIXTURE.parent / "red-3s-noaudio.mp4"
    r = subprocess.run([sys.executable, str(FIXTURE.parent.parent.parent/"engine"/"understand_video.py"),
                        str(path), "--json", "--evidence-agent", "--privacy-mode", "local_extract",
                        "--workdir", str(tmp_path)], capture_output=True, text=True, encoding="utf-8", timeout=90)
    assert r.returncode == 0, r.stderr
    result = json.loads(r.stdout)
    assert result["duration_s"] == pytest.approx(3)
    assert result["answers"] == [] and result["cost_cny"] == 0
    assert not result["errors"], result["errors"]

def test_fixed_baseline_uses_same_meter_no_tool_calls(tmp_path):
    ctx = context(tmp_path)
    bodies = []
    def transport(body, *_):
        bodies.append(body)
        return reply(dumps({"answers": []}))
    agent = EvidenceAgent(ctx, config=CONFIG, transport=transport)
    agent.run(fixed_baseline=True)
    assert len(bodies) == 1 and "tools" not in bodies[0]
    assert agent.meter.calls == 1

def test_high_first_is_downgraded_and_window_respected(tmp_path):
    ctx = context(tmp_path, level="l2", privacy_mode="remote_visual", window="1-2")
    details = []
    def transport(body, *_):
        images = [i for i in body["messages"][0]["content"] if i["type"] == "image_url"]
        details.extend(i["image_url"]["detail"] for i in images)
        return reply(dumps({"observations": [{"time_s": 1.5, "description": "blue"}]}))
    agent = EvidenceAgent(ctx, config=CONFIG, transport=transport)
    assert agent.inspect([0, 1.5, 2, 3], "high")["observations"][0]["start_s"] == 1.5
    assert details == ["low"]
    agent.inspect([1.5], "high")
    assert details == ["low", "high"]

def test_http_status_is_reported_without_provider_body_or_key(tmp_path):
    import urllib.error
    ctx = context(tmp_path, budget_cny=0.15)
    def unauthorized(*_):
        raise urllib.error.HTTPError("https://api.deepseek.com/v1/chat/completions", 401,
                                     "private API credential", {}, None)
    agent = EvidenceAgent(ctx, config=CONFIG, transport=unauthorized)
    agent.run()
    assert ctx.warnings[-1]["message"] == "DeepSeek HTTP 401: authentication failed"
    assert agent.meter.unknown == 1
    assert "private API credential" not in str(ctx.warnings)
    assert ctx.avis["answers"][0]["answer_status"] == "insufficient_evidence"
