"""Regression tests for independent cache layers and truthful completion."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from engine import stages, understand_video as uv
from engine.cache_content import ContentAddressableCache, valid_avis_layer
from engine.context import ProcessingContext


def create_layer(path, model, clip=False):
    path.mkdir(parents=True, exist_ok=True)
    (path / "avis.json").write_text(json.dumps({"signals": {
        "asr": {"model": model, "segments": 0}, "clip": {"available": clip}}}))
    (path / "transcript.jsonl").write_text("")
    (path / "timeline.csv").write_text("second,score\n0,1\n")
    if clip:
        np.savez(path / "clip.npz", embeddings=np.ones((1, 2), dtype=np.float32))
        (path / "clip_meta.json").write_text('{"timestamps":[0]}')


def test_alternating_layers_reuse(tmp_path, monkeypatch):
    video = tmp_path / "original.mp4"
    video.write_bytes(b"fixture")
    alias = tmp_path / "renamed.mp4"
    alias.write_bytes(video.read_bytes())
    calls = []
    def fake_encode(cmd, **kwargs):
        calls.append(cmd)
        create_layer(Path(cmd[cmd.index("-o")+1]) / (Path(cmd[3]).stem + "_avis"),
                     cmd[cmd.index("--asr-model")+1], "--clip" in cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(uv, "run", fake_encode)
    work = str(tmp_path / "work")
    tiny, _ = uv.encode_cached(str(video), work)
    full, _ = uv.encode_cached(str(video), work, "base", True)
    assert uv.encode_cached(str(alias), work)[0] == tiny
    assert uv.encode_cached(str(alias), work, "base", True)[0] == full
    assert uv.layer_cache_status(str(video), work) == (True, True)
    assert len(calls) == 2
    # Visual search also uses a valid tiny_clip without a base ASR requirement.
    assert uv.encode_cached(str(video), work, "tiny", True)[0]
    assert uv.encode_cached(str(alias), work, "tiny", True)[0]
    assert len(calls) == 3


def test_incomplete_layer_not_reused(tmp_path):
    video = tmp_path / "x.mp4"
    video.write_bytes(b"fixture")
    work = tmp_path / "work"
    with ContentAddressableCache(str(work / "content_cache")) as cache:
        h = cache.compute_hash(str(video))
    layer = work / "avis_cache" / h / "base_clip" / "x_avis"
    layer.mkdir(parents=True)
    ctx = ProcessingContext(target=str(video), no_download=True)
    ctx.local_video_path = str(video)
    ctx.work_dir = str(work)
    ctx.cache_dir = str(tmp_path / "modern")
    assert uv.layer_cache_status(str(video), str(work)) == (False, False)
    assert not stages._has_full_layer_cache(ctx)
    create_layer(layer, "base", clip=False)
    assert not stages._has_full_layer_cache(ctx)
    assert stages._layer_dir(ctx) is None
    create_layer(layer, "base", clip=True)
    assert stages._layer_dir(ctx) == str(layer)
    assert uv.layer_cache_status(str(video), str(work))[1]
    (layer / "clip_meta.json").write_text('{"timestamps":[0,1]}')
    assert not stages._has_full_layer_cache(ctx)
    assert not valid_avis_layer(layer, require_clip=True)


def test_success_exit_does_not_cache_failed_clip(tmp_path, monkeypatch):
    video = tmp_path / "x.mp4"
    video.write_bytes(b"fixture")
    work = str(tmp_path / "work")
    def fake_encode(cmd, **kwargs):
        create_layer(Path(cmd[cmd.index("-o")+1]) / "x_avis", "base", clip=False)
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(uv, "run", fake_encode)
    with pytest.raises(SystemExit, match="未完成"):
        uv.encode_cached(str(video), work, "base", True)
    assert not uv.layer_cache_status(str(video), work)[1]


def test_clip_search_json_round_trip(tmp_path, monkeypatch):
    stub = tmp_path / "avis.py"
    stub.write_text("def search_avis(*args):\n    print('debug')\n    return [('0:05',0.236)]\n")
    monkeypatch.setattr(uv, "AVIS", str(stub))
    assert uv.clip_search(str(tmp_path), "tricycle") == [["0:05", 0.236]]


def test_visual_locator_uses_returned_array_and_clock_timestamp(tmp_path, monkeypatch):
    import io
    (tmp_path / "clip.npz").touch()
    response = {"choices": [{"message": {"content": '["red tricycle", "street"]'}}]}
    monkeypatch.setattr(uv, "URL", "https://example.invalid/v1")
    monkeypatch.setattr(uv, "urllib", uv.urllib)
    monkeypatch.setattr(uv.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(json.dumps(response).encode()))
    queries = []
    def fake_search(_, query, top_k):
        queries.append(query)
        return [["0:05", 0.5]]
    monkeypatch.setattr(uv, "clip_search", fake_search)
    windows, gap, _ = uv.locate_visual("color?", "x.mp4", str(tmp_path), str(tmp_path), 30)
    assert queries == ["red tricycle", "street"]
    assert windows == ["0-17"] and gap == "visual"
