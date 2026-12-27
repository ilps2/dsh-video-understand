"""
场景分类器测试（engine/scene_classifier.py）

回归点：avis.encode 的 step 4 曾经 `from scene_classifier import SceneClassifier`，
而 scene_classifier 在重构后只剩函数、没有这个类，整条 encode 在 ASR 跑完之后崩掉。
这里既覆盖新函数 API，也覆盖兼容类，并直接在 fixture 上跑一遍边界检测。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "engine"))

import scene_classifier as sc


FIXTURES = Path(__file__).parent / "fixtures"
SCENE_SWITCH = FIXTURES / "scene-switch-5s.mp4"
STATIC = FIXTURES / "blue-3s.mp4"


def _skip_without_fixture(path: Path):
    if not path.exists():
        pytest.skip(f"fixture missing: {path}")


class TestCompatAPI:
    """旧版 SceneClassifier API 必须还在（avis.encode 依赖它）"""

    def test_class_is_exported(self):
        assert hasattr(sc, "SceneClassifier")

    def test_video_source(self):
        _skip_without_fixture(SCENE_SWITCH)
        clf = sc.SceneClassifier(str(SCENE_SWITCH))
        clf.classify(orientation="horizontal")

        assert isinstance(clf.boundaries(min_gap=1), set)
        assert 3 in clf.boundaries(min_gap=1)

        per_second = clf.per_second()
        assert len(per_second) == 5
        assert set(per_second) <= set(sc.SCENE_WEIGHTS) | {"unknown"}

        weights = clf.weights(format_type="launch")
        assert isinstance(weights, np.ndarray)
        assert len(weights) == 5
        assert weights.max() <= max(sc.SCENE_WEIGHTS.values())

    def test_npz_source(self, tmp_path):
        """mv.npz 作为 source（旧调用方式）：不碰视频也能给出标签/边界/权重"""
        npz = tmp_path / "mv.npz"
        rng = np.random.default_rng(0)
        np.savez(npz, motion_vectors=rng.random((60, 4)), fps=10, duration=6.0)

        clf = sc.SceneClassifier(str(npz))
        clf.classify()
        assert len(clf.per_second()) == 6
        assert len(clf.weights()) == 6
        assert isinstance(clf.boundaries(min_gap=1), set)

    def test_scene_info(self):
        _skip_without_fixture(SCENE_SWITCH)
        info = sc.SceneClassifier(str(SCENE_SWITCH)).scene_info()
        assert set(info) == {"boundaries", "labels", "weights", "n_boundaries", "distribution"}
        assert info["n_boundaries"] == len(info["boundaries"])


class TestAnalyzeScenes:
    def test_detects_hard_cut(self):
        _skip_without_fixture(SCENE_SWITCH)
        info = sc.analyze_scenes(str(SCENE_SWITCH))
        assert info["boundaries"], "5s 里有一次硬切，应该至少检出 1 个边界"
        assert any(2.5 <= b <= 3.5 for b in info["boundaries"])

    def test_no_false_positive_on_static(self):
        _skip_without_fixture(STATIC)
        info = sc.analyze_scenes(str(STATIC))
        assert info["boundaries"] == []

    def test_weights_align_with_labels(self):
        _skip_without_fixture(SCENE_SWITCH)
        info = sc.analyze_scenes(str(SCENE_SWITCH))
        assert len(info["weights"]) == max(info["labels"]) + 1
        for sec, label in info["labels"].items():
            assert info["weights"][sec] == pytest.approx(sc.SCENE_WEIGHTS[label])


class TestScenesCSV:
    def test_write_and_reparse(self, tmp_path):
        _skip_without_fixture(SCENE_SWITCH)
        css = sc.analyze_scenes(str(SCENE_SWITCH))
        out = tmp_path / "scenes.csv"
        rows = sc.write_scenes_csv(css["labels"], out, duration=5)

        assert rows == 6
        lines = out.read_text(encoding="utf-8").splitlines()
        assert lines[0] == "sec,scene"
        assert len(lines) == 7
        # 秒数连续，读端靠行号定位
        assert [int(l.split(",")[0]) for l in lines[1:]] == list(range(6))

    def test_empty_labels(self, tmp_path):
        out = tmp_path / "scenes.csv"
        assert sc.write_scenes_csv({}, out) == 0


class TestLabelsToWeights:
    def test_pad_and_trim(self):
        labels = {0: "static", 1: "motion_high"}
        assert len(sc.labels_to_weights(labels, n_secs=5)) == 5
        assert len(sc.labels_to_weights(labels, n_secs=1)) == 1
        assert sc.labels_to_weights(labels, n_secs=3)[2] == pytest.approx(sc.DEFAULT_WEIGHT)

    def test_empty(self):
        assert sc.labels_to_weights({}, n_secs=4).tolist() == [sc.DEFAULT_WEIGHT] * 4


def test_explicit_cuts_do_not_count_motion_recovery(tmp_path):
    from engine.avis import scene_boundaries_from_csv
    info = sc.analyze_scenes(str(SCENE_SWITCH))
    p = tmp_path / "scenes.csv"
    sc.write_scenes_csv(info["labels"], p, duration=5, boundaries=info["boundaries"])
    assert scene_boundaries_from_csv(p, min_gap=1) == {3}
    assert scene_boundaries_from_csv(p, min_gap=2) == {3}


def test_legacy_header_and_sparse_timestamp(tmp_path):
    from engine.avis import scene_boundaries_from_csv
    p = tmp_path / "scenes.csv"
    p.write_text(",scene\n0,static\n1,static\n2,motion_high\n3,motion_high\n")
    assert scene_boundaries_from_csv(p) == {2}
    p.write_text("sec,scene\n0,static\n7,motion_high\n")
    assert scene_boundaries_from_csv(p) == {7}


def test_object_array_is_rejected(tmp_path):
    p = tmp_path / "mv.npz"
    np.savez(p, motion_vectors=np.array([{"not": "numeric"}], dtype=object))
    assert sc.SceneClassifier(str(p)).scene_info()["labels"] == {}
