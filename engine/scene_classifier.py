"""
场景边界检测 + 场景类型分类

混合方案：
  1. 基于 PyAV 码流 MV 的场景边界检测（零成本，从 H.264 码流直接读取编码器运动矢量）
  2. 基于帧差的轻量级分类（无需 PyAV，fallback）
  3. 用于问题路由（ASR 稀疏时辅助判断）和全局扫描抽帧策略

输入：视频文件路径
输出：场景边界时间戳 + 逐秒场景标签 + 兴趣权重

兼容旧版 SceneClassifier API（class boundaries/per_second/weights），同时支持新路径直接传视频文件。
"""
import subprocess
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional

# PyAV 能否导出编码器运动矢量：None=未探测，False=不支持（不再重试）
_PYAV_MV_SUPPORTED: Optional[bool] = None


def detect_scene_boundaries(video_path: str, sample_fps: float = 1.0,
                            threshold: float = 0.4, min_gap: int = 2) -> List[float]:
    """
    场景边界检测：优先用 PyAV 码流运动矢量（零模型成本），
    拿不到 MV 时回退到帧差检测（OpenCV，无需 PyAV MV 能力）。

    Args:
        video_path: 视频文件路径
        sample_fps: 采样帧率（1fps 足够检测场景边界）
        threshold: MV 变化阈值（越大越不敏感；帧差路径下归一化到 0-1）
        min_gap: 边界间最小间隔秒数（合并过近的边界）

    Returns:
        场景边界时间戳列表（秒），已合并间隔 < min_gap 的点
    """
    global _PYAV_MV_SUPPORTED

    if _PYAV_MV_SUPPORTED is not False:
        try:
            import av
        except ImportError:
            _PYAV_MV_SUPPORTED = False
            return _detect_boundaries_fallback(video_path, sample_fps, threshold, min_gap)

        try:
            container = av.open(video_path)   # 注意：PyAV 的 open() 不接受 encoding 参数
            stream = container.streams.video[0]
            try:
                # 让 ffmpeg 导出编码器运动矢量（旧 PyAV 暴露的开关）
                stream.side_data_type = "MOTION_VECTORS"
            except AttributeError as e:
                # PyAV ≥14 不再暴露该开关 → 直接走帧差，且本进程内不再重试
                container.close()
                if _PYAV_MV_SUPPORTED is None:
                    print(f"  · PyAV 未暴露 MV 导出开关（{e}），改用帧差检测")
                _PYAV_MV_SUPPORTED = False
                return _detect_boundaries_fallback(video_path, sample_fps, threshold, min_gap)

            target_rate = max(1, int(stream.average_rate / sample_fps))
            frame_idx = 0
            mv_mags = []  # 每帧 MV 幅度均值

            for frame in container.decode(video=0):
                if frame_idx % target_rate == 0:
                    if hasattr(frame, 'side_data') and hasattr(frame.side_data, 'motion_vectors'):
                        mvs = frame.side_data.motion_vectors
                        if mvs:
                            mags = np.hypot(mvs["dst_x"].astype(float) - mvs["src_x"].astype(float),
                                            mvs["dst_y"].astype(float) - mvs["src_y"].astype(float))
                            mv_mags.append(float(np.mean(mags)))
                        else:
                            mv_mags.append(0.0)
                    else:
                        mv_mags.append(0.0)
                frame_idx += 1

            container.close()

            if len(mv_mags) < 2:
                return []

            # 场景边界检测：相邻 MV 幅度差 > threshold
            mags = np.array(mv_mags)
            diffs = np.abs(np.diff(mags))
            frame_period = target_rate / stream.average_rate
            times = [i * frame_period for i in range(len(mv_mags))]
            bounds = [times[i] for i in range(1, len(mv_mags)) if diffs[i - 1] > threshold]
            _PYAV_MV_SUPPORTED = True
            return _merge_bounds(bounds, min_gap, dur=float(times[-1]) if times else 0)

        except Exception as e:
            print(f"  ⚠ PyAV MV 检测失败，回退帧差方式: {e}")
            return _detect_boundaries_fallback(video_path, sample_fps, threshold, min_gap)

    return _detect_boundaries_fallback(video_path, sample_fps, threshold, min_gap)


def _detect_boundaries_fallback(video_path: str, sample_fps: float = 1.0,
                                 threshold: float = 0.4, min_gap: int = 2) -> List[float]:
    """帧差 fallback：每秒抽一帧，计算相邻帧的灰度差异均值，差 > threshold → 场景边界。"""
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(src_fps / sample_fps))
    prev_gray = None
    diffs = []
    times = []

    frame_i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_i % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev_gray is not None:
                diff = np.abs(gray - prev_gray).mean() / 255.0  # 归一化到 0-1
                diffs.append(diff)
                times.append(frame_i / src_fps)
            prev_gray = gray
        frame_i += 1

    cap.release()

    if not diffs:
        return []

    diffs_arr = np.array(diffs)
    # 自适应阈值：中位数 + 4·MAD（对整段静帧、连续快切都稳），夹在 [下限, 0.35]
    med = float(np.median(diffs_arr))
    mad = float(np.median(np.abs(diffs_arr - med)))
    lo = max(0.02, threshold * 0.125)   # threshold 默认 0.4 → 下限 0.05
    thresh = float(np.clip(med + 4.0 * mad, lo, 0.35))
    bounds = [times[i] for i in range(len(diffs_arr)) if diffs_arr[i] > thresh]
    return _merge_bounds(bounds, min_gap)


def _merge_bounds(bounds: List[float], min_gap: int, dur: float = 0) -> List[float]:
    """合并间隔 < min_gap 的边界，返回去重排序结果。"""
    if not bounds:
        return []
    merged = [bounds[0]]
    for b in bounds[1:]:
        if b - merged[-1] >= min_gap:
            merged.append(b)
    return merged


def classify_scenes_by_motion(video_path: str, sample_fps: float = 1.0,
                              boundaries: Optional[List[float]] = None) -> Dict[int, str]:
    """
    基于帧差的轻量场景类型分类（无需 PyAV，无需 MV）。

    Args:
        video_path: 视频文件路径
        sample_fps: 采样帧率
        boundaries: 已检测好的场景边界（秒）。传入则跳过重复的边界检测。

    Returns:
        {秒数: 场景类型} 映射（static / motion_low / motion_high / transition）
    """
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {}

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(src_fps / sample_fps))
    prev_gray = None
    result = {}
    frame_i = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_i % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
            sec = int(frame_i / src_fps)
            if prev_gray is not None:
                diff = float(np.abs(gray - prev_gray).mean())
                if diff < 1.0:
                    result[sec] = "static"
                elif diff < 4.0:
                    result[sec] = "motion_low"
                else:
                    result[sec] = "motion_high"
            prev_gray = gray
        frame_i += 1

    cap.release()

    # 标记场景边界处为 transition：只在该秒本来没有标签变化时补标记。
    # 标签变化本身就是边界信号，重复标记会把一个切点算成两个边界。
    bounds = boundaries if boundaries is not None else detect_scene_boundaries(video_path, sample_fps=1.0)
    for b in bounds:
        sec = int(b)
        if sec in result and sec > 0 and result.get(sec) == result.get(sec - 1):
            result[sec] = "transition"

    return result


# 场景类型 → 抽帧权重（transition/高运动更适合看，static 低优先）
SCENE_WEIGHTS = {
    "static": 0.6,
    "motion_low": 0.8,
    "motion_high": 1.0,
    "transition": 1.1,
}
DEFAULT_WEIGHT = 0.8


def labels_to_weights(labels: Dict[int, str], n_secs: Optional[int] = None,
                      default: float = DEFAULT_WEIGHT) -> np.ndarray:
    """
    逐秒场景标签 → 逐秒权重数组。

    Args:
        labels: {秒数: 场景类型}
        n_secs: 需要输出的秒数（不足补 default，超出截断）

    Returns:
        np.ndarray，长度 = n_secs（未给则 = 最大秒数 + 1）
    """
    if not labels:
        n = int(n_secs) if n_secs else 0
        return np.ones(n) * default

    if n_secs is None:
        n_secs = max(labels) + 1
    n_secs = int(n_secs)

    w = np.ones(n_secs) * default
    for sec, label in labels.items():
        s = int(sec)
        if 0 <= s < n_secs:
            w[s] = SCENE_WEIGHTS.get(label, default)
    return w


def write_scenes_csv(labels: Dict[int, str], path: str, duration: Optional[float] = None,
                     boundaries: Optional[List[float]] = None) -> int:
    """
    写 scenes.csv（`sec,scene` 逐秒标签，秒数连续，缺帧用上一标签补齐）。

    Returns:
        写入的秒数（行数）
    """
    if not labels:
        return 0

    n_secs = int(max(labels) + 1)
    if duration:
        n_secs = max(n_secs, int(duration) + 1)

    # A motion-label change is not necessarily a shot cut. Record the detector's
    # actual boundaries separately; legacy callers may still write the two-column format.
    boundary_secs = {int(round(b)) for b in boundaries} if boundaries is not None else None
    lines = ["sec,scene,boundary" if boundary_secs is not None else "sec,scene"]
    last = None
    for sec in range(n_secs):
        label = labels.get(sec)
        if label is None:
            label = last if last is not None else (labels.get(min(labels)) or "unknown")
        last = label
        suffix = f",{int(sec in boundary_secs)}" if boundary_secs is not None else ""
        lines.append(f"{sec},{label}{suffix}")

    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return n_secs


def analyze_scenes(video_path: str, sample_fps: float = 1.0) -> Dict:
    """
    拿到边界 + 逐秒标签 + 逐秒权重（encode 阶段的场景信号）。
    边界只检测一次，分类直接复用该结果，不重复检测。

    Returns:
        {"boundaries": [float], "labels": {sec: label}, "weights": np.ndarray,
         "n_boundaries": int, "distribution": {label: 秒数}}
    """
    bounds = detect_scene_boundaries(video_path, sample_fps=sample_fps)
    labels = classify_scenes_by_motion(video_path, sample_fps=sample_fps, boundaries=bounds)

    from collections import Counter
    weights = labels_to_weights(labels)
    return {
        "boundaries": [float(b) for b in bounds],
        "labels": labels,
        "weights": weights,
        "n_boundaries": len(bounds),
        "distribution": dict(Counter(labels.values())),
    }


class SceneClassifier:
    """
    兼容旧版 API（classify / boundaries / per_second / weights）的场景分类器。

    source 可以是视频文件（走真实的 MV + 帧差检测），
    也可以是 encode 产出的 mv.npz（旧调用方式，直接读运动矢量，无额外解码）。
    """

    def __init__(self, source: str, sample_fps: float = 1.0):
        self.source = Path(source)
        self.sample_fps = sample_fps
        self.orientation = "horizontal"
        self._bounds: List[float] = []
        self._labels: Dict[int, str] = {}
        self._loaded = False

    # ── 数据加载 ──
    def _load(self):
        if self._loaded:
            return
        if self.source.suffix.lower() == ".npz":
            self._load_from_mv()
        else:
            info = analyze_scenes(str(self.source), self.sample_fps)
            self._bounds = list(info["boundaries"])
            self._labels = dict(info["labels"])
        self._loaded = True

    def _load_from_mv(self):
        """从 mv.npz 直接推边界和标签（无视频解码）。"""
        try:
            with np.load(self.source, allow_pickle=False) as data:
                mv = data.get("motion_vectors")
                if mv is None:
                    return
                mv = np.asarray(mv, dtype=float)
                fps = float(data.get("fps", self.sample_fps) or self.sample_fps)
        except (OSError, ValueError, TypeError, KeyError) as e:
            print(f"  ⚠ 加载 MV 数据失败: {e}")
            return
        if mv.ndim > 1:
            mag = np.abs(mv).mean(axis=tuple(range(1, mv.ndim)))
        else:
            mag = np.abs(mv)
        if mag.size < 2:
            return
        per_frame_sec = 1.0 / fps if fps > 0 else 1.0

        # 边界：相邻幅度差（按采样率折算阈值）
        diff = np.abs(np.diff(mag))
        thresh = max(0.4, float(diff.mean() + 2 * diff.std())) if diff.size else 0.4
        raw = [i * per_frame_sec for i in range(1, len(mag)) if diff[i - 1] > thresh]
        self._bounds = _merge_bounds(raw, min_gap=2)

        # 标签：按幅度分档
        for i, m in enumerate(mag):
            sec = int(i * per_frame_sec)
            if m < 0.02:
                self._labels[sec] = "static"
            elif m < 0.1:
                self._labels[sec] = "motion_low"
            else:
                self._labels[sec] = "motion_high"
        for b in self._bounds:
            sec = int(b)
            if sec in self._labels:
                self._labels[sec] = "transition"

    # ── 旧版 API ──
    def classify(self, orientation: str = "horizontal", format_type: Optional[str] = None):
        """分类场景（旧 API：检测 + 打标签）。返回 self 便于链式调用。"""
        self.orientation = orientation
        self._load()
        return self

    def boundaries(self, min_gap: int = 2) -> set:
        """场景边界秒数集合（间隔 < min_gap 合并）。"""
        self._load()
        merged = _merge_bounds(self._bounds, min_gap=min_gap)
        return {int(round(b)) for b in merged}

    def per_second(self):
        """逐秒场景标签。"""
        self._load()
        import pandas as pd
        if not self._labels:
            return pd.Series(dtype=object)
        n = max(self._labels) + 1
        values = [self._labels.get(i, "unknown") for i in range(n)]
        return pd.Series(values, index=range(n), name="scene")

    def weights(self, format_type: str = "launch") -> np.ndarray:
        """逐秒抽帧权重（按场景类型）。"""
        self._load()
        return labels_to_weights(self._labels)

    def scene_info(self) -> Dict:
        """边界 + 标签 + 权重 + 分布。"""
        self._load()
        from collections import Counter
        return {
            "boundaries": list(self._bounds),
            "labels": dict(self._labels),
            "weights": labels_to_weights(self._labels),
            "n_boundaries": len(self._bounds),
            "distribution": dict(Counter(self._labels.values())),
        }


def get_scene_info(video_path: str) -> Dict:
    """
    获取视频场景信息（边界 + 分类 + 统计），供路由和抽帧策略使用。

    Returns:
        {
            "boundaries": [4.0, 12.5, ...],
            "n_boundaries": int,
            "scene_distribution": {"static": 40, "motion_low": 120, ...},
            "sample_fps": float,
            "duration": float
        }
    """
    info = analyze_scenes(video_path)   # 边界只检测一次
    bounds = info["boundaries"]
    scenes = info["labels"]
    from collections import Counter
    dist = Counter(scenes.values())
    # 时长（秒）
    cap_dist = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", video_path],
        capture_output=True, text=True, timeout=30, encoding="utf-8", errors="replace")
    dur = 0.0
    try:
        dur = float(json.loads(cap_dist.stdout)["format"]["duration"])
    except Exception:
        pass

    return {
        "boundaries": bounds,
        "n_boundaries": len(bounds),
        "scene_distribution": dict(dist),
        "duration": dur,
    }
