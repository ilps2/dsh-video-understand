"""Local, question-independent temporal candidates. No remote calls, no model weights.

Motion scores are locators, not evidence of object counts or identity.
"""
import math
import subprocess
import time

SCAN_FPS = 4
MAX_SCAN_FRAMES = 6000
WIDTH, HEIGHT = 96, 48
MAX_SCAN_SECONDS = 45


def uniform(start, end, n):
    return [start + (end-start)*(i+.5)/n for i in range(n)] if n and end > start else []


def scan_events(video, start, end):
    """Locate localized changes, including short flashes and small text regions.
    Bounded low-resolution RGB decode; return candidates only, never raw video.
    """
    import numpy as np
    duration = end-start
    if duration <= 0:
        return [], 0, 0
    rate = min(SCAN_FPS, MAX_SCAN_FRAMES/duration)
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(video),
           "-t", str(duration), "-an", "-sn", "-vf",
           f"fps={rate:.8f},scale={WIDTH}:{HEIGHT}:flags=area,format=rgb24",
           "-frames:v", str(MAX_SCAN_FRAMES), "-threads", "1", "-f", "rawvideo", "pipe:1"]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                       timeout=MAX_SCAN_SECONDS, check=True)
    size = WIDTH*HEIGHT*3
    n = len(p.stdout)//size
    if n < 2:
        return [], n, rate
    frames = np.frombuffer(p.stdout[:n*size], dtype=np.uint8).reshape(n, HEIGHT, WIDTH, 3)
    scored = []
    for i in range(1, n):
        delta = np.abs(frames[i].astype(np.int16)-frames[i-1].astype(np.int16))
        # A tiny salient change should not vanish in the full-screen average.
        tiles = delta.reshape(HEIGHT//8,8,WIDTH//8,8,3).mean(axis=(1,3,4))
        score = float(.65*tiles.max()+.35*delta.mean())
        scored.append(score)
    med = float(np.median(scored))
    mad = float(np.median(np.abs(np.asarray(scored)-med)))
    threshold = max(4, med + 2*mad)
    events = [(start+i/rate, s) for i,s in enumerate(scored,1) if s >= threshold]
    # Keep transitions across the timeline rather than the most turbulent scene only.
    # NMS still keeps both the appearance and later disappearance of sustained events.
    selected = []
    for t,s in sorted(events, key=lambda x:(-x[1],x[0])):
        if all(abs(t-prev) >= max(.24, .75/rate) for prev,_ in selected):
            selected.append((t,s))
        if len(selected)>=128:
            break
    return sorted(selected), n, rate


def select_times(start, end, events, rate, limit, existing=(), hints=(), initial=False):
    """Mix deterministic timeline coverage with change brackets; prioritize new times."""
    if end <= start or limit<=0:
        return []
    occupied = {round(t,1) for t in existing}
    chosen = []
    def add(t):
        t=round(float(t),1)
        if math.isfinite(t) and start <= t < end and t not in occupied:
            occupied.add(t); chosen.append(t)
    # Round 1: half uniform; round 2: targeted, with a fallback coverage budget.
    base = max(1,limit//2) if initial else 0
    for t in uniform(start,end,base):
        add(t)
    for t in hints:
        if len(chosen)>=limit:break
        add(t)
    ranked=sorted(events,key=lambda x:(-x[1],x[0]))
    # Include both sides of transitions; initial ranking favors the new frame.
    step = min(1.0, 1/max(rate,.01))
    for t,_ in ranked:
        for v in ((t,t-step) if initial else (t-step,t,t+step)):
            if len(chosen)>=limit:break
            add(v)
        if len(chosen)>=limit:break
    for t in uniform(start,end,max(limit*3,8)):
        if len(chosen)>=limit:break
        add(t)
    return sorted(chosen[:limit])
