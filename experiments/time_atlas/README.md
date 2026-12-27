# Time Atlas (experimental)

One composite image per video: original sampled scene backgrounds and cropped states (deduplicated approximately by location and pixels), sampled seconds/run count, motion-fragment paths. These are not confirmed semantic IDs or counts. FFmpeg + NumPy scanning and Pillow layout, no neural weights. Exact timestamp/crop coverage is not semantic accuracy. Current implementation scans bounded 6 fps/720 samples; no whole-video upload. Compare on a fresh randomized 50-video / 92 visual-question set with the unchanged Lite Hybrid baseline. A/B rotation; no paid runs without explicit --run, authorized cap, and existing test credentials. Keep gold and seed private. 

`python experiments/time_atlas/atlas.py video.mp4 atlas.jpg --duration 16`

Offline `python experiments/time_atlas/evaluate.py /path/to/dataset /path/to/output`. Real model experiment is isolated, not a product dependency or merge candidate.
