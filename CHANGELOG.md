# Changelog

## 0.6.3 (2027-01-03)
- feat(benchmark): bundle DynamicVideoBench v0.2 generator, scorer, no-video prior and release comparison with optional npm CLI. Full 50 clips/92 visual questions/25 pairs or quick 12/22/6; fresh private seeds, hash verification and visual-only generation without flite. No media or private answers in package.
- feat(benchmark): opt-in model evaluation with estimated peak budget, strict/tentative scoring, pair/category metrics, latency, tokens and per-correct-answer cost; default official DeepSeek Flash, separately configured experimental OpenAI-compatible benchmark adapter (not new DSH runtime support). No model API calls by default.
- fix(benchmark): distinguish actual model-visible timestamps from approximate state labels; match distinct observations to required event groups, support alternative occurrences, mark unavailable provenance unknown; citation coverage is not semantic proof.
- test: integrate offline benchmark unit, real quick generation and npm file checks into existing Linux/Windows CI. No change to production visual algorithm or new paid accuracy claim.

## 0.6.2 (2026-12-28)
- fix(runtime): validate Python 3.9+, skip Windows Store aliases, recover registered Windows interpreters and common WinGet/Homebrew paths; probe both media binaries at DSH tool execution and supply repaired subprocess PATH without modifying system settings.
- fix(doctor): distinguish missing system executables from Python libraries; add explicit Windows `--fix --install-system-deps` via interactive WinGet, report failing checks even when dependency repair fails, keep lite mode model-free, and test Windows-style stale PATH and actual host-to-Python invocation offline.
- test: Windows and Linux each passed 188 tests, including offline DSH host-to-Python media preflight; Node registration and isolated lite CI passed. [PR validation](https://github.com/ilps2/dsh-video-understand/actions/runs/52218221761). No change to video evidence/answer algorithms or model evaluation costs.

## 0.6.1 (2026-12-28)
- feat(segmented-atlas): bounded two-stage, question-guided visual fact/OCR retrieval for eligible landscape videos >180s and ≤1800s. Select diverse representative states per segment and locate via compact overview images, then verify original frames at decoded source PTS. Overview images are locators, not answer evidence. No model weights or entire video/audio uploads; unsupported modes retain the established Hybrid fallback.
- fix(atlas): verify actual before/after temporal observations, compare shared visible source pixels, preserve valid candidates for bounded review, and use decoded source PTS rather than requested seek timestamps.
- feat(evidence): distinguish `answered/supported`, `partially_answered/partial` (explicitly tentative), and `insufficient_evidence/insufficient`; retain evidence notes and diagnostics without exposing raw intermediate answers. Supported indicates valid evidence structure, not independently verified semantics.
- test: fresh, paired 50-clip/92-question synthetic visual regression vs 0.6.0: confirmed correct 73/92 → 84/92; correct including tentative 90/92; confirmed wrong 5 → 0; true abstentions 14 → 2, both absence-control questions. Paired strict 19/25 → 23/25. Mean wall time 2.73s → 2.92s, peak estimated total CNY 0.248 → 0.301, [run](https://github.com/ilps2/dsh-video-understand/actions/runs/52208172621). These 14–105s clips test short/mid-duration regression, not the >180s segmented route.
- test: on a separate 12m05s travel video, localized fact retrieval 5/10 → 10/10, manually verified exact visual evidence 4/10 → 9/10, mean end-to-end time 23.93s → 21.67s, total peak estimated cost CNY 0.0973 → 0.0330. Small, same-genre sample; not a universal performance guarantee. Absence, global counts and causal order across long videos remain out of scope for segmented Atlas.

## 0.6.0 (2026-12-27)
- feat(atlas): Time Atlas first for eligible visual Hybrid requests; one compressed multi-time image, up-front precise OCR crops, structured motion-fragment and boundary hypotheses, shared index and only unresolved-question review. No neural weights; Pillow only for layout.
- feat(lite): NumPy + FFmpeg regional novelty/event index, lightweight motion fragments and line-crossing candidates, grouped review and OCR crop evidence, small cached metadata only, optional ASR/URL dependency profiles.
- feat(hybrid): opt-in lightweight local event locator, up to eight screening images and bounded question-specific review, timestamp evidence, visual-only ASR bypass, shared cost meter, and offline locator coverage benchmark.
- feat(agent): opt-in DeepSeek Flash 1214 evidence tool loop, timestamped citations, parallel subtitle/track search, CLIP candidates, bounded local retranscription and low/high frame inspection.
- feat(accounting): aggregate token usage and cache hits, peak/off-peak estimates, conservative API budget guard.
- fix(privacy): explicit data-flow policies; no cloud model in local-only modes; no image upload in remote_answer.
- fix(engine): share provider config, handle silent clips/BV downloads, reuse validated cached semantic layer before extraction.
- test: offline mocked API protocol, real JPEG extraction, malformed/unavailable evidence, privacy, budget, cache reuse and CLI tests. Independent synthetic blind comparisons completed; real-world generalization remains to be validated.

## 0.5.4 (2026-12-27)
- fix(scenes): **encode 阶段必崩的 ImportError**——`engine/avis.py` 的两处
  `from scene_classifier import SceneClassifier` 在 scene_classifier 重构成函数式 API
  （`detect_scene_boundaries` / `classify_scenes_by_motion`）之后就没有对应类了，
  `avis encode` / 语义层构建 / `avis clip` 全部在 ASR 已经把整段音频跑完之后才炸。
  现在 `scene_classifier` 补回 `SceneClassifier` 兼容类（source 可以是视频，也可以是
  旧的 `mv.npz`），新增 `analyze_scenes()` 一次取得边界 + 逐秒标签 + 逐秒权重，
  `avis.encode` 与 `avis.clip` 改用新 API。
- fix(scenes): 场景信号不再以 MV 提取成功为前提（MV 只影响抽帧策略）。此前 `has_mv`
  为假时 `scenes.csv` 干脆不写，信息层也就没有结构段。
- fix(scenes): PyAV ≥14 不再暴露 `stream.side_data_type`，MV 路径每次都抛
  AttributeError 并打印告警后回退帧差。现在探测一次即降级（同一进程内不再重试、
  不再刷屏）。
- fix(scenes): 帧差 fallback 的阈值（`max(0.4, mean+2σ)`）把 40% 归一化帧差当门槛，
  实际几乎检不出任何切点。改为稳健阈值 `median + 4·MAD`（夹在 `[0.05, 0.35]`），
  并修掉首个 diff 被跳过的 off-by-one。
- fix(scenes): `transition` 只在该秒本来没有标签变化时补标记——否则一个切点会被
  算成两个边界（`scene-switch-5s.mp4` 曾报 3 个边界，实际 1 个）。首个采样秒不再
  伪造 `motion_low` 标签。
- refactor(scenes): 抽出 `scene_boundaries_from_csv()`，`build_fused_prompt` 与
  `clip_from_avis` 共用同一套边界口径（manifest 与信息层的边界数不再一个 1 一个 2）。
- test: 新增 `test/test_scene_classifier.py`（11 用例）覆盖兼容类（视频/npz 两种 source）、
  硬切检出、静帧无假阳性、权重对齐、scenes.csv 往返解析。
- fix(doctor): 核心依赖检查补上 `pandas`——`engine/scene_classifier.py` 一 import 就用到它，
  缺了它 encode 阶段会在 ASR 已经跑完整段之后才崩，而 doctor 当时只查 faster-whisper / opencv。
  修复提示也据此给出 `pip install ... pandas`。
- fix(render): 工具头部把规整后的 `{ path }` 也算进标签——execute() 会把旧引擎的
  basename 字符串包成 `{ path, title, duration_s }`，而 render 只认 `local_path`/`source`，
  于是每条跑通的旧引擎结果都显示成 "🎬 unknown video"。
- test(self-test): `node dsh/index.js --self-test` 现在先做 schema 子集检查，装了
  `@deepseek-ai/dsh-tools`（或给了 `DSH_TOOLS=<目录>`）时用 harness 自己的
  `assertSupportedJsonSchema` / `validateJsonSchemaValue` 复核。此前 type 数组让
  `ctx.tools.register()` 抛错、被本文件的 catch 吞掉，工具对模型完全不可见，而 self-test 只验
  render 所以照样通过。
- fix(cache): CLIP 检索 JSON 序列化、内容哈希语义层与依赖（PR #6）。
- fix(cache): 按内容哈希和层级独立复用，不再因 tiny/base_clip 交替访问重复构建；验证实际 transcript、timeline、manifest 与 CLIP 索引，残缺层不算命中。
- fix(scenes): 显式保存真实切点，与运动标签分离；旧 CSV 按秒数解析；禁止加载 pickled NPZ。
- test: 增加缓存交替、残缺缓存、CLIP 序列化、真实切点、旧 CSV 及安全加载回归测试。

## 0.5.2 (2026-08-20)
- fix(security): **key/URL 配对缺陷**——`DEEPSEEK_API_KEY` 此前会发往默认的 `api.xiaomimimo.com`（mimo-v2.5）。三个配置加载点（stages.py / understand_video.py / visual_level.py）统一为配对逻辑：LLM_API_KEY 显式覆盖照用其 URL；DEEPSEEK_API_KEY 未设 LLM_API_URL 时配对 DeepSeek 端点与 deepseek-chat；credentials 文件 fallback 保持各自配对。规则：一把 key 绝不发往不是为它选定的主机。（PR #1204 审阅意见）
- fix(entry): 对外条目删除不可验证的三个数字（token 压缩 99.95%+ / 单视频 ~0.006 元 / 重复理解 ~1/20 成本）——README 顶部、package.json description、SKILL.md description、dsh/index.js 工具描述改为"它做什么"；成本测量保留在 docs/blog（含方法）。（PR #1204 审阅意见）
- test: 新增 TestLLMConfigPairing 4 用例（env 三场景 + credentials fallback），pytest fixture 隔离环境防污染

## 0.5.1 (2026-08-20)
- feat: **动态问题路由分层 v0.4**（`engine/router.py`）——视频类型做先验 + 问题意图决定入口 + 证据质量决定升级 + 隐私/预算决定上限
  - `classify_question`：15 类问题意图（规则优先，零模型成本）
  - `choose`：最终路由（意图/证据/隐私/预算四输入），`speech_dense` 不再限制视觉能力
  - `evidence_score`：已有证据充足度评估（or 型源任一命中即够）
  - `split_question`：复杂问题拆解（运动定位 + 视觉确认子任务）
- feat: **L1 obj_tracks 作为 L2 注意力引导器**——轨迹活跃窗口 → L2 只抽窗口帧
- feat: **预算上限 `--budget-cny`**——视觉成本估算超预算自动拦截 L2 降级 L0/L1
- feat: **语义层中间件**——`--layer` 建完整层（base 转写 + CLIP），建层后任何问题直接查层回答（`answered_from_layer`），文本问题 0 帧
- feat: 关键词定位别名表（ASR 误转：夏娃→下瓦/旨女儿），解说词滞后画面时窗口尾段 +5s 扩展
- feat: unknown class 拆分 `motion_confidence`/`class_confidence`（轨迹可信、类别不确定）
- fix: `answer_from_layer` visual_notes 未写回 ctx.avis → 结果缺视觉描述；assemble_result avis 补 `visual_notes` 输出
- fix: Node OUTPUT_SCHEMA.video string→object（Python 0.5.0 新格式），render 兼容双格式，`--l2-window`→`--window`
- perf: transcribe 内容寻址缓存（同一视频二次提问跳过 ASR，45s→0s）
- test: 103 passed（router 29 + 定位辅助 + 别名 + 预算）

## 0.5.0 (2026-08-20)
- feat: 首次调用自动创建插件内 `.venv` 并安装核心依赖（优先 uv，回退 venv+pip 清华镜像）——装完即用，零手动命令，不污染系统 Python
- feat: `npx dsh-video-understand doctor` 环境自检（Python/ffmpeg/yt-dlp/pip 依赖/API key/模型缓存），逐项给出修复命令，支持 `--fix` 一键修复与 `--json` 输出
- feat: 分层 requirements——L0 核心 ~300MB；语义层（torch/CLIP/YOLO ~2GB）可选，建层时再装
- fix: `detectPython()` 删除硬编码 macOS framework 路径，跨平台（env → 插件 .venv → 系统 python）
- fix: 补上 `package.json` 引用但缺失的 `engine/requirements.txt`（此前装完即报 ModuleNotFoundError）
- docs: SKILL.md 删除 live-clip 陈旧引用；新增 `experiments/` 对照实验（信息层 vs 字幕基线 vs 抽帧基线）

## 0.4.0 (2026-08-19)
- feat: 默认使用 MiMo v2.5（全模态推理模型），一个 API key 搞定
- feat: 自动从 `~/.dsh/.credentials.yaml` 读取 API key（无需手动配置环境变量）
- feat: 支持 B站 bangumi/番剧链接（直接走 yt-dlp，无需 BV 号）
- feat: Python 自动检测（优先 Framework 3.13 有依赖的版本）
- fix: MiMo v2.5 推理模型 max_tokens 调优（避免推理耗尽导致空内容）
- perf: LLM 调用 max_tokens 提升（locate 600 / keywords 400 / quality 300 / answer 1200）

## 0.1.1 (2026-08-17)
- feat: `video_understand` tool supports L1/L2 visual levels (`level`/`window` params) — on-demand frame sampling + qwen3-vl-flash, +0.0005 CNY for frame-level details
- test: tool registration + schema self-test (mock ctx)
- ci: run self-test on push/PR

## 0.1.0 (2026-08-17)
- feat: `video_understand` tool — Bilibili link / BV / local video → AVIS info layer → summary + Q&A
- token compression 99.95%+ vs frame sampling; ~0.006 CNY/video; repeat understanding ~1/20 via prompt cache
