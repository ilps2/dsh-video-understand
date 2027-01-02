# dsh-video-understand

[![npm version](https://img.shields.io/npm/v/dsh-video-understand)](https://www.npmjs.com/package/dsh-video-understand)
[![GitHub stars](https://img.shields.io/github/stars/ilps2/dsh-video-understand)](https://github.com/ilps2/dsh-video-understand)

低成本视频理解插件：给 dsh agent 注册 `video_understand` 工具——B站链接 / BV 号 / 本地视频 → AVIS 本地视觉索引与时空压缩图 → 图片模型问答。轻量 Hybrid 路径仅需 FFmpeg / FFprobe + NumPy / xxhash / Pillow（URL 下载另需 yt-dlp），无需安装视觉或语音模型权重。旧 ASR、完整语义层（CLIP / YOLO）保留为按需扩展。

## 0.6.3：在使用前测评模型（DynamicVideoBench）

内置公开、可重复生成的动态反猜题测试。固定六项能力和题型，随机化具体答案；每批私有 seed，25 对反事实视频、50 段程序化视频、92 道视觉题。可选生成 8 道音频题（视觉测评不计音频题）。快速版保留每类一个完整反事实对（12 段 / 22 道视觉题 / 6 对）。不包含预生成视频、私有标准答案或模型权重。

在任意工作目录使用 npm CLI（也适用于 Windows PowerShell）：

```bash
# 缺少轻量 Python 依赖时显式安装；已有依赖可跳过
npx dsh-video-understand doctor --lite --fix
# 免费生成一批新视频与私有评分数据（默认 50 段；--quick 为 12 段）
npx dsh-video-understand benchmark generate --out ./dvb --quick
# 免费核验文件哈希、题数和无视频先验，不调用模型
npx dsh-video-understand benchmark test --dataset ./dvb
# 已在终端配置 DEEPSEEK_API_KEY 后，显式批准预计峰时预算 ¥0.5：
npx dsh-video-understand benchmark test --dataset ./dvb --out ./model-report --run --budget-cny 0.5
```

每次用新的生成目录，重复测试不同模型请保留同一数据集、使用不同报告目录。报告 `results.json` 包含严格/含暂定正确率、反事实配对、分类得分、弃答、无视频先验、实际模型可见时间点与引用覆盖、耗时、图片数、token、估算费用及每个正确答案成本。计分只在本地读取 `private/`；不要上传它。费用是估算而非服务商账单硬限额，缺少用量即停止，不自动重试。

默认使用生产路径支持的官方 DeepSeek Flash；也可使用独立实验适配器测试其他支持 OpenAI Chat Completions 图片输入的模型（需显式指定 HTTPS 端点、模型、峰时价格和独立 `AVIS_BENCHMARK_API_KEY`，不复用 DSH/DeepSeek 密钥）。实验结果不代表普通 DSH 插件已支持该模型，也不代表真实视频通用表现。详见 [评测说明与跨模型测试](experiments/dynamic_video_bench/README.md)。

## 0.6.2 版本速览（环境兼容修复）

- Windows 自动定位已安装的 Python、FFmpeg 和 FFprobe，即使 DSH Desktop 的 PATH 尚未刷新；支持 Python Launcher、WinGet 常见安装目录，macOS Homebrew 路径。
- 实际验证媒体工具能启动，在运行引擎和付费模型请求之前提示缺失项；只修正插件子进程 PATH，不更改系统 PATH。
- Windows 缺少系统组件时，可显式执行 `npx dsh-video-understand doctor --lite --fix --install-system-deps`。通过 WinGet 按提示确认安装，普通调用不会静默安装系统程序。
- Windows/Linux 跨平台各 188 项离线测试通过（[修复验证](https://github.com/ilps2/dsh-video-understand/actions/runs/52218221761)），DSH 工具注册和轻量环境测试通过。识别算法未变，本次没有新增付费模型精度测试，未对个人 Windows 实机的 WinGet 安装流程作保证。

[0.6.2 发布说明](https://github.com/ilps2/dsh-video-understand/releases/tag/v0.6.2) · [npm](https://www.npmjs.com/package/dsh-video-understand)

## 0.6.1 已验证的 AVIS 能力

- **174 KB npm 压缩包**，内含 AVIS 引擎，不含模型权重。
- 短视频使用单张 Time Atlas 时空压缩图，长视频（符合条件的 3–30 分钟横屏视频）采用分段总览定位及原始高清帧核验。
- 50 段新随机视频 / 92 道视觉题：严格正确率 **79.3% → 91.3%**。
- 一段独立 12 分 05 秒真实旅行视频的 10 道定向检索题：正确数 5 → 10，峰时费用估算 ¥0.0973 → ¥0.0330（下降约 66%）。小样本结果，不代表所有视频或所有题型。
- 显式启用轻量 Hybrid 后默认不启动 ASR、CLIP 或 YOLO；明确允许远程视觉后才向配置的模型服务发送所选图像，不传完整视频或原始音频。

[完整发布说明](https://github.com/ilps2/dsh-video-understand/releases/tag/v0.6.1) · [盲测记录](https://github.com/ilps2/dsh-video-understand/actions/runs/52208172621) · [npm](https://www.npmjs.com/package/dsh-video-understand)

## 安装

在对应 DSH 环境的终端安装：

```bash
# DSH Web profile
dsh plugin --profile web add dsh-video-understand
# DSH Desktop profile（Windows/macOS，使用 Desktop 自带 CLI）
dsh plugin --profile desktop add dsh-video-understand
# 普通 npm 安装（不代替 DSH 插件注册）
npm install dsh-video-understand
```

也可在 DSH Desktop 的插件页添加 npm 包 `dsh-video-understand` 并启用。指定版本时使用 `dsh-video-understand@0.6.3`。参考 [DSH 官方插件索引文档](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/guide/plugin-market.zh.md)。

**运行要求**：Python 3.9+、FFmpeg / FFprobe（插件会额外检测 Windows 常见安装位置及 Python Launcher、macOS Homebrew；无法找到时按下文安装）和配置好的图片模型 API key。macOS 可使用 `brew install ffmpeg`，Ubuntu 可使用 `sudo apt install ffmpeg`。插件按运行模式自动创建隔离环境（`.venv`，优先 `uv`，回退 `venv` + pip），安装相应依赖，不污染系统 Python。0.6.2 通过 Linux/Windows CI 及 DSH 工具注册测试；未声明所有 DSH Desktop/其他版本均经过完整实机验证。

### 环境自检

```bash
npx dsh-video-understand doctor --lite        # 轻量依赖自检
npx dsh-video-understand doctor --lite --fix  # 一键安装轻量依赖
```

Windows 如缺少 Python/FFmpeg 本体，可在 PowerShell 运行以下命令（需 Node.js/npm 与 WinGet，按系统安装提示确认）：

```powershell
npx dsh-video-understand doctor --lite --fix --install-system-deps
```

此显式选项仅对 Windows 缺失组件调用 WinGet；插件普通调用和普通 `--fix` **不会静默安装系统程序**。也可以手动执行（已有组件可跳过）：

```powershell
winget install --id Python.Python.3.12 --exact --source winget
winget install "FFmpeg (Essentials Build)" --exact --source winget
```

安装后关闭并重新打开 DSH/PowerShell；使用 `python --version`（或 `py -3 --version`）、`ffmpeg -version`、`ffprobe -version` 和轻量 doctor 核验。如 FFmpeg 是手工解压的便携版，设置 `VIDEO_UNDERSTAND_FFMPEG_DIR` 指向同时含 ffmpeg/ffprobe 的绝对目录。插件只修正自己启动的 Python 子进程 PATH；不会修改 Windows 全局 PATH。FFmpeg 和 FFprobe 会实际执行版本检测，不只检查文件是否存在。

若通过 npm/npx 在 DSH 之外运行 doctor，Python 库的隔离环境可能与 DSH 插件自己的 .venv 不同；DSH 首次调用仍会按请求模式补齐自己的依赖。

语音转写和完整语义层（torch/CLIP/YOLO 等）为按需扩展，不是轻量 Hybrid 的前置条件。

### DSH 社区插件市场

分类：工具与能力（视频理解与视觉检索）。[DSH Plugin Hub 收录页](https://dsh-plugin.org/plugins/ilps2/dsh-video-understand)。

本项目授权 [DSH Plugin](https://dsh-plugin.org/) 收录本仓库，并在该站展示插件信息。

## ⚠️ 数据流披露

AVIS 的视频解码、语音转写、场景与轨迹抽取均在本地进行。模型问答不是完全本地。

| 模式 | 数据流向 |
|---|---|
| `local_extract` | 仅抽取本地 AVIS，不调用远程问答/视觉模型 |
| `fully_local` | 不调用远程模型；当前未集成本地问答模型，返回 AVIS 并提示 |
| `remote_answer`（L0 默认） | 发送问题、转写与信息层至配置的 LLM，不上传帧 |
| `remote_visual`（明确请求 L1/L2 时默认） | 另允许选定 JPEG 帧发送至配置的模型服务，绝不上传整个视频或音频 |

显式 `privacyMode` / `--privacy-mode` 优先于级别。请核对所选模型服务的数据保留规则；插件不作服务商不存储/不训练的承诺。

## 环境变量

| 变量 | 必需 | 说明 |
|---|---|---|
| `LLM_API_KEY` | ✅* | LLM API 密钥（默认 MiMo：`sk-xxxxx`） |
| `LLM_API_URL` | ❌ | API endpoint（默认 `https://api.xiaomimimo.com/v1/chat/completions`） |
| `LLM_MODEL` | ❌ | 模型名（MiMo 默认 `mimo-v2.5`；DeepSeek 默认 `deepseek-flash`） |
| `DEEPSEEK_API_KEY` | ❌ | 官方 DeepSeek 密钥，自动配对官方端点和 Flash |
| `VLM_MODEL` | ❌ | 普通视觉模式可独立覆盖视觉模型 |
| `VIDEO_UNDERSTAND_PYTHON` | ❌ | Python 解释器路径（自动检测运行有效的 Python 3.9+） |
| `VIDEO_UNDERSTAND_FFMPEG_DIR` | ❌ | 同时包含 ffmpeg 与 ffprobe 的绝对目录；未设置自动定位 |
| `BILI_DOWNLOAD_SCRIPT` | ❌ | bilibili-downloader 脚本路径（下载 B站视频用） |

> \* 未设置 `LLM_API_KEY` 时，自动从 `~/.dsh/.credentials.yaml` 读取（普通模式优先 `XIAOMI_API_KEY`；证据 Agent 优先 `DEEPSEEK_API_KEY`）。一个 key 搞定。

## 工具

`video_understand(target, questions?, noDownload?, level?, window?, budgetCny?, hybrid?, evidenceAgent?, privacyMode?, buildLayer?)`

| 参数 | 类型 | 说明 |
|---|---|---|
| target | string | B站 URL / BV 号 / 本地视频绝对路径 |
| questions | string[] | 可选，自定义问题（默认 3 问） |
| noDownload | boolean | 本地文件置 true |
| level | string | `l0`(默认) / `l1`(+3-5帧VLM视觉摘要) / `l2`(+时间窗密集帧证据) |
| window | string | L2 时间窗，如 `10-30` 或秒数（auto=轨迹最活跃30s） |
| budgetCny | number | 预算（元）；普通模式仅视觉升级估算，Agent 模式为所有 API 调用的峰时保守估算限制 |
| buildLayer | boolean | 经用户同意后建完整 base+CLIP 层；复用缓存 |
| hybrid | boolean | 时空压缩图优先及按需关键帧复核；与 evidenceAgent 互斥，默认 false |
| evidenceAgent | boolean | 实验性 AVIS Evidence Agent，默认 false；使用官方 DeepSeek Flash |
| privacyMode | string | 数据流控制见上表 |

返回 JSON：`video / duration_s / token_compression_pct / cost_cny / answers[]`。

## 0.6.0 实验功能：AVIS Evidence Agent（DeepSeek Flash 1214）

官方 Flash 的图片输入与工具调用让 AVIS 从固定信息层升级为**问题驱动取证**：

```bash
# 配置 DEEPSEEK_API_KEY（不要将密钥提交到 Git）
python engine/understand_video.py ./video.mp4 --no-download --evidence-agent \
  --level l2 --privacy-mode remote_visual --budget-cny 0.15 \
  --ask "说了什么？" --ask "三轮车是什么颜色？" --json
```

DSH 参数示例：`{"target":"/path/video.mp4","questions":["说了什么？","车是什么颜色？"],"evidenceAgent":true,"level":"l2","privacyMode":"remote_visual","budgetCny":0.15}`。

- 每次最多 18 次工具调用、24 张发送帧/6 张每批、2 次最长 60 秒的本地补转写。字幕和轨迹检索并行，视觉请求合并；已有 CLIP 索引可提供候选时间点（没有索引不会自动安装/建层）。
- 稳定的 AVIS 采样索引置于问题前；全部字幕可检索，不再只取前 200 段。相同时间戳帧在同一次请求内复用，每张先低 detail，需要时再 high。完整语义层可通过 `--layer` 建立并跨请求复用。
- `answers[].evidence` 给出经验可核验的来源、时间和描述，缺少引用/视觉证据不会标记为已回答。抽样不代表连续发生。
- `usage` 汇总所有已返回的 input/cache-hit/cache-miss/output tokens，包括取证与最终回答；峰时/闲时价格估算采用 Flash 1214 官方单价。若请求没有 usage，标注计费不完整。
- 预算按峰时、未命中缓存和输入字节量保守预估，**非服务商硬限额**；可能提前停止，保留已知用量并报告证据不足。缓存命中以 API usage 为准，不保证。
- 目前保留 MiMo 普通模式，Agent 为明确选择；默认切换需先完成真模型 A/B。DeepSeek Flash 支持图像输入，不直接发送 MP4。

官方参考：[1214 更新](https://api-docs.deepseek.com/news/news261214/) · [图像](https://api-docs.deepseek.com/guides/vision/) · [工具调用](https://api-docs.deepseek.com/guides/tool_calls/) · [计费](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)。

### Hybrid：时空压缩图优先的轻量视频理解

AVIS 的定位是利用图片模型理解视频，而不是依赖原生视频输入。原生视频 API 仅作为外部成本、延迟、准确率对照。首个 Hybrid 适配器是官方 DeepSeek Flash；保留原有 MiMo 普通模式以及 Evidence Agent，其他图像模型需验证后接入。

**轻量本地 MP4 模式不需要安装任何视觉/语音模型权重**。已有 Python 3.9+、FFmpeg / FFprobe 即可：

```bash
python -m pip install -r engine/requirements-lite.txt  # NumPy + xxhash + Pillow（仅渲染）
python engine/understand_video.py ./video.mp4 --no-download --hybrid \
  --level l2 --privacy-mode remote_visual --budget-cny 0.15 \
  --ask "有几个不同物体出现？" --ask "屏幕显示的代码是什么？" --json
```

DSH：`{"target":"video.mp4","questions":["有几个不同物体出现？"],"hybrid":true,"level":"l2","privacyMode":"remote_visual","budgetCny":0.15}`。插件按调用的模式懒安装依赖；本地 Hybrid 使用 lite，URL 才增加 yt-dlp；`hybridAsr:true` / `--hybrid-asr` 显式启用可选 ASR 扩展（可能下载语音权重）。需要旧模式或完整语义层时才使用对应完整依赖；默认 Hybrid 不提示构建 CLIP；npm 包不再内含 YOLO 权重，高级轨迹语义标签可通过环境变量 `AVIS_YOLO_MODEL` 指向自行准备的可选权重。可使用 `npx dsh-video-understand doctor --lite --fix` 安装轻量环境。

- 在明确允许视觉上传的 Hybrid 路径，符合条件的横屏短/中长视频（≤180 秒、未指定独立时间窗）默认使用 **Time Atlas 时空压缩图**：FFmpeg + NumPy 低分辨率扫描，场景背景、去重后的真实局部画面、时间/出现段数、近似轨迹汇集为一张图；Pillow 仅负责渲染，不需要视觉权重。最多 6 fps / 720 样本，不适配画面、指定时间窗、音频/混合问题则走已有轻量事件索引路径。超过180秒且不超过1800秒的横屏视频、局部视觉事实/文字检索问题使用分段 Atlas 两级定位：一次≤2400样本低分辨率扫描，按场景变化附近切段，每段筛选≤4个不重复的代表状态，合并≤4张总览图；模型仅返回候选图块编号，本地校验后最多两轮上传原始高清画面核验（每轮≤6张）。总览仅定位，不作为答案证据；全片计数、缺失、全局时序、超长或明确时间窗仍走轻量回退。明确的采样不足不是完整视频证据。
- 显式读取/小字/序列号等精细文字问题首轮附加最多两张原分辨率（长边上限 1800）全图/局部高清图；其他问题仅发送一张 Atlas。只有模型仍不确定、缺少实际时间边界或只有单时刻证据时才进行最多六张图（含原Atlas）的定向复核，同次运行共享本地候选索引。
- 计数/追踪问题使用局部背景差分、连通区域和颜色/速度关联；紧凑轨迹时间与坐标、可见线候选及过线假设辅助模型，不把运动片段等同真实对象身份或最终数量。不能可靠处理动态镜头、严重遮挡或任意相似对象时，应保留证据不足。
- 未匹配的视觉证据、过长/复杂视频或 Atlas 本地生成失败时保留原 Hybrid 逻辑（8 张初筛，最多 24 张图）；明确的时间窗不扩展；一旦发起模型调用则不会因错误自动重跑付费路径。
- 模型输出简明答案及可见样本时间戳，插件在本地映射证据 ID，拒绝不存在的时间引用。通用问题与事实需要可核验实际图像引用；序列、计数和运动缺少完整多时刻证据时保留明确标记的暂定回答。局部图和轨迹不能作为未观察时间段的证明。重复视频的传统轻量索引可以复用小型 JSON 缓存；Atlas 图在一次运行内生成和清理，不写入长期图像缓存。
- 默认不启动 ASR、CLIP、YOLO、不发外部图搜请求。需要语音证据时明确开启可选 ASR；不上传完整 MP4 或原始音频。
- 各轮共用峰时估算预算、实际 API usage，缺用量时停止补帧。输出 `avis.metadata.hybrid` 含本地扫描、候选数、轮次、题目和上传帧时间。
- 时间证据按题型核验：要确认首次出现/消失的时间需实际可见的前后样本夹住边界；否则有附近观测才给出时间估计。事件顺序可用模型引用的真实时刻与本地像素变化相互佐证，无需强制额外事件描述；仅比较共同可见源区域，或两个局部图均相对同场景更早的实际全图发生变化。未显示、重复/近似状态及不同场景的无关局部图不作为独立事件证据。时间估计仅在共享真实样本且差异不超过采样间隔时保留为暂定，不冒充精确时间。只有抽样证据，不能证明所有未观察时刻。补帧按候选边界优先成组选择，保留原 Atlas 供复核，候选答案不自动成为最终答案。原帧时间读取 FFmpeg 输出 PTS。
- **答案与证据充分性分离**：`answer_status=answered / evidence_quality=supported` 表示实际引用及相应证据结构符合要求（不代表独立语义核验）；`partially_answered / partial` 保留真实画面支持的暂定答案和 `evidence_note`，仅凭邻近抽样的时间估计不冒充精确值；`insufficient_evidence / insufficient` 则不输出无依据的猜测。模型明确弃答、没有实际画面、时间远离引用、不能证实全程缺失或复核冲突均不强行回答。两轮同一候选可复用仍可见的真实 Atlas 证据；仅缺语义描述格式不额外付费补帧。DSH 工具显示暂定标记，自动化下游不得把部分回答当作已确认事实。统计时分别比较严格正确率和包含暂定回答的候选正确率。
- `avis.metadata.hybrid.evidence_diagnostics` 记录首轮/复核/最终原因码、匹配时间数量及是否提出补帧，不记录候选答案正文；区分模型主动弃答、时间引用无效、边界未被夹住、缺少不同事件观察、预算/调用中止等情况。
- 离线诊断：`python experiments/benchmark_event_locator.py --dataset /path/to/DynamicVideoBench50/dataset`，比较固定帧、旧定位和新版定位的标注区间覆盖率，不向模型提供答案、不调用任何 API。覆盖率不是模型准确率。
- 真模型对照：`python experiments/benchmark_hybrid_dvb.py --dataset /path/to/DynamicVideoBench50/dataset` 默认仅验证题库；显式添加 `--run --budget-cny 3` 才调用模型（同一批92道视觉题，固定8/24帧与 Hybrid、端到端时延与费用）。只有准确率和每正确题成本的真实对照才能证明优势。此前单图实验：50段92道程序化视觉题，Atlas 91.3%、2.12秒、¥0.083 闲时估算，Lite Hybrid 87.0%、4.39秒、¥0.409；[可复查实验](https://github.com/ilps2/dsh-video-understand/actions/runs/52077580708)。此结果仅为程序化合成视频，不是通用真实视频保证。

### 0.6.1 实测与适用范围

以下均使用官方 DeepSeek Flash 图片输入，比较正式 0.6.0 与新版本的同视频同问题；费用为按量估计，不是服务商硬限额。合成测试为 14–105 秒视频，检验短/中时长 Time Atlas 的回归，实际长视频则走分段 Atlas。两种测试不得混为一谈。

| 指标 | 0.6.0 | 0.6.1 |
|---|---:|---:|
| 50段新随机视频，92题严格正确 | 73/92 (79.3%) | 84/92 (91.3%) |
| 含暂定正确 | 73/92 | 90/92 (97.8%) |
| 确认错误 / 真正弃答 | 5 / 14 | 0 / 2 |
| 反事实双题均正确（严格） | 19/25 | 23/25 |
| 全部事件标注区间覆盖 | 68/90 | 82/90 |
| 平均端到端耗时 | 2.73s | 2.92s |
| 峰时总成本估算 | ¥0.248 | ¥0.301 |
| 12分05秒独立真实视频，定向检索 | 5/10 | 10/10 |
| 该真实视频精确画面证据（人工核验） | 4/10 | 9/10 |
| 该真实视频平均每5题耗时 | 23.93s | 21.67s |
| 该真实视频峰时总成本估算 | ¥0.0973 | ¥0.0330 |

[50段随机盲测记录](https://github.com/ilps2/dsh-video-understand/actions/runs/52208172621)。合成题中两个不存在事件问题均保守弃答（旧版答对），瞬时事件一题及顺序五题答对但仅标记暂定。真实视频测试仅两段同类旅行视频、检索题样本小；一次准确的事实答案也可能引用相近但不完全匹配的镜头。不能据此承诺所有视频、题型或原生视频模型对照的表现。

### 可复现基准

`python experiments/benchmark_evidence_agent.py --out ./bench` 生成两段 12 秒合成视频及十问标准答案，不调用 API（需要 ffmpeg 含 drawtext / flite）。配置官方 DeepSeek key 和本地 Whisper tiny 权重后，显式添加 `--run --budget-cny 0.15` 才运行 8 次付费对照（两视频 × 固定六帧/主动取证 × 冷/重复问答）。两者共用本地 AVIS、模型和预算，输出分问题答案/时间戳、关键词命中指标、全部 API usage、帧数、耗时、成本估算；需人工核验准确率，不能把供应商缓存控制或词匹配当真实准确率。固定六帧是受控实验基线，不是 0.5.4 的逐行重放；旧动态流程可使用明确授权视觉上传的 `--legacy-baseline --privacy-mode remote_visual` 作补充比较，其旧版计费不完整。

## 结构

```
dsh-video-understand/
├── package.json
├── cordis.patch.yml
├── dsh/
│   └── index.js          # host 端：注册 video_understand 工具
├── engine/               # Python 引擎（核心层 + 可选语义层依赖）
│   ├── understand_video.py
│   ├── avis.py
│   ├── visual_level.py
│   ├── frame_prep.py
│   └── livestream-highlight/
│       └── asr.py
└── skills/
    └── video-understand/SKILL.md
```

## 分级实测（2026-08）

| 层级 | 内容 | 数据流向 | 成本（估算*） |
|---|---|---|---|
| L0 信息层 | ASR+场景+轨迹+YOLO → 摘要/问答 | 本地抽取 + 云端文本 | 仅 LLM 文本成本 |
| L1 视觉级 | 3-5 帧 VLM → 颜色/姿态/衣着 | MiMo API | +数帧 VLM 成本 |
| L2 证据级 | 时间窗密集帧 → 时间线 | MiMo API | 按窗长 |

> \* 成本按 `engine/understand_video.py` 的价格常量估算（可配置输入），实际随厂商定价变化，非测量承诺。详见 [docs/blog-视频理解性价比实验](docs/blog-视频理解性价比实验-2026-08-20.md)（方法 + 实测）。

实测：电影解说 L1 补出「白色立领衬衫/神情凝重/暗色调诊室」（L0 完全给不出）；舞蹈 L2 逐帧「头部转 15-20°→45°、口型开口→闭合→微笑」。

## 设计背景

本插件的核心目标是**低成本视频理解**：用本地索引和时空压缩图代替无差别逐帧上传，减少图片模型调用的证据量；实际 token 和成本取决于视频、问题、路由与模型定价。

- **LLM 选型**：最初选用 DeepSeek v4 Flash 因其性价比最优；近期调价后已迁移至 MiMo，持续追踪成本效益比
- **视觉级（L1/L2）**：DeepSeek Flash 1214 支持图片输入，可与 MiMo 作为可选视觉服务；仍通过 AVIS 本地定位来减少上传帧

## 原理

引擎把视频压缩成**信息层**（ASR 转写 + 场景结构 + 运动对象轨迹 + YOLO 语义，约 1k token）再喂 LLM；同一视频重复理解时信息层缓存复用（内容哈希，二次提问跳过 ASR）。成本与 token 对比的具体测量见 [docs/blog-视频理解性价比实验](docs/blog-视频理解性价比实验-2026-08-20.md)。

## License

MIT
