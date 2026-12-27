# dsh-video-understand

[![npm version](https://img.shields.io/npm/v/dsh-video-understand)](https://www.npmjs.com/package/dsh-video-understand)
[![GitHub stars](https://img.shields.io/github/stars/ilps2/dsh-video-understand)](https://github.com/ilps2/dsh-video-understand)

低成本视频理解插件：给 dsh agent 注册 `video_understand` 工具——B站链接 / BV 号 / 本地视频 → AVIS 信息层（ASR 转写 + 场景结构 + 运动对象轨迹 + YOLO 语义）→ 摘要+问答。采用 Python 引擎：核心层需 faster-whisper / opencv / yt-dlp（约 200-300MB），可选语义层另需约 2GB 的 torch / transformers / ultralytics，内置 doctor --fix 一键建 venv 并装齐两者。

## 安装

```bash
# npm 安装
npm install dsh-video-understand

# 或 dsh plugin add dsh-video-understand
```

**装完即用**：首次调用 `video_understand` 时自动创建插件本地隔离环境（`.venv`）并安装核心依赖（优先 `uv`，回退 `venv`+pip 清华镜像）——无需手动执行任何命令，不污染系统 Python。

**引擎已内含**，无需额外克隆外部仓库。

### 环境自检

```bash
npx dsh-video-understand doctor        # 逐项检测 + 给出修复命令
npx dsh-video-understand doctor --fix  # 一键自动修复（建环境 + 装依赖）
```

前置条件仅两个：`ffmpeg`（macOS `brew install ffmpeg` / Ubuntu `sudo apt install ffmpeg`）和一个 LLM API key（见下表）。语义层依赖（torch/CLIP/YOLO，约 2GB）为可选，仅建完整语义层时再装：`pip install -r engine/requirements-layer.txt`。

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
| `VIDEO_UNDERSTAND_PYTHON` | ❌ | Python 解释器路径（自动检测有依赖的 Python） |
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
| hybrid | boolean | 实验性低成本初筛及自适应关键帧复核；与 evidenceAgent 互斥，默认 false |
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

### 实验性 Hybrid：面向图片模型的低成本视频理解

AVIS 的定位是利用图片模型理解视频，而不是依赖原生视频输入。原生视频 API 仅作为外部成本、延迟和准确率对照。首个 Hybrid 适配器是官方 DeepSeek Flash；原有 MiMo 普通模式及 Evidence Agent 保留，其他图像模型需要独立验证协议和计费再接入。

```bash
python engine/understand_video.py ./video.mp4 --no-download --hybrid \
  --level l2 --privacy-mode remote_visual --budget-cny 0.15 \
  --ask "有几个不同物体出现？" --ask "屏幕显示的代码是什么？" --json
```

DSH：`{"target":"video.mp4","questions":["有几个不同物体出现？"],"hybrid":true,"level":"l2","privacyMode":"remote_visual","budgetCny":0.15}`。

- 本地降采样扫描局部 RGB 变化（最多 4 fps、6000 张低分辨率样本、45 秒超时），检测短暂变化，结合已有场景/对象轨迹候选。候选不是语义证据。
- 初筛最多 8 帧，普通问题只需一次模型请求；不确定、计数或时序问题进入独立复核，按问题复杂度补少量图像，累计最多 24 张。默认低 detail，精读文字用高 detail。先后帧和时间戳辅助追踪，局部轨迹不是可靠的唯一对象 ID。
- 已支持的简单答案不参与复核；不够充分的时序结论明确标记证据不足。局部扫描不能保证捕获所有短暂事件或遮挡后的同一对象。
- 明确仅询问视觉内容时跳过 ASR；混合语音问题保留本地 ASR，纯语音问题不上传帧。快速路径不重复全片分类/场景扫描，短视频追踪问题才计算额外轨迹；长视频可使用已缓存的轨迹。完整语义层仍需显式构建。
- 单次共用 Flash 峰时预算与真实 usage；缺用量时停止补帧。输出 `avis.metadata.hybrid` 含本地扫描秒数、候选数、轮次、题目 ID 及发送帧时间。端到端速度请看 `processing.elapsed_ms`（包括本地处理），不是只比 API 延迟。
- 默认不开启联网搜图。图像模型推理与外部检索分开；不会传输整个 MP4 或原始音频。
- `python experiments/benchmark_hybrid_locator.py --dataset /path/to/DynamicVideoBench50/dataset` 在本地对比固定帧与自适应候选的标注区间覆盖率，无 API 调用。覆盖率不是模型准确率。
- 同一批随机视频的真实 API 对照：`python experiments/benchmark_hybrid_dvb.py --dataset /path/to/DynamicVideoBench50/dataset` 默认只验证题库；显式添加 `--run --budget-cny 3` 才调用模型，比较固定 8/24 帧与 Hybrid、新一轮 92 道视觉题、端到端耗时及峰时用量。原生视频模型作为外部基准另外测量，不是 AVIS 依赖。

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

本插件的核心目标是**低成本视频理解**：用信息层代替逐帧像素喂 LLM，单视频 LLM 调用仅需几千 token（具体成本取决于所选模型定价，见上）。

- **LLM 选型**：最初选用 DeepSeek v4 Flash 因其性价比最优；近期调价后已迁移至 MiMo，持续追踪成本效益比
- **视觉级（L1/L2）**：DeepSeek Flash 1214 支持图片输入，可与 MiMo 作为可选视觉服务；仍通过 AVIS 本地定位来减少上传帧

## 原理

引擎把视频压缩成**信息层**（ASR 转写 + 场景结构 + 运动对象轨迹 + YOLO 语义，约 1k token）再喂 LLM；同一视频重复理解时信息层缓存复用（内容哈希，二次提问跳过 ASR）。成本与 token 对比的具体测量见 [docs/blog-视频理解性价比实验](docs/blog-视频理解性价比实验-2026-08-20.md)。

## License

MIT
