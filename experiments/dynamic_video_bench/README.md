# DynamicVideoBench v0.2

面向图片理解模型的视频推理诊断题库。程序化生成 50 段 MP4、25 对反事实视频、100 道中英双语问题，其中 92 道视觉题、8 道音频题。默认使用新私有随机种子，评估各模型时共享同一份视频与问题；下一次评估重新生成。题库不等同真实视频表现。

## npm 用户快速开始

```bash
npx dsh-video-understand benchmark --help
npx dsh-video-understand benchmark generate --out ./dvb --quick
npx dsh-video-understand benchmark test --dataset ./dvb
npx dsh-video-understand benchmark test --dataset ./dvb --out ./flash-report --run --budget-cny 0.5
```

先用 `doctor --lite --fix` 显式修复缺失依赖（Python、FFmpeg/FFprobe、NumPy、xxhash、Pillow）。默认不需 flite、不渲染音频，全量 50 段/92 道视觉题，快速版固定每类首个完整反事实对 12 段/22 道视觉题。若需要原始音画冲突材料，生成时加 `--with-audio`（FFmpeg 必须支持 flite），8 道音频题只供独立音频评估，视觉测试排除；无音轨版本不是完整音画测试。两模式的视觉规格相同；跨平台字体/编码器可能改变像素，比较时使用同一生成批次。

官方模式需要环境里的 `DEEPSEEK_API_KEY`，始终使用官方 DeepSeek Flash，不将其他 key 发往该端点。请通过自己终端/密钥管理器设置，不在命令或聊天里粘贴密钥。没有 `--run` 和明确 `--budget-cny` 不会调用 API。使用新目录避免覆盖数据。

### 测试其他图片模型（实验适配器）

如模型支持 OpenAI Chat Completions 的 base64 image_url 输入和 JSON 文本输出，可在独立 benchmark worker 里运行同一 AVIS 视觉管线。必须配置独立环境变量 `AVIS_BENCHMARK_API_KEY`，明确你信任的完整 HTTPS 端点、模型 ID 及供应商最高适用人民币每百万 token 单价。例如（占位地址、模型和价格需替换为真实值）：

```bash
npx dsh-video-understand benchmark test --dataset ./dvb --out ./other-report --run --budget-cny 1 --provider compatible --url https://YOUR-PROVIDER/v1/chat/completions --model YOUR-MODEL --price-in 2 --price-out 8 --image-tokens 4096
```

价格示例不是报价。输入一律按未缓存价格，图片 token 预留值按供应商调整，费用仍是估算，实际账单、图像单独计费或计费单位不同不由 CLI 控制。供应商需返回可验证 token usage；未知用量、请求错误或超过预留即停止，不自动重试，可能只完成部分样本。此适配器不改变正常 DSH Hybrid（仅支持官方 Flash）的运行时，也未验证所有模型的兼容性。默认生成的是视觉测评而非模型原生视频输入评测。

**证据口径**：可见时间点仅来自实际送入该问题的 Atlas 原图/裁剪或原始帧，排除近似匹配标签；不同事件需不同观测时间点，同一代码的多个等价出现是备选证据组。不把时间重叠当作语义正确，不证明精确边界、全片不存在或同一物体身份。旧结果/未记录完整观测的回退路径标为 unknown；严格答案正确率独立于此指标。报告只输出正确性布尔值、计数和诊断，无私有答案或 seed。报告目录可另存比较，不要公开 `private/`。

GitHub Actions 的现有 Windows/Linux 离线回归和 npm 发布门槛运行题库单元测试、真实 12 段快速生成、CLI 预检及打包内容检查。对生产算法有改变的发布，需另行批准预算并用同一新批次进行完整 A/B 与真实视频检查。

## v0.2：防止固定答案和只看单帧猜测

| 能力 | 视频 / 主反事实对 | 新增或改进 |
|---|---:|---|
| 瞬时物体 | 8 / 4 | 2 对变颜色、2 对只移动首次出现时间 |
| 计数追踪 | 8 / 4 | 随机总数及目标颜色数量、同内容反向穿过遮挡物 |
| 时序状态 | 8 / 4 | 2 对交换顺序、2 对保持开关顺序但改变灯亮时间 |
| OCR | 8 / 4 | 随机代码，局部细字 |
| 音画冲突 | 8 / 4 | 相同问题，视觉/语音答案相反 |
| 长视频检索 | 10 / 5 | 2 对换代码、1 对只移动起点、1 对移动早期短暂重复目标、1 对目标存在/缺失 |

每对仅一个指定主问题，两个答案的可接受范围不重叠（包括数字容差），所以同一个盲猜无法答对同一主反事实对双方。部分次要问题故意共享答案；二分类本身也仍有猜中概率。

缺失控制要求明确回答 ABSENT；不足以回答/弃答不算正确，也不把没有正事件的片段当做可评分的正证据时间。短暂目标、长视频每张卡片边界及灯开关均有解码验证。视频和问题不含答案键或种子，private/ 只供本地评估者读取。

## 免费运行

依赖：Python、Pillow、FFmpeg（libx264、flite）/FFprobe，不需本地 AI 模型权重。

```bash
cd experiments/dynamic_video_bench
python -m pip install Pillow
python -m unittest -v test_benchmark.py
python generate.py --out /tmp/dvb02 --workers 3  # full audio fixture, or add --visual-only
python no_video.py --audit --dataset /tmp/dvb02 --out /tmp/dvb02-prior.json
```

`--seed` 仅用于复现；盲测默认省略。脚本不会调用付费 API。Question-only 离线基线从 128 个独立训练种子学各公开问题的最高命中答案，再在 64 个不重叠种子上验证。该基线不是模型测分，目的是检测题目本身可猜性。v0.1 同方法 24.32%，v0.2 15.63%（5888 道视觉题）；三类原固定次要题分别从 100% 变为随机总计数 29.7%/34.4%、方向 50%、亮灯时间 9.4%。1600 个主反事实对盲猜全部不能同时答对。数据代表该离线先验，非所有可能的无视频策略。

## 真实模型盲测（显式付费开关）

无视频模型对照直接发送同样的英文问题文字，不发送视频、图片、原始时间轴、文件名、seed 或答案。模型可给出最佳猜测，但同时报告自己是否有充分证据。此结果独立计分，不算 AVIS 正式回答。

```bash
# 只在明确批准 API 预算后运行，使用已配置的 DeepSeek Secret
python no_video.py --dataset /tmp/dvb02 --out /tmp/dvb02-text-only.json \
  --run --budget-cny 0.10 --engine-root /path/to/dsh-video-understand
```

两套 AVIS 版本的比较运行同一批 92 道视觉题。默认只校验文件哈希：

```bash
python compare.py --dataset /tmp/dvb02 --out /tmp/dvb02-results \
  --old-root /path/to/old-checkout --new-root /path/to/new-checkout
# 显式追加 --run --budget-cny <批准上限> --old-sha <commit> --new-sha <commit> 才调用模型。
```

脚本通过各版本真实 pipeline，分别保存严格正确率（只有 answered 算作已确认）和包含暂定回答的候选正确率（partially_answered 保留但不冒充确认），以及确认错误数、暂定错误数、真正弃答、题型和反事实对正确率、预算使用、原始候选是否正确及证据拒绝原因（仅布尔值/原因码，不输出答案正文、随机种子或私有证据）。报告中的 `request_ledger.records` 是测量记录数（通常每段视频一条），`requests` 是这些记录实际报告的 API 调用数（包含补帧复核）；旧版独立评分输入没有逐记录 API 调用计数时会标示为 legacy 或 unknown。每段视频耗时不是 API 请求延迟。保守峰时用量估算不是服务商的账单硬上限；不自动重试。

测试问题用英文，中文题目可复现但未证明与英文同等性能。建议进一步独立真实录像及新的随机种子，避免把程序画面中的性能视为通用视觉理解。
