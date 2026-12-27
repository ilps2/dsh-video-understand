# DynamicVideoBench v0.2

面向图片理解模型的视频推理诊断题库。程序化生成 50 段 MP4、25 对反事实视频、100 道中英双语问题，其中 92 道视觉题、8 道音频题。默认使用新私有随机种子，评估各模型时共享同一份视频与问题；下一次评估重新生成。题库不等同真实视频表现。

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
python generate.py --out /tmp/dvb02 --workers 3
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

脚本通过各版本真实 pipeline，分别保存严格正确率（只有 answered 算作已确认）和包含暂定回答的候选正确率（partially_answered 保留但不冒充确认），以及确认错误数、暂定错误数、真正弃答、题型和反事实对正确率、预算使用、原始候选是否正确及证据拒绝原因（仅布尔值/原因码，不输出答案正文、随机种子或私有证据）。保守峰时用量估算不是服务商的账单硬上限；不自动重试。

测试问题用英文，中文题目可复现但未证明与英文同等性能。建议进一步独立真实录像及新的随机种子，避免把程序画面中的性能视为通用视觉理解。
