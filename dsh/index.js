// dsh-video-understand — host half.
//
// Registers a `video_understand` tool backed by the vendored
// understand_video.py pipeline. A registered tool schema reaches the model
// on every request (no trigger gamble, unlike prompt-triggered skills), so
// the agent reliably knows it can ask about a video.
//
// Pipeline (spawned; AVIS info layer instead of per-frame sampling):
//   target(B站URL/BV/本地路径) → 下载 → AVIS 信息层(MV/ASR/场景/YOLO轨迹)
//   → 融合 prompt → MiMo 摘要+问答 → JSON
//
// 数据流：AVIS 本地抽取；remote_answer 发送信息层和问题；remote_visual 额外上传选定帧至配置的模型服务。

import { spawn } from 'node:child_process'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

export const name = 'video-understand'
export const inject = ['tools']

// 引擎自包含：相对于本插件的 engine/ 目录
const __dirname = path.dirname(fileURLToPath(import.meta.url))
const DEFAULT_SCRIPT = path.join(__dirname, '..', 'engine', 'understand_video.py')

const OUTPUT_SCHEMA = {
  type: 'object',
  additionalProperties: true,
  properties: {
    // Python 0.5.0 起 video 为对象（VideoInfo）；旧版为字符串（basename）——
    // render 层兼容两种形态，这里按最新 schema 声明。
    video: {
      type: 'object',
      properties: {
        source: { type: 'string' },
        local_path: { type: 'string' },
        duration_s: { type: 'number' },
        width: { type: 'number' },
        height: { type: 'number' },
        fps: { type: 'number' },
        sha256: { type: 'string' },
      },
      additionalProperties: true,
    },
    duration_s: { type: 'number' },
    elapsed_s: { type: 'number' },
    info_tokens: { type: 'number' },
    orig_frame_tokens: { type: 'number' },
    token_compression_pct: { type: 'number' },
    cost_cny: { type: 'number' },
    prompt_cache_hit_tokens: { type: 'number' },
    layer_cached: { type: 'boolean' },
    suggest_layer: { type: 'boolean' },
    routing: {
      type: 'object',
      properties: {
        video_type: { type: 'string' },
        strategy: { type: 'string' },
        level: { type: 'string' },
        obj_tracks: { type: 'number' },
        visual_notes: { type: 'number' },
        cache_hit: { type: 'boolean' },
        question_intent: { type: 'string' },
        required_capability: { type: 'string' },
        initial_layer: { type: 'string' },
        effective_layer: { type: 'string' },
        // DSH 的工具注册表只接受「单个类型字符串」，类型数组会让注册静默失败。
        upgrade_layer: {},
        escalation_reason: { type: 'array', items: { type: 'string' } },
        evidence_score: { type: 'number' },
        evidence_sources: { type: 'array', items: { type: 'string' } },
        missing_evidence: { type: 'array', items: { type: 'string' } },
        frames_sent: { type: 'number' },
        hybridAsr: {
          type: 'boolean',
          description: '仅 hybrid=true 时可选启用本地 ASR（可能需下载语音模型），默认 false',
        },
        hybrid: { type: 'boolean' },
        video_profile: {
          type: 'object',
          properties: {
            asr_coverage: { type: 'number' },
            motion_score: { type: 'number' },
            static_ratio: { type: 'number' },
            ocr_text_count: { type: 'number' },
            track_count: { type: 'number' },
          },
          additionalProperties: true,
        },
        subtasks: { type: 'array', items: { type: 'object' } },
      },
      additionalProperties: true,
    },
    answers: {
      type: 'array',
      items: {
        type: 'object',
        properties: { question: { type: 'string' }, answer: { type: 'string' },
          answer_status: { type: 'string' },
          evidence_quality: { type: 'string' },
          evidence_reason: { type: 'string' },
          evidence_note: { type: 'string' },
          evidence_interval_s: { type: 'array', items: { type: 'number' } },
        }, additionalProperties: true,
      },
    },
  },
}

const TIMEOUT_MS = 15 * 60_000 // pipeline can take minutes (download + ASR + LLM)

function runScript(python, script, args, signal, childEnv) {
  return new Promise((resolve, reject) => {
    const proc = spawn(python, [script, ...args], {
      env: childEnv,
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    let stdout = ''
    let stderr = ''
    proc.stdout.on('data', (d) => (stdout += d))
    proc.stderr.on('data', (d) => (stderr += d))
    proc.on('error', reject)
    proc.on('close', (code) => {
      if (code !== 0) reject(new Error(`video_understand exited ${code}: ${(stderr || stdout).trim().slice(0, 500)}`))
      else resolve(stdout.trim())
    })
    signal?.addEventListener('abort', () => proc.kill('SIGTERM'), { once: true })
  })
}

// Python 环境：检测 + 首次调用懒安装（共享实现见 dsh/env.mjs）
import { ensurePythonEnv } from './env.mjs'
import { runtime, mediaInstallHint } from './runtime.mjs'

export function apply(ctx, config = {}) {
  const script = config.scriptPath || process.env.VIDEO_UNDERSTAND_SCRIPT || DEFAULT_SCRIPT
  const configuredPython = config.pythonPath

  const tool = (toolName) => ({
    name: toolName,
    description:
      '低成本理解一个视频：输入 B站链接 / BV 号 / 本地视频路径，返回摘要+问答（用 AVIS 信息层代替逐帧像素，LLM 调用仅需几千 token）。可选 level 参数升级视觉级（l1/l2）。返回中 suggest_layer=true 表示该视频尚未建完整语义层（base全量+CLIP，一次性2-4min，之后任何问题秒答）——若用户表示还会追问该视频其他问题，主动询问是否建层。' +
      '用户提到"理解这个视频/视频讲了什么/总结视频"或给出视频链接时使用。' +
      '可选 questions 数组自定义要问的问题（默认 3 问：核心内容/亮点/适合人群）。' +
      '可选 hybrid=true 启用DeepSeek Flash 时空压缩图优先与按需补帧，或 evidenceAgent=true 使用工具循环；两者互斥；privacyMode 明确控制数据流。' +
      'Hybrid 的 partially_answered 是有视觉支撑但证据不完整的候选；对用户保留此标记和 evidence_note，不得将估计冒充已确认事实。' +
      '可选 budgetCny 设定预算（证据 Agent 使用峰时保守估算限制全部 API 调用）。' +
      '数据流：AVIS 本地抽取；remote_answer 发送信息层和问题；remote_visual 额外上传选定帧至配置的模型服务。',
    parameters: {
      type: 'object',
      properties: {
        target: {
          type: 'string',
          description: 'B站链接、BV 号，或本地视频绝对路径',
        },
        questions: {
          type: 'array',
          items: { type: 'string' },
          description: '可选：要问的问题列表（默认 3 个预置问题）',
        },
        noDownload: {
          type: 'boolean',
          description: 'target 为本地文件时置 true，跳过下载',
        },
        level: {
          type: 'string',
          enum: ['l0', 'l1', 'l2'],
          description: 'l0=信息层(默认,全本地) l1=+3-5帧VLM视觉摘要(MiMo API) l2=+时间窗密集帧证据(MiMo API)',
        },
        window: {
          type: 'string',
          description: 'L2 时间窗，如 10-30 或秒数（auto=轨迹最活跃30s）',
        },
        buildLayer: {
          type: 'boolean',
          description: '经用户同意后构建并缓存完整 base+CLIP 语义层供后续提问复用',
        },
        hybridAsr: {
          type: 'boolean',
          description: '仅 hybrid=true 时可选启用本地 ASR（可能需下载语音模型），默认 false',
        },
        hybrid: {
          type: 'boolean',
          description: '实验性两阶段自适应补帧（官方 DeepSeek Flash）；与 evidenceAgent 互斥，默认 false。视觉需 level=l1/l2 且 remote_visual',
        },
        evidenceAgent: {
          type: 'boolean',
          description: '实验性 DeepSeek Flash 证据 Agent；默认 false，须已配置 DeepSeek API key',
        },
        privacyMode: {
          type: 'string',
          enum: ['local_extract', 'fully_local', 'remote_answer', 'remote_visual'],
          description: 'remote_answer 只上传文本；remote_visual 可上传帧；local_extract/fully_local 不发送至 LLM。未指定时 L0=remote_answer，L1/L2=remote_visual',
        },
        budgetCny: {
          type: 'number',
          description: '单次问题预算上限（元）。视觉成本估算超预算时自动降级（拦截 L2，用 L0/L1 回答）',
        },
      },
      required: ['target'],
    },
    output: {
      schema: OUTPUT_SCHEMA,
      render: (_args, value) => {
        // 兼容 0.5.0 的对象 video（VideoInfo）与旧版字符串（basename）
        const video = value.video || {}
        const videoLabel =
          typeof video === 'string'
            ? video
            // execute() 会把旧引擎的 basename 字符串规整成 { path, title, duration_s }，
            // 少了 path 这一档，规整过的结果就会显示成 "unknown video"。
            : video.local_path || video.source || video.path || 'unknown video'
        const lines = [`🎬 ${videoLabel}（${value.duration_s}s）`]
        for (const a of value.answers || []) {
          const partial = a.answer_status === 'partially_answered' || a.evidence_quality === 'partial'
          const prefix = partial ? '【暂定回答；证据不完整】' : ''
          const note = a.evidence_note && a.evidence_quality !== 'supported' ? `\n⚠️ ${a.evidence_note}` : ''
          lines.push(`\n❓ ${a.question}\n${prefix}${a.answer}${note}`)
        }
        lines.push(`\n— token 压缩 ${value.token_compression_pct}% | 成本估算${value.cost_estimate_complete === false ? '（部分请求缺少 usage）' : ''} ≈ ${value.cost_cny} 元 | 耗时 ${value.elapsed_s}s`)
        for (const warning of value.warnings || []) lines.push(`⚠️ ${warning.message}`)
        for (const error of value.errors || []) lines.push(`❌ ${error.message}`)
        if (value.suggest_layer) {
          lines.push(`\n💡 该视频可建完整语义层（一次性 2-4min，之后追问秒答）——如用户还会问其他问题，可主动询问是否建层`)
        }
        return [{ type: 'text', text: lines.join('\n') }]
      },
    },
    timeoutMs: TIMEOUT_MS,
    isConcurrencySafe: () => false, // pipeline is CPU-heavy (ASR/MOG2/YOLO)
    presentCall: (args) => ({
      card: 'generic',
      title: toolName,
      kind: 'read',
      rawInput: args,
    }),
    async execute(args, exec) {
      if (typeof args?.target !== 'string' || args.target.trim() === '') {
        throw new Error(`${toolName} needs a non-empty "target" string.`)
      }
      const cliArgs = [args.target, '--json']
      const urlInput = /^https?:\/\//i.test(args.target) || /^BV[0-9A-Za-z]{10}$/.test(args.target)
      const liteProfile = args.hybridAsr === true ? (urlInput ? 'asr-url' : 'asr') : (urlInput ? 'lite-url' : 'lite')
      if (args.noDownload) cliArgs.push('--no-download')
      if (args.hybrid === true && args.evidenceAgent === true) throw new Error('hybrid 与 evidenceAgent 互斥')
      if (args.hybridAsr === true && args.hybrid !== true) throw new Error('hybridAsr requires hybrid=true')
      if (args.hybrid === true) cliArgs.push('--hybrid')
      if (args.hybridAsr === true) cliArgs.push('--hybrid-asr')
      if (args.evidenceAgent === true) cliArgs.push('--evidence-agent')
      if (args.buildLayer === true) cliArgs.push('--layer')
      if (args.privacyMode) cliArgs.push('--privacy-mode', args.privacyMode)
      if (typeof args.budgetCny === 'number') cliArgs.push('--budget-cny', String(args.budgetCny))
      if (args.level && args.level !== 'l0') {
        cliArgs.push('--level', args.level)
        if (args.level === 'l2' && args.window) {
          cliArgs.push('--window', args.window)
        }
      }
      for (const q of args.questions || []) {
        cliArgs.push('--ask', q)
      }
      // GUI hosts can inherit stale PATH. Locate both real media tools before installing
      // Python dependencies or spending API money; pass the repaired PATH to Python only.
      const media = runtime.media()
      if (!media.ffmpeg || !media.ffprobe) {
        const missing = [!media.ffmpeg && 'FFmpeg', !media.ffprobe && 'FFprobe'].filter(Boolean).join(' / ')
        throw new Error(`未找到可运行的 ${missing}。请运行：${mediaInstallHint()}；或设置 VIDEO_UNDERSTAND_FFMPEG_DIR 为包含两个程序的目录。安装后彻底退出并重启 DSH。Windows 可运行 npx dsh-video-understand doctor --lite --fix --install-system-deps。`)
      }
      // 首次调用时确保 Python 环境就绪（.venv 懒安装，仅一次）
      let python = configuredPython
      if (python) {
        const selected = runtime.probePython(python)
        if (!selected) throw new Error('插件 pythonPath 指向无效的解释器，需 Python 3.9+')
        python = selected.path
      }
      if (!python) {
        try {
          python = await ensurePythonEnv({ profile: args.hybrid === true && args.buildLayer !== true && !['local_extract','fully_local'].includes(args.privacyMode) ? liteProfile : 'full', log: (m) => console.error(`[video-understand] ${m}`) })
        } catch (error) {
          throw new Error(`video_understand 环境准备失败: ${error.message}\n可运行 npx dsh-video-understand doctor --lite 逐项排查（Hybrid）。`)
        }
      }
      const stdout = await runScript(python, script, cliArgs, exec?.signal, media.env)
      let parsed
      try {
        parsed = JSON.parse(stdout.slice(stdout.indexOf('{')))
      } catch {
        throw new Error(`video_understand produced no JSON: ${stdout.trim().slice(0, 300)}`)
      }
      // outputSchema 声明 video 为对象；旧引擎路径可能返回 basename 字符串。
      // 不规整时 DSH 会丢弃整个工具结果（"value.video" must be an object）。
      const video = parsed.video && typeof parsed.video === 'object'
        ? parsed.video
        : {
            path: typeof parsed.video === 'string' ? parsed.video : undefined,
            title: parsed.title,
            duration_s: parsed.duration_s,
          }
      return { ...parsed, video }
    },
  })

  try {
    ctx.tools.register(tool(config.toolName || 'video_understand'))
  } catch (error) {
    console.error(`[video-understand] tool registration skipped: ${error}`)
  }
}

// --self-test：不依赖 ctx/网络，仅验证工具 schema 与 render 对新旧两种
// video 格式（0.5.0 对象 / 旧版字符串）的兼容性。
// 运行：node dsh/index.js --self-test
const isMain =
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href

/**
 * Reject the schema shapes the DSH tool registry refuses, so a regression fails here
 * instead of silently dropping the tool at load time (register() throws and this file
 * catches it, which is invisible from the model's side).
 * @param {unknown} node - schema node to walk.
 * @param {string} at - diagnostic path.
 * @returns {void}
 */
function assertSupportedSchemaSubset(node, at = 'output.schema') {
  if (node === null || typeof node !== 'object' || Array.isArray(node)) {
    throw new Error(`${at} must be a schema object`)
  }
  if (node.type !== undefined && (typeof node.type !== 'string' || node.type.length === 0)) {
    throw new Error(`${at}.type must be a single type string (type arrays are not supported)`)
  }
  for (const key of ['properties', 'patternProperties']) {
    const map = node[key]
    if (map === undefined) continue
    for (const [name, child] of Object.entries(map)) {
      assertSupportedSchemaSubset(child, `${at}.${key}.${name}`)
    }
  }
  if (node.items !== undefined) assertSupportedSchemaSubset(node.items, `${at}.items`)
  for (const key of ['oneOf', 'anyOf', 'allOf']) {
    if (node[key] === undefined) continue
    if (!Array.isArray(node[key])) throw new Error(`${at}.${key} must be an array`)
    node[key].forEach((child, index) => assertSupportedSchemaSubset(child, `${at}.${key}[${index}]`))
  }
}

/**
 * Load the harness's own schema validator when it is installed, so the check is exactly
 * the one that runs in production rather than a copy of it.
 * @param {string | undefined} hint - package directory, from DSH_TOOLS.
 * @returns {Promise<{ assertSupportedJsonSchema: Function } | undefined>} the validator.
 */
async function loadHarnessValidator(hint) {
  const candidates = [hint, '@deepseek-ai/dsh-tools'].filter((value) => value !== undefined)
  for (const candidate of candidates) {
    try {
      const url = candidate.startsWith('/') || /^[A-Za-z]:[\\/]/u.test(candidate)
        ? pathToFileURL(path.join(candidate, 'lib', 'index.js')).href
        : candidate
      const loaded = await import(url)
      if (typeof loaded.assertSupportedJsonSchema === 'function') return loaded
    } catch {
      /* try the next candidate */
    }
  }
  return undefined
}

if (isMain && process.argv.includes('--self-test')) {
  const registered = []
  const ctx = { effect: () => {}, tools: { register: (t) => registered.push(t) } }
  apply(ctx, {})
  const tool = registered[0]
  if (!tool) throw new Error('no tool registered')

  const renderFor = (video) =>
    tool.output.render({}, { video, duration_s: 3, answers: [], token_compression_pct: 0, cost_cny: 0, elapsed_s: 0 })

  // 旧版字符串格式
  const legacy = renderFor('/tmp/old.mp4')
  if (!legacy[0].text.includes('/tmp/old.mp4')) throw new Error('legacy string video not rendered')

  // execute() 规整后的形状（旧引擎返回 basename 字符串时的落点）
  const normalized = renderFor({ path: '/tmp/normalized.mp4', title: 'normalized', duration_s: 3 })
  if (!normalized[0].text.includes('/tmp/normalized.mp4')) throw new Error('normalized { path } video not rendered')

  // 0.5.0 对象格式（VideoInfo）
  const obj = {
    schema_version: '1',
    video: {
      source: 'local',
      local_path: '/tmp/test.mp4',
      duration_s: 3,
      width: 1280,
      height: 720,
      fps: 25,
      sha256: 'abc',
    },
    duration_s: 3,
    answers: [],
    warnings: [],
    errors: [],
  }
  if (typeof obj.video !== 'object' || obj.video === null) {
    throw new Error('video object shape rejected')
  }
  if (!obj.video.local_path) throw new Error('video.local_path missing')
  const rendered = renderFor(obj.video)
  if (!rendered[0].text.includes('/tmp/test.mp4')) throw new Error('object video not rendered')
  if (!rendered[0].text.includes('（3s）')) throw new Error('duration not rendered')

  // video 缺失时降级不崩溃
  const fallback = renderFor(undefined)
  if (!fallback[0].text.includes('unknown video')) throw new Error('missing video fallback broken')

  // 结构子集：注册表拒收 type 数组等形状，而注册失败会被本文件的 catch 吞掉，
  // 只能在这里拦下来，否则整条工具对模型不可见。
  assertSupportedSchemaSubset(tool.output.schema)

  // 生产里由 harness 校验；装了 @deepseek-ai/dsh-tools（或给了 DSH_TOOLS）就跑真校验器。
  const harness = await loadHarnessValidator(process.env.DSH_TOOLS)
  if (harness === undefined) {
    if (process.env.DSH_TOOLS) throw new Error('DSH_TOOLS 指定的校验器无法加载')
    console.log('note: 未找到 @deepseek-ai/dsh-tools，只跑了本地子集检查（DSH_TOOLS=<目录> 可指定）')
  } else {
    harness.assertSupportedJsonSchema(tool.output.schema)
    harness.assertSupportedJsonSchema(tool.parameters)
    // 引擎回传的两种 video 形状经 execute 规整后都必须是对象，否则 DSH 丢弃整个结果。
    const normalized = { path: 'clip.mp4', title: 'clip', duration_s: 3 }
    harness.validateJsonSchemaValue(tool.output.schema, { video: normalized, duration_s: 3, answers: [] })
  }

  console.log(`PASS: ${name} --self-test (schema subset + render, video object/string compatible)`)
}
