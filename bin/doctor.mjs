#!/usr/bin/env node
// dsh-video-understand doctor — 一键环境自检。
//
// 逐项检测 Python / ffmpeg / yt-dlp / pip 依赖 / API key / 模型缓存，
// 每项失败时给出可直接复制的修复命令。核心项全部通过时退出码为 0。
//
// 用法：
//   npx dsh-video-understand doctor        # 人类可读报告
//   npx dsh-video-understand doctor --fix  # 自动修复（懒安装 .venv + 核心依赖）
//   npx dsh-video-understand doctor --json # 机器可读（供 host/agent 排障）

import { spawnSync } from 'node:child_process'
import { existsSync, readFileSync, readdirSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { detectPython as detectPythonShared, ensurePythonEnv, VENV_PY } from '../dsh/env.mjs'
import { runtime, pythonInstallHint, mediaInstallHint } from '../dsh/runtime.mjs'

if (process.argv[2] === 'benchmark') {
  await import('./benchmark.mjs')
  process.exit(0)
}

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const PLUGIN_ROOT = path.join(__dirname, '..')
const IS_WIN = process.platform === 'win32'
const JSON_MODE = process.argv.includes('--json')
const FIX_MODE = process.argv.includes('--fix')
const LITE_MODE = process.argv.includes('--lite')
const INSTALL_SYSTEM = process.argv.includes('--install-system-deps')
const profile = LITE_MODE ? 'lite' : 'full'
if (INSTALL_SYSTEM && (!IS_WIN || !FIX_MODE || JSON_MODE)) {
  console.error('--install-system-deps 仅支持 Windows，须同时指定 --fix，且不能与 --json 同用。')
  process.exit(2)
}

// ---------------------------------------------------------------- helpers

function which(cmd) { return runtime.command(cmd) }

function run(cmd, args) {
  const r = spawnSync(cmd, args, { encoding: 'utf8', timeout: 30_000, windowsHide: true })
  return {
    ok: r.status === 0,
    stdout: (r.stdout || '').trim(),
    stderr: (r.stderr || '').trim(),
  }
}

/** 在指定 Python 中检查模块是否可导入，返回 { ok, version } */
function pyImport(python, mod) {
  const r = run(python, ['-c', `import ${mod}`])
  if (r.ok) return { ok: true }
  return { ok: false }
}

// ---------------------------------------------------------------- checks

const results = []
const CORE = 'core'
const OPTIONAL = 'optional'

function report(id, level, ok, label, fix = null, detail = '') {
  results.push({ id, level, ok, label, fix, detail })
  if (!JSON_MODE) {
    const mark = ok ? '✅' : level === CORE ? '❌' : '⚠️ '
    console.log(`${mark} ${label}${detail ? `  (${detail})` : ''}`)
    if (!ok && fix) console.log(`   修复: ${fix}`)
  }
}

// 1. Python：env → 插件 venv → PATH（共享 detectPython，与 host 端一致）
function detectPython() {
  const p = detectPythonShared(profile)
  if (!p) return null
  const why = process.env.VIDEO_UNDERSTAND_PYTHON === p
    ? 'VIDEO_UNDERSTAND_PYTHON'
    : p === VENV_PY ? '插件自带 .venv' : '系统已安装'
  const r = run(p, ['-c', 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")'])
  return r.ok ? { python: p, version: r.stdout, why } : null
}

// System installation is opt-in, interactive, and only for genuinely missing components.
// No shell, automatic agreement acceptance, global PATH modification, or model downloads.
if (INSTALL_SYSTEM) {
  const packages = []
  if (!detectPython() && !process.env.VIDEO_UNDERSTAND_PYTHON) packages.push(['--id', 'Python.Python.3.12'])
  const before = runtime.media()
  if ((!before.ffmpeg || !before.ffprobe) && !process.env.VIDEO_UNDERSTAND_FFMPEG_DIR) packages.push(['--name', 'FFmpeg (Essentials Build)'])
  for (const pkg of packages) {
    console.log(`正在通过 Windows Package Manager 安装：${pkg[1]}（请按提示确认）`)
    const result = spawnSync('winget.exe', ['install', ...pkg, '--exact', '--source', 'winget'], { stdio: 'inherit', timeout: 15 * 60_000, windowsHide: true })
    if (result.status !== 0) console.error(`WinGet 未完成安装 ${pkg[1]}；可手动执行对应命令后重启 DSH。`)
  }
}
const media = runtime.media()
let fixError = null
let fixedPython = null
if (FIX_MODE && media.ffmpeg && media.ffprobe) {
  const log = (message) => (JSON_MODE ? console.error : console.log)(message)
  log('🔧 自动修复中：创建隔离环境并安装所选依赖…')
  try {
    fixedPython = await ensurePythonEnv({ profile, log: (m) => log(`   ${m}`) })
    log(`✅ Python 环境就绪: ${fixedPython}\n`)
  } catch (error) {
    fixError = error.message
    console.error(`❌ 自动修复未完成: ${fixError}`)
  }
}
const py = fixedPython ? (() => {
  const found = runtime.probePython(fixedPython)
  return found && { python: found.path, version: found.version, why: '修复选定解释器' }
})() : detectPython()
if (!py) {
  const hint = process.env.VIDEO_UNDERSTAND_PYTHON
    ? '检查 VIDEO_UNDERSTAND_PYTHON 指向的解释器，需 Python 3.9+'
    : pythonInstallHint()
  report('python', CORE, false, '未找到可用的 Python 3.9+', hint)
} else {
  report('python', CORE, true, `Python ${py.version}（${py.why}）`, null, py.python)
}
if (fixError) report('python-fix', CORE, false, 'Python 依赖修复未完成', '按错误提示排查后重试', fixError)
const mediaHint = process.env.VIDEO_UNDERSTAND_FFMPEG_DIR
  ? '检查 VIDEO_UNDERSTAND_FFMPEG_DIR 是否包含可运行的 ffmpeg / ffprobe'
  : mediaInstallHint() + '；安装后重启 DSH'
report('ffmpeg', CORE, !!media.ffmpeg, media.ffmpeg ? 'ffmpeg 可用' : '未找到可运行的 ffmpeg', media.ffmpeg ? null : mediaHint, media.ffmpeg || '')
report('ffprobe', CORE, !!media.ffprobe, media.ffprobe ? 'ffprobe 可用' : '未找到可运行的 ffprobe', media.ffprobe ? null : mediaHint, media.ffprobe || '')

// 3. yt-dlp（B站下载）
const ytdlpPath = which('yt-dlp')
const ytdlpPy = py ? pyImport(py.python, 'yt_dlp') : { ok: false }
const ytdlpOk = !!ytdlpPath || ytdlpPy.ok
report('yt-dlp', LITE_MODE ? OPTIONAL : CORE, ytdlpOk, ytdlpOk ? `yt-dlp 可用` : 'yt-dlp 未安装（B站视频下载必需）',
  py ? `${py.python} -m pip install yt-dlp` : 'pip install yt-dlp')

// 4. pip 依赖（在检测到的 Python 里）
const PIP_MIRROR = '-i https://pypi.tuna.tsinghua.edu.cn/simple'
const coreMods = LITE_MODE ? [{mod:'numpy',pip:'numpy'},{mod:'xxhash',pip:'xxhash'},{mod:'PIL',pip:'Pillow'}] : [
  { mod: 'faster_whisper', pip: 'faster-whisper' },
  { mod: 'cv2', pip: 'opencv-python-headless' },
  // scene_classifier imports pandas for its weight table; without it the encode stage
  // fails after ASR has already decoded the whole clip.
  { mod: 'pandas', pip: 'pandas' },
  { mod: 'numpy', pip: 'numpy' },
  { mod: 'xxhash', pip: 'xxhash' },
  { mod: 'PIL', pip: 'Pillow' },
  { mod: 'av', pip: 'av' },
  { mod: 'yt_dlp', pip: 'yt-dlp' },
]
const layerMods = [
  { mod: 'torch', pip: 'torch' },
  { mod: 'transformers', pip: 'transformers' },
  { mod: 'ultralytics', pip: 'ultralytics' },
]
if (py) {
  const missingCore = []
  for (const m of coreMods) {
    const r = pyImport(py.python, m.mod)
    if (!r.ok) missingCore.push(m.pip)
  }
  report('pip-core', CORE, missingCore.length === 0,
    missingCore.length === 0 ? (LITE_MODE ? '轻量视觉依赖齐全（NumPy / xxhash / Pillow）' : 'L0 核心依赖齐全') : `缺少核心依赖: ${missingCore.join(', ')}`,
    missingCore.length ? `${py.python} -m pip install ${missingCore.join(' ')} ${PIP_MIRROR}` : null)

  const missingLayer = layerMods.filter((m) => !pyImport(py.python, m.mod).ok).map((m) => m.pip)
  report('pip-layer', OPTIONAL, missingLayer.length === 0,
    missingLayer.length === 0 ? '语义层依赖齐全（CLIP / YOLO）' : `语义层依赖未装（可选，建层时才需要）: ${missingLayer.join(', ')}`,
    missingLayer.length ? `${py.python} -m pip install -r ${path.join(PLUGIN_ROOT, 'engine', 'requirements-layer.txt')} ${PIP_MIRROR}` : null)
}

// 5. API key
function findApiKey() {
  if (process.env.LLM_API_KEY || process.env.DEEPSEEK_API_KEY) return '环境变量'
  const cred = path.join(os.homedir(), '.dsh', '.credentials.yaml')
  if (existsSync(cred)) {
    const text = readFileSync(cred, 'utf8')
    if (/XIAOMI_API_KEY|DEEPSEEK_API_KEY|LLM_API_KEY/.test(text)) return '~/.dsh/.credentials.yaml'
  }
  return null
}
const keySrc = findApiKey()
report('api-key', CORE, !!keySrc, keySrc ? `LLM API key 已配置（${keySrc}）` : '未找到 LLM API key',
  IS_WIN ? '在 PowerShell 设置 DEEPSEEK_API_KEY 环境变量，或使用 DSH credentials' : 'export DEEPSEEK_API_KEY=你的密钥 或配置 DSH credentials' )

// 6. 模型缓存（首次运行会下载，提示预热）
const hfCache = process.env.HF_HOME || path.join(os.homedir(), '.cache', 'huggingface')
const whisperCached = existsSync(hfCache) && (() => {
  try { return readdirSync(path.join(hfCache, 'hub')).some(name => name.includes('faster-whisper')) } catch { return false }
})()
report('models', OPTIONAL, whisperCached,
  whisperCached ? 'ASR 模型已缓存' : LITE_MODE ? 'ASR 模型未安装（轻量模式不需要）' : '模型未缓存 — 首次运行将自动下载（已内置 hf-mirror 国内镜像）',
  whisperCached ? null : `预热: ${py ? py.python : 'python3'} ${path.join(PLUGIN_ROOT, 'engine', 'livestream-highlight', 'asr.py')} --help`)

// ---------------------------------------------------------------- summary

const coreFailed = results.filter((r) => r.level === CORE && !r.ok)
if (JSON_MODE) {
  console.log(JSON.stringify({ ok: coreFailed.length === 0, python: py?.python || null, checks: results }, null, 2))
} else {
  console.log('')
  if (coreFailed.length === 0) {
    console.log('🎉 环境就绪，可以直接使用 video_understand。')
  } else {
    console.log(`❗ ${coreFailed.length} 项核心检查未通过，按上方"修复"命令逐项执行后重跑 doctor。`)
  }
}
process.exit(coreFailed.length === 0 ? 0 : 1)
