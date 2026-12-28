// dsh/env.mjs — Python 环境检测与懒安装（host 与 doctor 共用）。
//
// 策略：
//   1. VIDEO_UNDERSTAND_PYTHON 显式指定 → 直接使用（校验核心依赖）
//   2. 插件本地 .venv 已存在且依赖齐全 → 直接使用
//   3. 否则懒安装：优先 uv（快 ~10 倍，可自管 Python），
//      回退 python3 -m venv + pip（清华镜像，失败回退官方源）
//
// 懒安装只在首次调用 video_understand 时触发，不拖慢插件加载。

import { spawn, spawnSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { runtime, pythonInstallHint } from './runtime.mjs'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const PLUGIN_ROOT = path.join(__dirname, '..')
const IS_WIN = process.platform === 'win32'

export const VENV_PY = IS_WIN
  ? path.join(PLUGIN_ROOT, '.venv', 'Scripts', 'python.exe')
  : path.join(PLUGIN_ROOT, '.venv', 'bin', 'python3')

const PROFILES = {
  lite: { requirements: 'requirements-lite.txt', mods: ['numpy', 'xxhash', 'PIL'] },
  'lite-url': { requirements: 'requirements-lite-url.txt', mods: ['numpy', 'xxhash', 'PIL', 'yt_dlp'] },
  asr: { requirements: 'requirements-asr.txt', mods: ['numpy', 'xxhash', 'PIL', 'faster_whisper', 'av'] },
  'asr-url': { requirements: 'requirements-asr-url.txt', mods: ['numpy', 'xxhash', 'PIL', 'yt_dlp', 'faster_whisper', 'av'] },
  full: { requirements: 'requirements.txt', mods: ['faster_whisper', 'cv2', 'yt_dlp', 'numpy', 'PIL', 'xxhash', 'pandas', 'av'] },
}
function profileConfig(profile) {
  const config = PROFILES[profile]
  if (!config) throw new Error('Unknown Python dependency profile')
  return { mods: config.mods, requirements: path.join(PLUGIN_ROOT, 'engine', config.requirements) }
}
const PIP_MIRROR = 'https://pypi.tuna.tsinghua.edu.cn/simple'
const INSTALL_TIMEOUT_MS = 15 * 60_000

/** 在指定 Python 中校验核心依赖是否可导入 */
export function hasCoreDeps(python, profile = 'full') {
  if (!python) return false
  const { mods } = profileConfig(profile)
  const r = spawnSync(python, ['-c', mods.map((m) => `import ${m}`).join('; ')], {
    encoding: 'utf8',
    timeout: 60_000,
  })
  return r.status === 0
}

/** 仅检测；验证解释器版本且忽略无效 Windows Store aliases。 */
function validPythons() {
  return [...new Set(runtime.pythonCandidates().map(p => runtime.probePython(p)?.path).filter(Boolean))]
}
export function detectPython(profile = 'full') {
  const override = process.env.VIDEO_UNDERSTAND_PYTHON
  if (override) return runtime.probePython(override)?.path || null
  const local = existsSync(VENV_PY) ? runtime.probePython(VENV_PY)?.path : null
  if (local && hasCoreDeps(local, profile)) return local
  const candidates = validPythons()
  return candidates.find(p => hasCoreDeps(p, profile)) || local || candidates[0] || null
}

function runStreamed(cmd, args, log) {
  return new Promise((resolve, reject) => {
    const proc = spawn(cmd, args, { stdio: ['ignore', 'ignore', 'pipe'], windowsHide: true })
    let tail = ''
    proc.stderr.on('data', (d) => {
      tail = (tail + d).slice(-2000)
      log?.(d.toString().trimEnd())
    })
    const timer = setTimeout(() => {
      proc.kill()
      reject(new Error('依赖安装超时，请检查网络后重试'))
    }, INSTALL_TIMEOUT_MS)
    proc.on('error', (error) => { clearTimeout(timer); reject(error) })
    proc.on('close', (code) => { clearTimeout(timer); code === 0 ? resolve() : reject(new Error(`${cmd} exited ${code}: ${tail.slice(-300)}`)) })
  })
}

async function installWithUv(uv, log, requirements, basePython) {
  log?.('使用 uv 创建隔离环境（通常 <1 分钟）…')
  if (!existsSync(VENV_PY)) await runStreamed(uv, ['venv', '--python', basePython || '3.12', path.join(PLUGIN_ROOT, '.venv')], log)
  // uv pip 走默认源已很快；保留镜像参数以降低国内失败率
  try {
    await runStreamed(uv, ['pip', 'install', '--python', VENV_PY, '-r', requirements, '--index-url', PIP_MIRROR], log)
  } catch {
    log?.('清华镜像安装失败，回退 PyPI 官方源…')
    await runStreamed(uv, ['pip', 'install', '--python', VENV_PY, '-r', requirements], log)
  }
}

async function installWithVenv(basePython, log, requirements) {
  log?.('创建插件本地虚拟环境 .venv（首次约 1-3 分钟，仅一次）…')
  if (!existsSync(VENV_PY)) await runStreamed(basePython, ['-m', 'venv', path.join(PLUGIN_ROOT, '.venv')], log)
  try {
    await runStreamed(VENV_PY, ['-m', 'pip', 'install', '-r', requirements, '-i', PIP_MIRROR], log)
  } catch {
    log?.('清华镜像安装失败，回退 PyPI 官方源…')
    await runStreamed(VENV_PY, ['-m', 'pip', 'install', '-r', requirements], log)
  }
}

let ensuring = null // 并发去重：多个调用共享同一次安装

/**
 * 确保 Python 环境就绪，返回可用解释器路径。
 * 已就绪立即返回；否则在插件目录懒安装（隔离 .venv，不污染系统 Python）。
 * @param {{ log?: (msg: string) => void }} opts
 */
export function ensurePythonEnv(opts = {}) {
  if (ensuring) return ensuring.then(() => ensurePythonEnv(opts))
  ensuring = (async () => {
    const { log, profile = "full" } = opts
    const { requirements } = profileConfig(profile)

    // 1. 显式指定：尊重但不代装
    if (process.env.VIDEO_UNDERSTAND_PYTHON) {
      const configured = process.env.VIDEO_UNDERSTAND_PYTHON
      const py = runtime.probePython(configured)?.path
      if (!py) throw new Error('VIDEO_UNDERSTAND_PYTHON 指向无效解释器，需 Python 3.9+')
      if (!hasCoreDeps(py, profile)) {
        throw new Error(
          `VIDEO_UNDERSTAND_PYTHON (${py}) 缺少核心依赖，请执行: ${py} -m pip install -r "${requirements}"`,
        )
      }
      return py
    }

    // 2. 已有环境；若 Python 已安装但未进 DSH PATH，仍可通过注册路径找到。
    if (existsSync(VENV_PY)) {
      if (!runtime.probePython(VENV_PY)) throw new Error('插件 .venv 已损坏或 Python 版本过低；请先退出 DSH，将插件内 .venv 重命名备份后重试')
      if (hasCoreDeps(VENV_PY, profile)) return VENV_PY
    }
    const candidates = validPythons()
    if (!existsSync(VENV_PY)) {
      const existing = candidates.find(p => hasCoreDeps(p, profile))
      if (existing) return existing
    }

    // 3. 仅懒安装隔离环境中的依赖；缺少系统程序时给出对应平台指引。
    log?.('首次使用，正在自动安装 Python 依赖（仅一次）…')
    const base = candidates[0]
    const uv = runtime.command('uv')
    if (uv) {
      await installWithUv(uv, log, requirements, base)
    } else if (base || existsSync(VENV_PY)) {
      await installWithVenv(base, log, requirements)
    } else {
      throw new Error(`未找到可用的 Python 3.9+。请先运行：${pythonInstallHint()}；安装后重启 DSH。Windows 可用 npx dsh-video-understand doctor --lite --fix --install-system-deps`)
    }

    if (!hasCoreDeps(VENV_PY, profile)) {
      throw new Error(`依赖安装后校验失败，请运行 npx dsh-video-understand doctor 查看详情`)
    }
    log?.('环境就绪 ✅')
    return VENV_PY
  })().finally(() => {
    // 成功后下次走 .venv 快速路径；失败后允许重试
    ensuring = null
  })
  return ensuring
}
