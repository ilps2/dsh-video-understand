// Shared, read-only runtime discovery: never install executables or change system PATH.
import { spawnSync } from 'node:child_process'
import { existsSync, readdirSync } from 'node:fs'
import path from 'node:path'

export const WINDOWS_PYTHON_INSTALL = 'winget install --id Python.Python.3.12 --exact --source winget'
export const WINDOWS_FFMPEG_INSTALL = 'winget install "FFmpeg (Essentials Build)" --exact --source winget'

export function createRuntimeDiscovery({
  platform = process.platform,
  env = process.env,
  exists = existsSync,
  list = (dir) => readdirSync(dir, { withFileTypes: true }).filter(e => e.isDirectory()).map(e => e.name),
  run = (cmd, args, childEnv = env) => spawnSync(cmd, args, {
    env: childEnv, encoding: 'utf8', timeout: 5000, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'],
  }),
} = {}) {
  const win = platform === 'win32'
  const p = win ? path.win32 : path.posix
  const read = (k) => {
    const key = win ? Object.keys(env).find(x => x.toUpperCase() === k.toUpperCase()) : k
    return env[key]
  }
  const unique = (xs) => [...new Map(xs.filter(Boolean).map(s => [win ? s.toLowerCase() : s, s])).values()]
  const absolute = (s) => typeof s === 'string' && p.isAbsolute(s)
  const under = (root, ...parts) => root && absolute(root) ? p.join(root, ...parts) : null
  const dirs = unique((read('PATH') || '').split(p.delimiter).map(s => s.trim().replace(/^"|"$/g, '')).filter(absolute))
  const subdirs = (dir, pattern) => {
    if (!dir) return []
    try { return list(dir).filter(n => /^[A-Za-z0-9_.-]+$/.test(n) && n !== '.' && n !== '..' && pattern.test(n)).slice(0, 40).map(n => p.join(dir, n)) }
    catch { return [] }
  }
  const fromDirs = (name, roots = dirs) => unique(roots.map(d => under(d, win ? name + '.exe' : name)).filter(f => f && exists(f)))
  const isStoreAlias = (f) => win && /[\\/]WindowsApps[\\/]/i.test(f)
  const pathDirs = [...dirs]
  const local = read('LOCALAPPDATA'), home = read('USERPROFILE'), programFiles = read('ProgramFiles')
  if (win) {
    pathDirs.push(under(local, 'Microsoft', 'WinGet', 'Links'), under(programFiles, 'WinGet', 'Links'),
      under(home, 'scoop', 'shims'), under(read('ChocolateyInstall') || read('ProgramData'), ...(read('ChocolateyInstall') ? ['bin'] : ['chocolatey', 'bin'])))
  } else {
    if (platform === 'darwin') pathDirs.push('/opt/homebrew/bin', '/usr/local/bin')
    pathDirs.push('/usr/local/bin', '/usr/bin', '/bin', under(read('HOME'), '.local', 'bin'), under(read('HOME'), '.cargo', 'bin'))
  }
  const toolDirs = unique(pathDirs)
  const safeRun = (cmd, args, childEnv) => {
    try { return run(cmd, args, childEnv) || { status: null } } catch { return { status: null } }
  }

  function probePython(file) {
    if (!file) return null
    if (!absolute(file)) {
      if (!/^(python3?|python3?\.exe)$/i.test(file)) return null
      file = fromDirs(file.replace(/\.exe$/i, ''), toolDirs).find(f => !isStoreAlias(f))
    }
    if (!file || isStoreAlias(file)) return null
    const r = safeRun(file, ['-I', '-c', 'import sys, json; print(json.dumps([sys.version_info.major, sys.version_info.minor, sys.executable]))'])
    if (r.status !== 0) return null
    try {
      const [major, minor, executable] = JSON.parse(String(r.stdout).trim())
      return major === 3 && minor >= 9 && absolute(executable) && !isStoreAlias(executable) && exists(executable)
        ? { path: executable, version: `${major}.${minor}` } : null
    } catch { return null }
  }

  function pythonCandidates() {
    const candidates = [...fromDirs('python3', toolDirs), ...fromDirs('python', toolDirs)]
    if (win) {
      for (const root of [under(local, 'Programs', 'Python'), programFiles, read('ProgramFiles(x86)')]) {
        candidates.push(...subdirs(root, /^Python3\d+(?:-\d+)?$/i).sort((a, b) => b.localeCompare(a, undefined, { numeric: true })).map(d => p.join(d, 'python.exe')))
      }
      // The Windows launcher can list registered interpreters without starting or installing one.
      const launches = unique([...fromDirs('py', toolDirs), under(local, 'Programs', 'Python', 'Launcher', 'py.exe'), under(read('SystemRoot'), 'py.exe')])
      for (const launcher of launches.filter(f => f && !isStoreAlias(f) && exists(f)).slice(0, 3)) {
        const r = safeRun(launcher, ['-0p'])
        if (r.status !== 0) continue
        for (const line of String(r.stdout || '').split(/\r?\n/)) {
          const m = line.match(/([A-Za-z]:[\\/].*?\.exe)\s*$/i)
          if (m && exists(m[1])) candidates.push(m[1])
        }
      }
    }
    return unique(candidates.filter(f => f && !isStoreAlias(f) && exists(f))).slice(0, 24)
  }

  function command(name) {
    return fromDirs(name, toolDirs).find(f => !win || name !== 'python' || !isStoreAlias(f)) || null
  }
  function withPath(prefixes) {
    // Windows environment keys are case-insensitive. Emit exactly one PATH key.
    const out = { ...env }
    for (const key of Object.keys(out)) if (win ? key.toUpperCase() === 'PATH' : key === 'PATH') delete out[key]
    out.PATH = unique([...prefixes, ...toolDirs]).join(p.delimiter)
    return out
  }

  function media() {
    const override = read('VIDEO_UNDERSTAND_FFMPEG_DIR')
    const search = override ? (absolute(override) ? [override] : []) : [...toolDirs]
    if (!override && win) {
      for (const root of [under(local, 'Microsoft', 'WinGet', 'Packages'), under(programFiles, 'WinGet', 'Packages')]) {
        for (const pkg of subdirs(root, /^Gyan\.FFmpeg(?:\.|_)/i)) {
          search.push(under(pkg, 'bin'))
          for (const nested of subdirs(pkg, /^ffmpeg-/i)) search.push(under(nested, 'bin'))
        }
      }
      search.push(under(home, 'scoop', 'apps', 'ffmpeg', 'current', 'bin'), under(home, 'scoop', 'apps', 'ffmpeg-essentials', 'current', 'bin'))
    }
    const mediaDirs = unique(search)
    const working = (file, name) => {
      if (!file || !exists(file)) return false
      const r = safeRun(file, ['-version'])
      return r.status === 0 && new RegExp('^' + name + ' version\\b', 'im').test(String(r.stdout || '') + '\n' + String(r.stderr || ''))
    }
    const ffmpegPaths = fromDirs('ffmpeg', mediaDirs)
    const ffprobePaths = fromDirs('ffprobe', mediaDirs)
    let ffmpeg = null, ffprobe = null
    // Prefer a matched pair of binaries. Accept separate PATH entries if both work.
    for (const f of ffmpegPaths) {
      if (!working(f, 'ffmpeg')) continue
      ffmpeg ||= f
      const probe = p.join(p.dirname(f), win ? 'ffprobe.exe' : 'ffprobe')
      if (working(probe, 'ffprobe')) { ffmpeg = f; ffprobe = probe; break }
    }
    ffprobe ||= ffprobePaths.find(f => working(f, 'ffprobe')) || null
    return { ffmpeg, ffprobe, env: withPath(unique([ffmpeg && p.dirname(ffmpeg), ffprobe && p.dirname(ffprobe)])) }
  }

  return { probePython, pythonCandidates, command, media }
}

export const runtime = createRuntimeDiscovery()
export function mediaInstallHint(platform = process.platform) {
  return platform === 'win32' ? WINDOWS_FFMPEG_INSTALL : platform === 'darwin' ? 'brew install ffmpeg' : 'sudo apt install ffmpeg'
}
export function pythonInstallHint(platform = process.platform) {
  return platform === 'win32' ? WINDOWS_PYTHON_INSTALL : platform === 'darwin' ? 'brew install python@3.12' : 'sudo apt install python3 python3-venv'
}
