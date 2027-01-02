import { spawnSync } from 'node:child_process'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { detectPython, hasCoreDeps } from '../dsh/env.mjs'
import { runtime, pythonInstallHint, mediaInstallHint } from '../dsh/runtime.mjs'
const root=path.join(path.dirname(fileURLToPath(import.meta.url)), '..')
const argv=process.argv.slice(3)
const [command,...args]=argv
const help=`AVIS DynamicVideoBench (local, no API calls by default)
  dsh-video-understand benchmark generate --out ./dvb [--quick] [--with-audio]
  dsh-video-understand benchmark test --dataset ./dvb
  dsh-video-understand benchmark test --dataset ./dvb --out ./report --run --budget-cny 0.5
  dsh-video-understand benchmark audit --audit
  dsh-video-understand benchmark compare --help
Use a new directory per generation / report. Default: 50 visual clips; --quick: 12.
Generate defaults to visual-only (no FFmpeg flite required). --with-audio includes local synthetic speech.
Only test --run (or explicit expert compare/audit --run) can call a model. Set credentials in environment.
  test --help: official DeepSeek Flash or opt-in experimental OpenAI-compatible adapter.
  If dependencies are missing: dsh-video-understand doctor --lite --fix
`
if (!command || command==='--help' || command==='-h') { console.log(help); process.exit(0) }
const scripts = {generate:'generate.py', test:'benchmark.py', audit:'no_video.py', compare:'compare.py'}
if (!Object.hasOwn(scripts,command)) { console.error(help); process.exit(2) }
const script=path.join(root,'experiments','dynamic_video_bench',scripts[command])
const python=detectPython('lite')
if (!python) { console.error(pythonInstallHint()); process.exit(2) }
if (!hasCoreDeps(python,'lite')) {
  console.error('Install lightweight dependencies first: npx dsh-video-understand doctor --lite --fix')
  process.exit(2)
}
const media=runtime.media()
if (command==='generate' || (['test','compare'].includes(command) && args.includes('--run'))) {
  if (!media.ffmpeg || !media.ffprobe) { console.error(mediaInstallHint()); process.exit(2) }
}
const extra=command==='generate' && !args.includes('--with-audio') && !args.includes('--visual-only') ? ['--visual-only'] : []
const forwarded=command==='generate'?args.filter(a=>a!=='--with-audio'):args
const result=spawnSync(python,['-B',script,...forwarded,...extra],{env:{...media.env,PYTHONUTF8:'1'},stdio:'inherit',windowsHide:true})
if(result.error)console.error('Benchmark could not start:', result.error.code || 'process error')
process.exit(result.status ?? 2)
