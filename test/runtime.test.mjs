import assert from 'node:assert/strict'
import { createRuntimeDiscovery } from '../dsh/runtime.mjs'

const local = 'C:/Users/Unit/AppData/Local'.replaceAll('/', '\\')
const appAlias = local + '\\Microsoft\\WindowsApps\\python.exe'
const launcher = local + '\\Programs\\Python\\Launcher\\py.exe'
const userPython = 'D:\\Custom Install\\python.exe'
const oldPython = 'C:\\OldPython\\python.exe'
const oldFFmpeg = 'C:\\OldMedia\\ffmpeg.exe'
const links = local + '\\Microsoft\\WinGet\\Links'
const ffmpeg = links + '\\ffmpeg.exe'
const ffprobe = links + '\\ffprobe.exe'
const files = new Set([appAlias, launcher, userPython, oldPython, oldFFmpeg, ffmpeg, ffprobe])
const env = { Path: 'C:\\OldPython;C:\\OldMedia;' + local + '\\Microsoft\\WindowsApps', LOCALAPPDATA: local, USERPROFILE: 'C:\\Users\\Unit' }
const calls = []
const run = (cmd, args) => {
  calls.push(cmd)
  if (cmd === launcher) return {status:0,stdout:' -V:3.12 * ' + userPython + '\r\n'}
  if (cmd === userPython) return {status:0,stdout:JSON.stringify([3,12,userPython])}
  if (cmd === oldPython) return {status:0,stdout:JSON.stringify([3,8,oldPython])}
  if (cmd === ffmpeg || cmd === ffprobe) return {status:0,stdout:(cmd === ffmpeg ? 'ffmpeg' : 'ffprobe') + ' version 8.1'}
  return {status:1,stderr:'not runnable'}
}
const fake = (overrides = {}) => createRuntimeDiscovery({
  platform:'win32',env,exists:f=>files.has(f),list:()=>[],run,...overrides,
})
const resolver = fake()
const candidates = resolver.pythonCandidates()
assert(candidates.includes(userPython), 'registered Python with spaces recovered through py launcher')
assert(!candidates.includes(appAlias), 'WindowsApps alias is not executable Python')
assert.equal(resolver.probePython(oldPython), null, 'Python 3.8 is not accepted')
assert.deepEqual(resolver.probePython(userPython), {path:userPython, version:'3.12'})
assert(!calls.includes(appAlias))
const media = resolver.media()
assert.equal(media.ffmpeg,ffmpeg,'unusable PATH copy is not accepted')
assert.equal(media.ffprobe,ffprobe)
assert.equal(media.env.PATH.split(';')[0],links,'stale GUI PATH repaired for child')
assert(!Object.hasOwn(media.env,'Path'),'no duplicate case-insensitive PATH')
assert.equal(env.Path, 'C:\\OldPython;C:\\OldMedia;' + local + '\\Microsoft\\WindowsApps','caller environment unchanged')

const incomplete = fake({exists:f=>files.has(f)&&f!==ffprobe}).media()
assert.equal(incomplete.ffmpeg,ffmpeg)
assert.equal(incomplete.ffprobe,null,'missing ffprobe is reported independently')
const override = fake({env:{...env,VIDEO_UNDERSTAND_FFMPEG_DIR:'C:\\Missing'}}).media()
assert.equal(override.ffmpeg,null,'invalid explicit override does not silently switch binaries')
assert.equal(override.ffprobe,null)

const mac = createRuntimeDiscovery({
  platform:'darwin', env:{PATH:'/usr/bin', HOME:'/Users/unit'},
  exists:f=>['/opt/homebrew/bin/ffmpeg','/opt/homebrew/bin/ffprobe','/opt/homebrew/bin/python3'].includes(f),
  list:()=>[], run:(f)=>({status:0,stdout:f.endsWith('python3')?JSON.stringify([3,12,f]):(f.endsWith('ffprobe')?'ffprobe':'ffmpeg')+' version 8'})
})
assert(mac.pythonCandidates().includes('/opt/homebrew/bin/python3'))
assert.equal(mac.media().ffmpeg,'/opt/homebrew/bin/ffmpeg')
console.log('PASS: runtime discovery (Windows launcher, stale PATH, broken/missing binaries, override, macOS Homebrew)')
