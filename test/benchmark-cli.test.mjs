import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
const root=path.join(path.dirname(fileURLToPath(import.meta.url)),'..')
const cli=path.join(root,'bin','doctor.mjs')
const tmp=mkdtempSync(path.join(os.tmpdir(),'avis-bench-cli-'))
const dataset=path.join(tmp,'新题 dataset')
const env={...process.env}
// Offline test cannot accidentally use an externally configured key.
for(const k of ['DEEPSEEK_API_KEY','LLM_API_KEY','AVIS_BENCHMARK_API_KEY'])delete env[k]
function run(args,expected=0) {
  const r=spawnSync(process.execPath,[cli,'benchmark',...args],{env,encoding:'utf8',timeout:240000,maxBuffer:4*1024*1024})
  assert.equal(r.status,expected,r.error?.message || r.stderr || r.stdout)
  return r.stdout
}
try {
  assert.match(run(['--help']),/DynamicVideoBench/)
  run(['generate','--quick','--out',dataset,'--workers','2'])
  const manifest=JSON.parse(readFileSync(path.join(dataset,'manifest.json'),'utf8'))
  assert.equal(manifest.count,12);assert.equal(manifest.visual_only,true)
  const preflight=JSON.parse(run(['test','--dataset',dataset]))
  assert.equal(preflight.visual_questions,22);assert.equal(preflight.paid_calls,0)
  run(['test','--dataset',dataset,'--run','--out',path.join(tmp,'report'),'--budget-cny','0.1'],2)
  if (env.VIDEO_UNDERSTAND_PYTHON) {
    const worker=spawnSync(env.VIDEO_UNDERSTAND_PYTHON,['-B',path.join(root,'test','benchmark-worker-smoke.py'),dataset],{env,encoding:'utf8',timeout:90000})
    assert.equal(worker.status,0,worker.error?.message || worker.stderr || worker.stdout)
    console.log(worker.stdout.trim())
  }
  console.log('Offline public benchmark: generated 12 verified clips, 22 visual questions; no paid requests.')
} finally {rmSync(tmp,{recursive:true,force:true})}
