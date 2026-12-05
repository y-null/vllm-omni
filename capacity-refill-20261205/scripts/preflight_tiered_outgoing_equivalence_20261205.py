from pathlib import Path
from dataclasses import asdict
import subprocess,json,hashlib
from vllm_omni.config.stage_config import load_deploy_config,_apply_platform_overrides
r=Path('${RUN_ROOT}')
repo=r/'pr-tiered-final-20261205'
frozen=r/'pr-policy-retained-default-20261205'
head='14074e94618ef98ae00ffac692273680aceb03fe'
def git(*args):return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
assert git('rev-parse','HEAD')==head and not git('status','--porcelain')
changed=git('diff','--name-only','3c1ae5e2540db9f832016f757f662e7806071a8a',head,'--','vllm_omni').splitlines()
assert not [p for p in changed if p.endswith(('.py','.cu','.cpp','.h'))],changed
assert 'bfloat16_attention_cache=read_bool_flag(extra, "code2wav_bfloat16_attention_cache", False)' in (repo/'vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_code2wav.py').read_text()
def snapshot(path,platform):
 d=_apply_platform_overrides(load_deploy_config(path),platform=platform)
 return json.loads(json.dumps(dict(stages=[asdict(s) for s in d.stages],connectors=d.connectors,session_mode=d.session_mode,duplex_session=asdict(d.duplex_session)),default=str))
def digest(d):return hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()
rows=[]
for name,reference in [
 ('minicpmo_4_5.yaml','runs/tiered-final-validation-20261205/preflight/final-budget.effective.json'),
 ('minicpmo_4_5_turn.yaml','runs/tiered-defaults-20261205/preflight/turn-budget.effective.json'),
 ('minicpmo_4_5_duplex_h200.yaml','runs/tiered-h200-recovery-20261205/preflight/h200-recovered.effective.json')]:
 a=snapshot(repo/'vllm_omni/deploy'/name,'cuda')
 b=json.loads((r/reference).read_text())
 original_collect=a['duplex_session']['collect_stats']
 a['duplex_session']['collect_stats']=True
 normalizations=['collect_stats=True measurement instrumentation; shipped inference settings unchanged']
 if 'h200' in name:
  for d in [a,b]:d['connectors']['connector_of_shared_memory']['extra'].setdefault('code2wav_bfloat16_attention_cache',False)
  normalizations.append('omitted BF16 storage-cache key uses the verified existing read_bool_flag False default')
 assert a==b,(name,'effective mismatch')
 rows.append({'profile':name,'measured_snapshot':reference,'shipped_collect_stats':original_collect,'normalizations':normalizations,'matching_canonical_sha256':digest(a)})
unchanged=[]
for platform in ['npu','rocm','xpu','musa']:
 for name in ['minicpmo_4_5.yaml','minicpmo_4_5_turn.yaml']:
  a=snapshot(repo/'vllm_omni/deploy'/name,platform);b=snapshot(frozen/'vllm_omni/deploy'/name,platform)
  assert a==b,(platform,name,'unexpected nonCUDA default change')
  unchanged.append(platform+'/'+name)
result={'outgoing_head':head,'frozen_benchmark_head':'bed37e268ad541f5d5bf1e3e67d1206aa6799640','production_python_cuda_identity_to_published_3c1':True,'cuda_profile_equivalence':rows,'unchanged_nonCUDA_defaults_since_bed37':unchanged,'scope':'Effective configuration proof, not hardware qualification; H200 is a CUDA-specific named profile. Inherited multiGPU replica counts are covered by config regressions, not model-service benchmarks.'}
(r/'artifacts/tiered-outgoing-equivalence-20261205.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
