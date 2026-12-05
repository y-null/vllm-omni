from dataclasses import asdict
import ast,json
from pathlib import Path
import yaml
from tiered_validation_20261205 import ROOT,REPO,HEAD,config
from vllm_omni.config.stage_config import load_deploy_config,_apply_platform_overrides
def function_source(p):
 s=p.read_text();n=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name=='config')
 return ast.get_source_segment(s,n)
assert function_source(ROOT/'scripts/tiered_validation_20261205.py')==function_source(ROOT/'scripts/tiered_final_validation_20261205.py')
base=ROOT/'runs/tiered-final-validation-20261205/preflight-candidates'
base.mkdir(parents=True,exist_ok=False)
for replicas,label in [(2,'duplex-budget'),(3,'duplex-three-budget')]:
 out=base/str(replicas);out.mkdir()
 c=config('minicpmo_4_5.yaml',None,replicas)
 p=out/'final-budget.yaml';p.write_text(yaml.safe_dump(c))
 d=_apply_platform_overrides(load_deploy_config(p),platform='cuda')
 snap=json.loads(json.dumps(dict(stages=[asdict(s) for s in d.stages],connectors=d.connectors,session_mode=d.session_mode,duplex_session=asdict(d.duplex_session)),default=str))
 prior=json.loads((ROOT/'runs/tiered-defaults-20261205/preflight'/(label+'.effective.json')).read_text())
 assert snap==prior,(replicas,'unexpected effective config change')
 (out/'final-budget.config.json').write_text(json.dumps(c,indent=2))
 (out/'final-budget.effective.json').write_text(json.dumps(snap,indent=2))
 (out/'completed').write_text(HEAD)
 print(replicas,'final candidate effective snapshot exactly matches measured candidate')
