from dataclasses import asdict
import json
from pathlib import Path
import yaml
from vllm_omni.config.stage_config import load_deploy_config, _apply_platform_overrides

root=Path('${RUN_ROOT}')
repo=root/'pr-policy-selected-default-20261205'
campaign=root/'runs/policy-selected-default-20261205'
out=campaign/'preflight'
out.mkdir(parents=True,exist_ok=True)
def effective(path):
    d=_apply_platform_overrides(load_deploy_config(path),platform='cuda')
    return dict(stages=[asdict(v) for v in d.stages],connectors=d.connectors,
                session_mode=d.session_mode,duplex_session=asdict(d.duplex_session))
def flatten(value,prefix=''):
    if isinstance(value,dict):
        return {k:v for a,b in value.items() for k,v in flatten(b,prefix+'.'+str(a)).items()}
    if isinstance(value,list):
        return {k:v for a,b in enumerate(value) for k,v in flatten(b,prefix+'.'+str(a)).items()}
    return {prefix:value}
control_config={'base_config':str(repo/'vllm_omni/deploy/minicpmo_4_5.yaml'),'duplex_session':{'max_sessions':16,'collect_stats':True}}
control_path=out/'selected-default.yaml'
control_path.write_text(yaml.safe_dump(control_config))
baseline=effective(control_path)
left=flatten(baseline)
(out/'selected-default.config.json').write_text(json.dumps(control_config,indent=2))
(out/'selected-default.effective.json').write_text(json.dumps(baseline,default=str,indent=2))
(out/'selected-default.effective-diff.json').write_text('[]')
base=yaml.safe_load((repo/'vllm_omni/deploy/minicpmo_4_5.yaml').read_text())

previous=json.loads((root/'runs/policy-ablation-r2-20261205/preflight/control.effective.json').read_text())
before=flatten(previous)
after=flatten(json.loads(json.dumps(baseline,default=str)))
differences=[dict(path=k,control=before.get(k),selected=after.get(k)) for k in sorted(set(before)|set(after)) if before.get(k)!=after.get(k)]
assert all('additional_config' in v['path'] and any(v['path'].startswith('.stages.'+str(i)+'.') for i in [1,2]) for v in differences),differences
(out/'selected-default.effective-diff.json').write_text(json.dumps(differences,indent=2))
(out/'completed').write_text('Selected source differs only in the studied scheduler configuration.')
print(json.dumps(differences,indent=2))
