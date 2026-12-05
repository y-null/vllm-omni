from dataclasses import asdict
import json
from pathlib import Path
import yaml
from vllm_omni.config.stage_config import load_deploy_config, _apply_platform_overrides

root=Path('${RUN_ROOT}')
repo=root/'pr-default-final-docs-20261205'
campaign=root/'runs/policy-ablation-r2-20261205'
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
control_path=out/'control.yaml'
control_path.write_text(yaml.safe_dump(control_config))
baseline=effective(control_path)
left=flatten(baseline)
(out/'control.config.json').write_text(json.dumps(control_config,indent=2))
(out/'control.effective.json').write_text(json.dumps(baseline,default=str,indent=2))
(out/'control.effective-diff.json').write_text('[]')
base=yaml.safe_load((repo/'vllm_omni/deploy/minicpmo_4_5.yaml').read_text())
arms=[('refill-off',1,'minicpmo_talker_refill_coalesce',False),
      ('prefill-off',1,'ar_prefill_admission_min_batch',0),
      ('generation-wait-off',2,'generation_max_wait_ms',0),
      ('regular-cap-off',2,'generation_max_regular_batch',0)]
for label,stage,key,value in arms:
    config=dict(control_config)
    original=next(v for v in base['platforms']['cuda']['stages'] if v['stage_id']==stage)
    options=dict(original['additional_config'],**{key:value})
    config['platforms']={'cuda':{'stages':[{'stage_id':stage,'additional_config':options}]}}
    path=out/(label+'.yaml')
    path.write_text(yaml.safe_dump(config))
    snapshot=effective(path)
    right=flatten(snapshot)
    differences=[dict(path=k,control=left.get(k),arm=right.get(k)) for k in sorted(set(left)|set(right)) if left.get(k)!=right.get(k)]
    assert len(differences)==1 and differences[0]['path'].endswith('.'+key),(label,differences)
    (out/(label+'.effective.json')).write_text(json.dumps(snapshot,default=str,indent=2))
    (out/(label+'.effective-diff.json')).write_text(json.dumps(differences,indent=2))
    (out/(label+'.config.json')).write_text(json.dumps(config,indent=2))
    print(label,differences,flush=True)
(out/'completed').write_text('All four arms differ from the control by exactly one resolved configuration leaf.')
