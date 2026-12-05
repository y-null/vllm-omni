from dataclasses import asdict
import json
from pathlib import Path
import yaml
from tiered_validation_20261205 import ROOT,REPO,CAMP,ARMS,HEAD,config
from vllm_omni.config.stage_config import load_deploy_config,_apply_platform_overrides
out=CAMP/'preflight';out.mkdir(parents=True,exist_ok=True)
snapshots={}
for label,filename,pressure,refill,replicas in ARMS:
    c=config(filename,refill,replicas)
    p=out/(label+'.yaml');p.write_text(yaml.safe_dump(c))
    d=_apply_platform_overrides(load_deploy_config(p),platform='cuda')
    snap=dict(stages=[asdict(s) for s in d.stages],connectors=d.connectors,session_mode=d.session_mode,duplex_session=asdict(d.duplex_session))
    snap=json.loads(json.dumps(snap,default=str));snapshots[label]=snap
    stages=d.stages
    expected=replicas or (2 if filename=='minicpmo_4_5.yaml' else 4)
    assert stages[2].num_replicas==expected,(label,stages[2])
    assert stages[2].devices==','.join(['0']*expected)
    assert stages[2].engine_extras['additional_config'].get('generation_max_regular_batch',0)==0
    assert stages[1].max_num_seqs==(16 if refill is not None else 64)
    assert d.duplex_session.max_sessions==16
    assert stages[1].engine_extras['additional_config'].get('minicpmo_talker_refill_coalesce',False)==bool(refill)
    (out/(label+'.config.json')).write_text(json.dumps(c,indent=2))
    (out/(label+'.effective.json')).write_text(json.dumps(snap,indent=2))
    print(label,'replicas',expected,'talker cap',stages[1].max_num_seqs,'pressure',pressure)
def flat(x,p=''):
    if isinstance(x,dict):return {k:v for a,b in x.items() for k,v in flat(b,p+'.'+str(a)).items()}
    if isinstance(x,list):return {k:v for a,b in enumerate(x) for k,v in flat(b,p+'.'+str(a)).items()}
    return {p:x}
a,b=map(flat,[snapshots['refill-off-c16'],snapshots['refill-on-c16']])
diff=[{'path':k,'off':a.get(k),'on':b.get(k)} for k in sorted(set(a)|set(b)) if a.get(k)!=b.get(k)]
assert len(diff)==1 and diff[0]['path'].endswith('.minicpmo_talker_refill_coalesce'),diff
(out/'refill-effective-diff.json').write_text(json.dumps(diff,indent=2))
(out/'completed').write_text(HEAD)
print('refill pair exactly one effective leaf',diff)
