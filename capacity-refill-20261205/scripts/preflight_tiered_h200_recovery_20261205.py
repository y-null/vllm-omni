from dataclasses import asdict
import json
from pathlib import Path
import yaml
from tiered_h200_recovery_20261205 import ROOT,CAMP,HEAD,config
from vllm_omni.config.stage_config import load_deploy_config,_apply_platform_overrides
out=CAMP/'preflight';out.mkdir(parents=True,exist_ok=False)
c=config('minicpmo_4_5_duplex_h200.yaml',None)
p=out/'h200-recovered.yaml';p.write_text(yaml.safe_dump(c))
d=_apply_platform_overrides(load_deploy_config(p),platform='cuda')
snap=json.loads(json.dumps(dict(stages=[asdict(s) for s in d.stages],connectors=d.connectors,session_mode=d.session_mode,duplex_session=asdict(d.duplex_session)),default=str))
prior=json.loads((ROOT/'runs/tiered-defaults-20261205/preflight/h200-profile.effective.json').read_text())
def flat(x,p=''):
 if isinstance(x,dict):return {k:v for a,b in x.items() for k,v in flat(b,p+'.'+str(a)).items()}
 if isinstance(x,list):return {k:v for a,b in enumerate(x) for k,v in flat(b,p+'.'+str(a)).items()}
 return {p:x}
a,b=map(flat,[prior,snap])
diff=[{'path':k,'before':a.get(k),'after':b.get(k)} for k in sorted(set(a)|set(b)) if a.get(k)!=b.get(k)]
assert len(diff)==1 and diff[0]['path'].endswith('.code2wav_bfloat16_attention_cache') and diff[0]['after'] is False,diff
(out/'h200-recovered.config.json').write_text(json.dumps(c,indent=2))
(out/'h200-recovered.effective.json').write_text(json.dumps(snap,indent=2))
(out/'effective-diff.json').write_text(json.dumps(diff,indent=2))
(out/'completed').write_text(HEAD)
print('one-key effective recovery verified',diff)
