from pathlib import Path
import json,hashlib,tarfile,datetime
r=Path('${RUN_ROOT}')
campaigns=['tiered-defaults-20261205','tiered-defaults-nvml-retry-20261205','tiered-final-validation-20261205','tiered-h200-recovery-20261205']
for c,label in [('tiered-defaults-nvml-retry-20261205','duplex-budget'),('tiered-final-validation-20261205','final-budget'),('tiered-h200-recovery-20261205','h200-recovered')]:
 assert (r/'runs'/c/label/'completed').exists(),(c,'not ready to archive as final evidence')
allowed={'.json','.yaml','.yml','.py','.sh','.log','.csv','.txt'}
files=set()
for c in campaigns:
 for p in (r/'runs'/c).rglob('*'):
  if p.is_file() and (p.suffix in allowed or p.name=='completed') and 'quality-audio' not in p.parts:files.add(p)
decision=r/'runs/tiered-final-decision-20261205.json'
files.add(decision)
files.update((r/'runs').glob('tiered*.json'))
for p in (r/'scripts').iterdir():
 if p.is_file() and p.suffix in {'.py','.sh'} and ('tiered' in p.name or p.name in ['native_cli_phases_20261205.py','startup_shutdown_trace_20261205.py','telemetry.sh']):files.add(p)
for p in (r/'artifacts').glob('*tiered*'):
 if p.is_file() and p.suffix in allowed:files.add(p)
index=[]
out=r/'artifacts/tiered-evidence-raw-20261205.tar.gz'
assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for p in sorted(files):
  b=p.read_bytes();b.decode('utf-8')
  name=p.relative_to(r).as_posix()
  index.append({'path':name,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()})
  tar.add(p,arcname=name,recursive=False)
digest=hashlib.sha256(out.read_bytes()).hexdigest()
record={'recorded':datetime.datetime.now().isoformat(),'archive':out.name,'archive_sha256':digest,'scope':'Selected textual raw records include all successful screens and final endpoints, retained failed calibration and invalid nativeC8 round, exact helper/protocol versions, sampled whole-device telemetry and fixed quality vectors. Final full-set WAVs remain locally retained but are not in this text archive. H200 screen32 WAV names were overwritten by the full phase; quality-audio-provenance.json explicitly marks them unavailable. Completed markers are process-run status, not standalone proof of native coverage; final acceptance audit is separate.','files':index}
(r/'artifacts/tiered-evidence-raw-index-20261205.json').write_text(json.dumps(record,indent=2))
print(json.dumps({'archive':str(out),'sha256':digest,'files':len(index),'compressed_bytes':out.stat().st_size}))
