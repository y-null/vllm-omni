from pathlib import Path
import csv,datetime,hashlib,io,json,subprocess,tarfile

root=Path('${RUN_ROOT}')
screen=root/'runs/policy-ablation-r2-20261205'
selected=root/'runs/policy-selected-default-20261205'
assert (screen/'completed').exists() and (selected/'completed').exists()
for repo,expected in [('pr-default-final-docs-20261205','f9b799608a550894813f3b8c6063f72ed0ee83ef'),('pr-policy-selected-default-20261205','cbb8ebaadddb7dcb6f3a9de2a33cfb205dd16da8')]:
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=root/repo,text=True).strip()==expected
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=root/repo,text=True).strip()
final_repo=root/'pr-policy-retained-default-20261205'
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=final_repo,text=True).strip()=='3c1ae5e2540db9f832016f757f662e7806071a8a'
assert not subprocess.check_output(['git','status','--porcelain'],cwd=final_repo,text=True).strip()
start=json.loads((root/'artifacts/policy-ablation-environment-start-20261205.json').read_text())
end={'recorded':datetime.datetime.now().isoformat(),'vllm_files':{}}
for name,value in start['vllm_files'].items():
    p=Path(name)
    actual=dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),mtime=p.stat().st_mtime)
    assert actual==value,(name,'runtime file changed')
    end['vllm_files'][name]=actual
(root/'artifacts/policy-ablation-environment-end-20261205.json').write_text(json.dumps(end,indent=2))
memory={'scope':'Sampled whole-device peak from service launch through all timed HTTP/native phases; no quality scoring. Approximate 2s samples, not instantaneous or model-only memory.','csv_columns':['timestamp','power.draw','clocks.sm','clocks.mem','utilization.gpu','utilization.memory','memory.used','temperature.gpu'],'arms':{}}
runs=[]
for label in ['control','refill-off','prefill-off','generation-wait-off','regular-cap-off','selected-default']:
    run=selected/label if label=='selected-default' else screen/label
    if (screen/(label+'-startup-retry')).exists():run=screen/(label+'-startup-retry')
    assert (run/'completed').exists()
    begin=datetime.datetime.fromisoformat(json.loads((run/'manifest.json').read_text())['created'])
    finish=datetime.datetime.fromisoformat((run/'completed').read_text())
    name='policy-selected-gpu1-20261205.csv' if label=='selected-default' else 'policy-ablation-r2-gpu1-20261205.csv' if label=='control' else 'policy-ablation-resume-gpu1-20261205.csv'
    with (root/'artifacts'/name).open() as f:
        rows=[v for v in csv.reader(f) if begin<=datetime.datetime.strptime(v[0].strip(),'%Y/%m/%d %H:%M:%S.%f')<=finish]
    assert rows
    peak=max(float(v[6].strip().split()[0]) for v in rows)
    memory['arms'][label]={'samples':len(rows),'sampled_peak_MiB':peak,'sampled_peak_GiB':peak/1024,'startup_s':json.loads((run/'ready.json').read_text())['elapsed_s'],'telemetry':name}
    runs.append((run,'selected-default' if label=='selected-default' else 'arms/'+run.name))
(root/'artifacts/policy-ablation-memory-20261205.json').write_text(json.dumps(memory,indent=2))
files={}
def add(p,name):
    assert p.resolve().is_relative_to(root.resolve())
    assert name not in files
    files[name]=p
def tree(path,prefix):
    if not path.exists():return
    for p in sorted(path.rglob('*')):
        if p.is_file() and (p.suffix in ['.json','.jsonl','.yaml','.log','.py'] or p.name=='completed'):
            add(p,prefix+'/'+p.relative_to(path).as_posix())
for run,name in runs:tree(run,name)
tree(screen/'preflight','preflight/screen')
tree(selected/'preflight','preflight/selected')
tree(root/'runs/policy-ablation-20261205/control','failed-startup/initial-control')
tree(screen/'refill-off','failed-startup/refill-600s')
for p in [screen/'summary.json',selected/'combined-summary.json']:add(p,'summaries/'+p.name)
for name in ['policy-final-equivalence-20261205.json','policy-final-equivalence-20261205.log','policy-final-config-tests-20261205.log','policy-final-hooks-20261205.log','policy-final-proof-deploy-20261205.yaml','policy-final-validation-receipt-20261205.json','auto-buckets-cpu-20261205.log','auto-buckets-hooks-20261205.log','auto-buckets-cuda-20261205.log','native-cli-reentry-20261205.log','policy-selected-preflight-20261205.log','policy-selected-config-tests-20261205.log','policy-selected-hooks-20261205.log','policy-ablation-environment-start-20261205.json','policy-ablation-environment-end-20261205.json','policy-ablation-memory-20261205.json','policy-ablation-r2-gpu1-20261205.csv','policy-ablation-resume-gpu1-20261205.csv','policy-selected-gpu1-20261205.csv']:
    p=root/'artifacts'/name
    assert p.exists(),name
    add(p,'validation/'+name)
for name in ['ablate_default_policies_r2_20261205.py','ablate_default_policies_resume_20261205.py','confirm_selected_policy_defaults_20261205.py','preflight_policy_arms_r2_20261205.py','preflight_selected_policy_defaults_20261205.py','analyze_policy_ablation_r2_20261205.py','analyze_policy_ablation_final_20261205.py','native_cli_phases_20261205.py','startup_shutdown_trace_20261205.py','package_policy_records_20261205.py']:
    add(root/'scripts'/name,'harness/'+name)

decision={'final_head':'3c1ae5e2540db9f832016f757f662e7806071a8a','selected_measured_arm':'refill-off','selected_original_directory':'refill-off-startup-retry','model_tested_python_source':'f9b799608a550894813f3b8c6063f72ed0ee83ef','final_equivalence_proof':'validation/policy-final-equivalence-20261205.json','all_off_experiment_note':'The historical selected-default campaign label denotes the evaluated ALL-OFF candidate cbb8ebaad, not the finally retained defaults. Original records are preserved.','decision':'Retain AR admission4/100ms and generation4/25ms/cap16 conservatively for throughput; remove refill activation, workers0, equivalent min-running1 and graph-sizing boolean. Automatic buckets and explicit-list priority remain. All-off first audio improves, but C64 mean and raw native stall are higher; per-knob causality and native stability are unproven.','quality':'No new WER/SIM/UTMOS scoring; prior full1088 evidence is retained separately. Chunk25/left3/CFM5/micro4 unchanged.'}
data=json.dumps(decision,indent=2).encode()
decision_path=root/'artifacts/policy-final-decision-20261205.json'
decision_path.write_bytes(data)
add(decision_path,'final-decision.json')
out=root/'artifacts/policy-evidence-raw-20261205.tar.gz'
with tarfile.open(out,'x:gz') as archive:
    for name,p in sorted(files.items()):
        data=p.read_bytes()
        info=tarfile.TarInfo(name); info.size=len(data)
        archive.addfile(info,io.BytesIO(data))
print(json.dumps({'archive':str(out),'files':len(files),'bytes':out.stat().st_size,'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'memory':memory['arms']},indent=2))
