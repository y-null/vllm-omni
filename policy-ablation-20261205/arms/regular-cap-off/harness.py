import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request
import yaml

root=Path('${RUN_ROOT}')
repo=root/'pr-default-final-docs-20261205'
model='${MODEL}'
expected='f9b799608a550894813f3b8c6063f72ed0ee83ef'
port=18965
arms=[('control',None,None,None),
      ('refill-off',1,'minicpmo_talker_refill_coalesce',False),
      ('prefill-off',1,'ar_prefill_admission_min_batch',0),
      ('generation-wait-off',2,'generation_max_wait_ms',0),
      ('regular-cap-off',2,'generation_max_regular_batch',0)]
campaign=root/'runs/policy-ablation-r2-20261205'
campaign.mkdir(exist_ok=True)
env=dict(os.environ,PYTHONPATH=str(repo),HF_HOME='${HF_HOME}',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
for key in list(env):
    if key.startswith('SEED_TTS_') or key in ['VLLM_WORKER_MULTIPROC_METHOD','TOKENIZERS_PARALLELISM']:
        env.pop(key)
assert env.get('CUDA_VISIBLE_DEVICES')=='1'
client_helper=root/'scripts/native_cli_phases_20261205.py'
child=None
server=None
def terminate(proc):
    if proc and proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=40)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait()
def stop(*_):raise SystemExit(130)
signal.signal(signal.SIGTERM,stop)
signal.signal(signal.SIGINT,stop)
for label,stage,key,value in arms:
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
    assert revision==expected
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=repo,text=True).strip()
    out=campaign/label
    if (out/'completed').exists():
        print(label,'retained completed result',flush=True)
        continue
    if out.exists():
        out=campaign/(label+'-startup-retry')
    out.mkdir()
    config={'base_config':str(repo/'vllm_omni/deploy/minicpmo_4_5.yaml'),
            'duplex_session':{'max_sessions':16,'collect_stats':True}}
    if stage is not None:
        base=yaml.safe_load((repo/'vllm_omni/deploy/minicpmo_4_5.yaml').read_text())
        original=next(v for v in base['platforms']['cuda']['stages'] if v['stage_id']==stage)
        options=dict(original.get('additional_config',{}),**{key:value})
        config['platforms']={'cuda':{'stages':[{'stage_id':stage,'additional_config':options}]}}
    config_path=out/'deploy.yaml'
    config_path.write_text(yaml.safe_dump(config))
    plan=campaign/'preflight'
    expected_config=json.loads((plan/(label+'.config.json')).read_text())
    assert config==expected_config,(label,'configuration differs from CPU-validated plan')
    for suffix in ['effective.json','effective-diff.json']:
        (out/suffix).write_bytes((plan/(label+'.'+suffix)).read_bytes())
    command=[os.sys.executable,str(root/'scripts/startup_shutdown_trace_20261205.py'),'serve',model,'--omni','--trust-remote-code','--host','127.0.0.1','--port',str(port),'--deploy-config',str(config_path),'--stage-init-timeout','1200','--init-timeout','1500']
    common=['vllm','bench','serve','--omni','--model',model,'--tokenizer',model,'--trust-remote-code',
            '--host','127.0.0.1','--port',str(port),'--request-rate','inf','--disable-shuffle','--seed','0',
            '--save-result','--save-detailed','--result-dir',str(out),'--ready-check-timeout-sec','0']
    http=common+['--backend','openai-chat-omni','--endpoint','/v1/chat/completions',
                 '--dataset-name','seed-tts','--dataset-path','${SEED_TTS_DATA}',
                 '--seed-tts-locale','en','--no-oversample',
                 '--extra-body',json.dumps({'modalities':['text','audio'],'chat_template_kwargs':{'enable_thinking':False,'use_tts_template':True}}),
                 '--percentile-metrics','ttft,tpot,e2el,audio_ttfp,audio_rtf,audio_duration']
    commands=[]
    for name,c,n,w in [('c1',1,32,2),('c4',4,32,4),('c16',16,256,16),('c32',32,512,32),('c64-r1',64,1088,0),('c64-r2',64,1088,0)]:
        commands.append(http+['--max-concurrency',str(c),'--num-prompts',str(n),'--num-warmups',str(w),'--result-filename',name+'.json'])
    commands.append(common+['--backend','openai-realtime-duplex','--endpoint','/v1/realtime',
                '--dataset-name','omni-duplex-eval','--dataset-path',str(root/'data/duplex-default-120/samples.json'),
                '--duplex-eval-split','PR_correction','--duplex-eval-mix','question',
                '--duplex-eval-response-root',str(out/'responses'),
                '--max-concurrency','8','--num-prompts','16','--num-warmups','0','--result-filename','duplex-c8-n16.json'])
    manifest=dict(created=datetime.datetime.now().isoformat(),revision=revision,label=label,changed_parameter=None if stage is None else {'stage':stage,'key':key,'value':value},
                  server=command,commands=commands,client_process_reuse=True,quality_scoring=False,
                  unchanged={'chunk':25,'left_context':3,'cfm_steps':5,'code2wav_replicas':4,'ngram':7},
                  shutdown_trace_only=True, startup_only_overrides={'stage_init_timeout':1200,'init_timeout':1500}, scope='single-factor screen; same-card fresh services; common control; two timed C64 passes without full quality rescoring')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (out/'commands.json').write_text(json.dumps(commands,indent=2))
    (out/'harness.py').write_bytes(Path(__file__).read_bytes())
    (out/'client-helper.py').write_bytes(client_helper.read_bytes())
    try:
        started=time.monotonic()
        with (out/'server.log').open('w') as log:
            server=subprocess.Popen(command,cwd=repo,env=dict(env,POLICY_RUN_DIR=str(out)),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        while True:
            if server.poll() is not None:raise RuntimeError(('server exit',server.returncode))
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=2) as response:
                    if response.status==200:break
            except Exception:pass
            if time.monotonic()-started>1800:raise TimeoutError('readiness')
            time.sleep(4)
        (out/'ready.json').write_text(json.dumps({'elapsed_s':time.monotonic()-started}))
        with (out/'client.log').open('w') as log:
            child=subprocess.Popen([os.sys.executable,str(client_helper),str(out/'commands.json')],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            code=child.wait(timeout=1200)
        child=None
        assert code==0,('client',code)
        (out/'completed').write_text(datetime.datetime.now().isoformat())
        print(label,'completed',flush=True)
    except BaseException as error:
        (out/'failure.json').write_text(json.dumps({'error':repr(error),'time':datetime.datetime.now().isoformat()}))
        raise
    finally:
        terminate(child)
        terminate(server)
        child=server=None
(campaign/'completed').write_text(datetime.datetime.now().isoformat())
