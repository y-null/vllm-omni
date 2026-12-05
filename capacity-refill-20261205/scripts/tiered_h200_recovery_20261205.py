import datetime,json,os,signal,subprocess,time,urllib.request
from pathlib import Path
import yaml

ROOT=Path('${RUN_ROOT}')
REPO=ROOT/'pr-policy-retained-default-20261205'
HEAD='bed37e268ad541f5d5bf1e3e67d1206aa6799640'
CAMP=ROOT/'runs/tiered-h200-recovery-20261205'
MODEL='${MODEL}'
ARMS=[('h200-recovered','minicpmo_4_5_duplex_h200.yaml',False,None,None)]

def config(filename,refill,replicas=None):
    d={'base_config':str(REPO/'vllm_omni/deploy'/filename),'duplex_session':{'max_sessions':16,'collect_stats':True}}
    if refill is not None:
        base=yaml.safe_load((REPO/'vllm_omni/deploy/minicpmo_4_5.yaml').read_text())
        options=dict(next(s for s in base['platforms']['cuda']['stages'] if s['stage_id']==1)['additional_config'])
        options['minicpmo_talker_refill_coalesce']=refill
        d['platforms']={'cuda':{'stages':[{'stage_id':1,'max_num_seqs':16,'additional_config':options}]}}
    if replicas is not None:
        assert refill is None
        d['platforms']={'cuda':{'stages':[{'stage_id':2,'num_replicas':replicas,'devices':','.join(['0']*replicas)}]}}
    d['connectors']={'connector_of_shared_memory':{'extra':{'code2wav_bfloat16_attention_cache':False}}}
    return d
def stop(proc):
    if proc is not None and proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=40)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL);proc.wait()
def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='1'
    CAMP.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONPATH=str(REPO),HF_HOME='${HF_HOME}',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    for k in list(env):
        if k.startswith('SEED_TTS_') or k in ['VLLM_WORKER_MULTIPROC_METHOD','TOKENIZERS_PARALLELISM']:env.pop(k)
    def interrupt(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    signal.signal(signal.SIGINT,interrupt)
    failures=[]
    for label,filename,pressure,refill,replicas in ARMS:
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==HEAD
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=REPO,text=True).strip()
        out=CAMP/label
        if (out/'completed').exists():
            print(label,'retained completed result',flush=True);continue
        assert not out.exists(),('preserve previous attempt, choose explicit retry',out)
        out.mkdir()
        cp=out/'deploy.yaml';cp.write_text(yaml.safe_dump(config(filename,refill,replicas)))
        expected=json.loads((CAMP/'preflight'/(label+'.config.json')).read_text())
        assert config(filename,refill,replicas)==expected
        (out/'effective.json').write_bytes((CAMP/'preflight'/(label+'.effective.json')).read_bytes())
        common=['vllm','bench','serve','--omni','--model',MODEL,'--tokenizer',MODEL,'--trust-remote-code','--host','127.0.0.1','--port','18966','--request-rate','inf','--disable-shuffle','--seed','0','--save-result','--save-detailed','--result-dir',str(out),'--ready-check-timeout-sec','0']
        http=common+['--backend','openai-chat-omni','--endpoint','/v1/chat/completions','--dataset-name','seed-tts','--dataset-path','${SEED_TTS_DATA}','--seed-tts-locale','en','--no-oversample','--extra-body',json.dumps({'modalities':['text','audio'],'chat_template_kwargs':{'enable_thinking':False,'use_tts_template':True}}),'--percentile-metrics','ttft,tpot,e2el,audio_ttfp,audio_rtf,audio_duration']
        phases=[('c1',1,32,2),('c4',4,32,4),('c16',16,256,16),('c32',32,512,32),('c64-r1',64,1088,0),('c64-r2',64,1088,0)] if refill is None else [('c1',1,32,2),('c16-r1',16,256,16),('c16-r2',16,256,0)]
        commands=[http+['--max-concurrency',str(c),'--num-prompts',str(n),'--num-warmups',str(w),'--result-filename',name+'.json'] for name,c,n,w in phases]
        if refill is None and filename!='minicpmo_4_5_turn.yaml':
            commands.append(common+['--backend','openai-realtime-duplex','--endpoint','/v1/realtime','--dataset-name','omni-duplex-eval','--dataset-path',str(ROOT/'data/duplex-default-120/samples.json'),'--duplex-eval-split','PR_correction','--duplex-eval-mix','question','--duplex-eval-response-root',str(out/'responses'),'--max-concurrency','8','--num-prompts','16','--num-warmups','0','--result-filename','duplex-c8-n16.json'])
        quality=http+['--max-concurrency','16','--num-prompts','32','--num-warmups','0','--seed-tts-wer-eval','--seed-tts-wer-save-items','--result-filename','quality-n32.json']
        quality_full=list(quality)
        for flag,value in [('--max-concurrency','64'),('--num-prompts','1088'),('--result-filename','quality-n1088.json')]:
            quality_full[quality_full.index(flag)+1]=value
        qualities=[quality,quality_full]
        server_cmd=[os.sys.executable,str(ROOT/'scripts/startup_shutdown_trace_20261205.py'),'serve',MODEL,'--omni','--trust-remote-code','--host','127.0.0.1','--port','18966','--deploy-config',str(cp)]
        manifest={'created':datetime.datetime.now().isoformat(),'revision':HEAD,'label':label,'profile':filename,'pressure_effective_capacity_MiB':81000 if pressure else None,'replica_override':replicas,'server':server_cmd,'commands':commands,'quality_command':quality if refill is None else None,'quality_commands':qualities,'startup_deadlines':'native defaults stage300/global600; no timeout CLI overrides','constraints':{'chunk':25,'left':3,'CFM':5,'micro':4,'new_full_quality':True},'scope':'Startup measured without ballast; timed generation under available-memory constraint when selected. L20X, not H100/H200 hardware emulation. Refill pair differs by exactly one flag with Talker capacity16; C1 negative control. Native n16 screen, quality first32 gates one full1088 WER/SIM/UTMOS endpoint validation in the same client/service, reusing scorers. A recovered matching FP16 cache re-enables fused/slot paths; no hardware H200 qualification.'}
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2));(out/'commands.json').write_text(json.dumps(commands,indent=2));(out/'harness.py').write_bytes(Path(__file__).read_bytes())
        server=ballast=client=None
        try:
            began=time.monotonic()
            with (out/'server.log').open('w') as f:
                server=subprocess.Popen(server_cmd,cwd=REPO,env=dict(env,POLICY_RUN_DIR=str(out)),stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            while True:
                if server.poll() is not None:raise RuntimeError(('server exit',server.returncode))
                if ballast is not None:assert ballast.poll() is None,'memory pressure vanished'
                try:
                    with urllib.request.urlopen('http://127.0.0.1:18966/health',timeout=2) as r:
                        if r.status==200:break
                except Exception:pass
                if time.monotonic()-began>1800:raise TimeoutError('readiness')
                time.sleep(4)
            (out/'ready.json').write_text(json.dumps({'elapsed_s':time.monotonic()-began}))
            if pressure:
                before=float(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
                (out/'memory-before-ballast.json').write_text(json.dumps({'used_MiB':before}))
                with (out/'ballast.log').open('w') as f:
                    ballast=subprocess.Popen([os.sys.executable,str(ROOT/'scripts/tiered_ballast_20261205.py'),'81000',str(out/'ballast.json'),str(before)],env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                began=time.monotonic()
                while not (out/'ballast.json').exists():
                    assert ballast.poll() is None,'ballast exited'
                    if time.monotonic()-began>180:raise TimeoutError('ballast')
                    time.sleep(1)
                used,total=map(float,subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.used,memory.total','--format=csv,noheader,nounits'],text=True).strip().split(','))
                effective=total-(used-before)
                (out/'effective-memory-budget.json').write_text(json.dumps({'baseline_used_MiB':before,'used_with_helper_MiB':used,'physical_total_MiB':total,'helper_contribution_MiB':used-before,'effective_capacity_MiB':effective}))
                assert effective<=81064,('pressure budget not established',effective)
            with (out/'client.log').open('w') as f:
                client=subprocess.Popen([os.sys.executable,str(ROOT/'scripts/native_cli_phases_20261205.py'),str(out/'commands.json')],cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                rc=client.wait(timeout=1200);assert rc==0,('timed client',rc)
            client=None
            (out/'timed-completed.json').write_text(json.dumps({'time':datetime.datetime.now().isoformat(),'pressure_alive':ballast is not None and ballast.poll() is None}))
            stop(ballast);ballast=None
            if refill is None:
                (out/'quality-commands.json').write_text(json.dumps(qualities,indent=2))
                qe=dict(env,SEED_TTS_EVAL_DEVICE='cuda:0',SEED_TTS_SIM_EVAL='1',SEED_TTS_SIM_DEVICE='cuda:0',SEED_TTS_UTMOS_EVAL='1',SEED_TTS_WER_SAVE_AUDIO_DIR=str(out/'quality-audio'))
                with (out/'quality.log').open('w') as f:
                    client=subprocess.Popen([os.sys.executable,str(ROOT/'scripts/tiered_endpoint_quality_client_20261205.py'),str(out/'quality-commands.json')],cwd=REPO,env=qe,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                    rc=client.wait(timeout=1200);assert rc==0,('quality client',rc)
                client=None
            (out/'completed').write_text(datetime.datetime.now().isoformat())
            print(label,'completed',flush=True)
        except BaseException as error:
            (out/'failure.json').write_text(json.dumps({'error':repr(error),'time':datetime.datetime.now().isoformat()}))
            failures.append({'label':label,'error':repr(error)})
            print(label,'FAILED',repr(error),flush=True)
            if isinstance(error,(SystemExit,KeyboardInterrupt)):raise
        finally:
            stop(client);stop(server);stop(ballast)
    (CAMP/'finished.json').write_text(json.dumps({'time':datetime.datetime.now().isoformat(),'failures':failures},indent=2))
    if failures:raise RuntimeError(failures)
    (CAMP/'completed').write_text(datetime.datetime.now().isoformat())
if __name__=='__main__':main()
