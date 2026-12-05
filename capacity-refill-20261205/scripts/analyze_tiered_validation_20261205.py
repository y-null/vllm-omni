from pathlib import Path
import datetime,json,statistics,math,re,csv,sys
root=Path('${RUN_ROOT}')
camp=root/(sys.argv[1] if len(sys.argv)>1 else 'runs/tiered-defaults-20261205')
report={}
samples=[]
telemetry=root/(sys.argv[2] if len(sys.argv)>2 else 'artifacts/tiered-gpu1-20261205.csv')
if not telemetry.exists():print('telemetry not started');sys.exit(0)
with telemetry.open() as f:
 for v in csv.reader(f):
  if len(v)==8:samples.append((datetime.datetime.strptime(v[0].strip(),'%Y/%m/%d %H:%M:%S.%f'),float(v[6].strip().split()[0])))
for label in ['duplex-budget','duplex-three-budget','turn-budget','h200-profile','refill-off-c16','refill-on-c16','final-budget','h200-recovered']:
    p=camp/label
    if not (p/'manifest.json').exists():continue
    row={'complete':(p/'completed').exists(),'failure':json.loads((p/'failure.json').read_text()) if (p/'failure.json').exists() else None}
    for phase in ['c1','c4','c16','c32','c64-r1','c64-r2','duplex-c8-n16','c16-r1','c16-r2','refill-queue-probe','quality-n32','quality-n1088','duplex-c16-n16']:
        f=p/(phase+'.json')
        if not f.exists():continue
        try:d=json.loads(f.read_text())
        except json.JSONDecodeError:continue
        row[phase]={k:d.get(k) for k in ['completed','failed','mean_audio_ttfp_ms','mean_audio_rtf','mean_audio_duration_s','total_audio_duration_s','mean_duplex_busy_rtf','num_duplex_busy_rtf_samples','mean_duplex_stall_ratio','num_duplex_stall_ratio_samples','mean_duplex_response_ttfp_ms','seed_tts_content_evaluated','seed_tts_content_error_mean','seed_tts_sim_evaluated','seed_tts_sim_mean','seed_tts_asr_failed','seed_tts_no_pcm','seed_tts_sim_failed','seed_tts_utmos_evaluated','seed_tts_utmos_mean','seed_tts_utmos_failed']}
        if phase.startswith('c64'):
            a=d['request_audio_metrics']
            assert len(a)==d['completed'] and all(v['audio_duration_s']>0 and math.isfinite(v['audio_latency_s']) for v in a)
            mean=statistics.mean(v['audio_latency_s']/v['audio_duration_s'] for v in a)
            assert abs(mean-d['mean_audio_rtf'])<1e-10
            row[phase]['independent_RTF']=mean
    if all(k in row for k in ['c64-r1','c64-r2']):row['C64_RTF_mean']=statistics.mean(row[k]['mean_audio_rtf'] for k in ['c64-r1','c64-r2'])
    if (p/'effective-memory-budget.json').exists():row['memory_budget']=json.loads((p/'effective-memory-budget.json').read_text())
    if (p/'ready.json').exists():row['ready']=json.loads((p/'ready.json').read_text())
    else:
        lines=[re.sub(r'\x1b\[[0-9;]*m','',s) for s in (p/'server.log').read_text(errors='replace').splitlines() if 'Stage-' in s and 'applied runtime' in s]
        row['initializing']=lines[-1] if lines else 'CLI initialization'
    if (p/'client.log').exists():
        lines=[s[:140] for s in (p/'client.log').read_text(errors='replace').splitlines() if s.startswith('PHASE_')]
        row['last_phase']=lines[-1] if lines else 'client importing'
        starts=[line for line in (p/'client.log').read_text(errors='replace').splitlines() if line.startswith('PHASE_START')]
        if starts and lines and lines[-1].startswith('PHASE_START'):
            command=json.loads(starts[-1][starts[-1].index('['):]);row['last_phase']=starts[-1].split(' [',1)[0]+' '+command[command.index('--result-filename')+1]
    if (p/'quality.log').exists():row['quality_started']=True
    start=datetime.datetime.fromisoformat(json.loads((p/'manifest.json').read_text())['created'])
    if (p/'ready.json').exists():
        ready_time=datetime.datetime.fromtimestamp((p/'ready.json').stat().st_mtime)
        vals=[v for t,v in samples if start<=t<=ready_time]
        row['startup_sampled_peak_MiB']=max(vals) if vals else None
    cutoff=datetime.datetime.fromisoformat(json.loads((p/'timed-completed.json').read_text())['time']) if (p/'timed-completed.json').exists() else datetime.datetime.now()
    if (p/'effective-memory-budget.json').exists() and row.get('failure') is None:
        begin=datetime.datetime.fromtimestamp((p/'effective-memory-budget.json').stat().st_mtime)
        reserve=row['memory_budget']['helper_contribution_MiB']
        vals=[v-reserve for t,v in samples if begin<=t<=cutoff]
        row['timed_adjusted_sampled_peak_MiB']=max(vals) if vals else None
    elif json.loads((p/'manifest.json').read_text())['pressure_effective_capacity_MiB'] is None:
        begin=datetime.datetime.fromtimestamp((p/'ready.json').stat().st_mtime) if (p/'ready.json').exists() else start
        vals=[v for t,v in samples if begin<=t<=cutoff]
        row['timed_whole_device_sampled_peak_MiB']=max(vals) if vals else None
    log=(p/'server.log').read_text(errors='replace')
    row['refill_hit_log_seen']='MiniCPM-o Talker coalesced a refill for one K-step' in log
    row['refill_log_lines']=[re.sub(r'\x1b\[[0-9;]*m','',line) for line in log.splitlines() if 'MiniCPM-o Talker coalesced a refill for one K-step' in line]
    if (p/'client.log').exists():row['phase_timestamps']=[line[:320] for line in (p/'client.log').read_text(errors='replace').splitlines() if line.startswith('PHASE_')]
    report[label]=row
(camp/'progress-summary.json').write_text(json.dumps({'recorded':datetime.datetime.now().isoformat(),'scope':'L20X, independent startup peak plus post-startup available-memory constraint; no H100/H200 hardware qualification','arms':report},indent=2))
print(datetime.datetime.now().isoformat())
for label,r in report.items():
 print(label,'complete',r['complete'],'failure',r['failure'],'C64',r.get('C64_RTF_mean'),'native_stall',r.get('duplex-c8-n16',r.get('duplex-c16-n16',{})).get('mean_duplex_stall_ratio'),'quality',r.get('quality-n1088',r.get('quality-n32',{})).get('seed_tts_content_error_mean'),'refill_hit',r['refill_hit_log_seen'],'startup_peak',r.get('startup_sampled_peak_MiB'),'timed_peak',r.get('timed_adjusted_sampled_peak_MiB',r.get('timed_whole_device_sampled_peak_MiB')))
 if not r['complete'] and r['failure'] is None:print(' ',r.get('last_phase',r.get('initializing')),'budget',r.get('memory_budget'),'ready',r.get('ready'))
