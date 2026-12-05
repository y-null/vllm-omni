from pathlib import Path
import json,re,math,statistics
r=Path('${RUN_ROOT}')
report={}
for camp,label,native in [('tiered-final-validation-20261205','final-budget','duplex-c16-n16'),('tiered-h200-recovery-20261205','h200-recovered','duplex-c8-n16')]:
 p=r/'runs'/camp/label
 assert (p/'completed').exists() and not (p/'failure.json').exists(),(label,'not completed')
 m=json.loads((p/'manifest.json').read_text())
 assert m['revision']=='bed37e268ad541f5d5bf1e3e67d1206aa6799640'
 assert '--init-timeout' not in m['server'] and '--stage-init-timeout' not in m['server']
 row={'source':m['revision'],'native_startup_deadlines':True,'C64':[]}
 for phase,n in [('c1',32),('c4',32),('c16',256),('c32',512),('c64-r1',1088),('c64-r2',1088)]:
  d=json.loads((p/(phase+'.json')).read_text());assert d['completed']==n and d['failed']==0
  a=d['request_audio_metrics'];assert len(a)==n and all(x['audio_duration_s']>0 and math.isfinite(x['audio_latency_s']) for x in a)
  mean=statistics.mean(x['audio_latency_s']/x['audio_duration_s'] for x in a)
  assert abs(mean-d['mean_audio_rtf'])<1e-10
  if phase.startswith('c64'):row['C64'].append(mean)
 row['C64_mean']=statistics.mean(row['C64']);assert row['C64_mean']<.5,(label,row['C64'])
 d=json.loads((p/(native+'.json')).read_text());assert d['completed']==16 and d['failed']==0
 for k in ['num_duplex_client_ttfp_ms_samples','num_duplex_busy_rtf_samples','num_duplex_stall_ratio_samples']:assert d[k]==16,(label,k,d[k])
 a=d['omni_duplex_eval'];assert a['published']==16 and not a.get('published_with_unfinished_responses') and not a.get('failed_diagnostics') and not a.get('artifact_errors')
 metrics=[x for x in d['duplex_request_metrics'] if (x.get('audio_duration_ms') or 0)>0]
 assert len(metrics)>=16 and all(x['server_stats_final'] and not x['server_missing_stage_ids'] for x in metrics)
 metas=list((p/'responses').rglob('*.meta.json'));assert len(metas)==16
 for f in metas:
  x=json.loads(f.read_text());assert x['response_done'] and x['input_committed'] and not x['unfinished_response_ids'] and not x['server_errors'] and not x['session_stats_errors'],f
  assert all(not x.get(k) for k in ['input_timeout','commit_timeout','drain_timeout','close_timeout','ack_timeout']),f
 row['native']={k:d[k] for k in ['num_duplex_client_ttfp_ms_samples','num_duplex_busy_rtf_samples','num_duplex_stall_ratio_samples','mean_duplex_busy_rtf','mean_duplex_stall_ratio']}
 d=json.loads((p/'quality-n1088.json').read_text());assert d['completed']==1088 and d['failed']==0
 for k in ['seed_tts_content_evaluated','seed_tts_sim_evaluated','seed_tts_utmos_evaluated']:assert d[k]==1088
 for k in ['seed_tts_request_failed','seed_tts_no_pcm','seed_tts_asr_failed','seed_tts_empty_audio','seed_tts_sim_failed','seed_tts_utmos_failed']:assert not d.get(k),(label,k,d.get(k))
 assert d['seed_tts_content_error_mean']<=.05 and d['seed_tts_sim_mean']>=.8
 row['quality']={k:d[k] for k in ['seed_tts_content_error_mean','seed_tts_sim_mean','seed_tts_utmos_mean']}
 log=re.sub(r'\x1b\[[0-9;]*m','',(p/'server.log').read_text(errors='replace'))
 before_shutdown=log.split('[shutdown]')[0]
 errors=[x for x in before_shutdown.splitlines() if ' ERROR ' in x]
 assert not errors,(label,errors[:3])
 if label=='final-budget':
  assert json.loads((p/'timed-completed.json').read_text())['pressure_alive']
  b=json.loads((p/'effective-memory-budget.json').read_text());assert b['effective_capacity_MiB']<=81064
  row['effective_capacity_MiB']=b['effective_capacity_MiB']
 else:
  lines=[x for x in log.splitlines() if 'Whole-Euler CFM device graph enabled' in x and 'fused_body=True' in x]
  assert len(lines)==4,(label,'fused coverage',len(lines))
  pools=[x for x in log.splitlines() if 'Whole-Euler slot pool:' in x]
  assert len(pools)>=4,(label,'slot pool coverage',len(pools))
  assert 'cfm_fused_body requested but unsupported' not in log and 'cfm_slot_pool requested but needs' not in log
  row['fused_CFM_replicas']=len(lines);row['positive_slot_pool_logs']=len(pools)
 report[label]=row
out=r/'runs/tiered-final-acceptance-20261205.json'
out.write_text(json.dumps({'scope':'Final endpoints only, all negative/partial rounds separately retained. Physical L20X; serving-only poststartup memory constraint is not H100/H200 hardware qualification. No waveform-identity/human-listening/equivalence guarantee.','accepted':True,'endpoints':report},indent=2))
print(json.dumps(report,indent=2))
