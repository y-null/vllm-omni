from pathlib import Path
import hashlib,json,math,statistics
root=Path('${RUN_ROOT}')
campaign=root/'runs/policy-ablation-r2-20261205'
reports={}
native_rows={}
texts={}
for label in ['control','refill-off','prefill-off','generation-wait-off','regular-cap-off','selected-default']:
    run=root/'runs/policy-selected-default-20261205'/label if label=='selected-default' else campaign/label
    if (campaign/(label+'-startup-retry')).exists():
        run=campaign/(label+'-startup-retry')
    if not run.exists():continue
    report={'complete':(run/'completed').exists(),'failure':json.loads((run/'failure.json').read_text()) if (run/'failure.json').exists() else None}
    for name in ['c1','c4','c16','c32','c64-r1','c64-r2','duplex-c8-n16']:
        p=run/(name+'.json')
        if not p.exists():continue
        d=json.loads(p.read_text())
        report[name]={k:d.get(k) for k in ['completed','failed','mean_audio_ttfp_ms','mean_audio_rtf','total_audio_duration_s','num_duplex_busy_rtf_samples','mean_duplex_busy_rtf','num_duplex_stall_ratio_samples','mean_duplex_stall_ratio','mean_duplex_response_ttfp_ms','successful_audio_requests']}
        if name=='duplex-c8-n16':
            rows=d.get('duplex_request_metrics',[])
            native_rows[label]={(str(v['sample_id']),v['request_index']):v for v in rows}
            metas=[json.loads(v.read_text()) for v in (run/'responses').rglob('*.meta.json')]
            report['native_integrity']={'audio_response_rows':len(rows),'missing_final_stats':sum(v.get('server_stats_final') is not True for v in rows),
                'missing_stage_rows':sum(bool(v.get('server_missing_stage_ids')) for v in rows),
                'meta_count':len(metas),'done':sum(v.get('response_done') is True for v in metas),
                'unfinished_response_ids':sum(len(v.get('unfinished_response_ids') or []) for v in metas),
                'server_errors':sum(len(v.get('server_errors') or []) for v in metas),
                'stats_errors':sum(len(v.get('session_stats_errors') or []) for v in metas)}
        elif name.startswith('c64'):
            texts[(label,name)]=d.get('generated_texts')
            audio=d['request_audio_metrics']
            assert len(audio)==d['completed']
            assert all(v['audio_duration_s']>0 and math.isfinite(v['audio_latency_s']) and v['audio_latency_s']>=0 for v in audio)
            recalculated=statistics.mean(v['audio_latency_s']/v['audio_duration_s'] for v in audio)
            assert abs(recalculated-d['mean_audio_rtf'])<1e-10
            report[name]['rtf_independently_recalculated']=recalculated
            report[name]['mean_audio_duration_s']=statistics.mean(v['audio_duration_s'] for v in audio)
            report[name]['mean_audio_latency_s']=statistics.mean(v['audio_latency_s'] for v in audio)

    if all(k in report for k in ['c64-r1','c64-r2']):
        report['C64_mean_RTF']=statistics.mean(report[k]['mean_audio_rtf'] for k in ['c64-r1','c64-r2'])
    reports[label]=report
control=reports.get('control',{})
for label,report in reports.items():
    if label=='control':continue
    report['deltas_vs_control']={}
    for phase,key in [('c1','mean_audio_ttfp_ms'),('c4','mean_audio_ttfp_ms')]:
        if phase in report and phase in control:
            a,b=control[phase][key],report[phase][key]
            report['deltas_vs_control'][phase+'_TTFP_pct']=100*(b/a-1)
    if report.get('C64_mean_RTF') and control.get('C64_mean_RTF'):
        report['deltas_vs_control']['C64_RTF_pct']=100*(report['C64_mean_RTF']/control['C64_mean_RTF']-1)
    if label in native_rows and 'control' in native_rows:
        common=set(native_rows[label]) & set(native_rows['control'])
        paired={}
        for metric in ['busy_rtf','stall_ratio','ttfp_ms','audio_duration_ms']:
            def valid(v):return isinstance(v,(int,float)) and math.isfinite(v)
            ids=sorted(k for k in common if valid(native_rows[label][k].get(metric)) and valid(native_rows['control'][k].get(metric)))
            paired[metric]={'count':len(ids),'control':statistics.mean(native_rows['control'][k][metric] for k in ids) if ids else None,
                            'arm':statistics.mean(native_rows[label][k][metric] for k in ids) if ids else None,
                            'sample_ids':[k[0] for k in ids]}
        report['native_common_sample_diagnostic']=paired
    for phase in ['c64-r1','c64-r2']:
        a,b=texts.get(('control',phase)),texts.get((label,phase))
        if a is not None and b is not None:
            report[phase]['text_same_as_control']=a==b
            report[phase]['text_vectors_length']=[len(a),len(b)]
result={'scope':'One fresh service per arm; two C64 passes within service; no repeated-service significance or new full-set accuracy claim. All arms retained. Native n16 screening, raw and paired-common values both shown.', 'arms':reports}
(root/'runs/policy-selected-default-20261205/combined-summary.json').write_text(json.dumps(result,indent=2))
for label,d in reports.items():
    print(label,'complete',d['complete'],'C1',d.get('c1',{}).get('mean_audio_ttfp_ms'),'C4',d.get('c4',{}).get('mean_audio_ttfp_ms'),'C64',[d.get(k,{}).get('mean_audio_rtf') for k in ['c64-r1','c64-r2']],'native',d.get('duplex-c8-n16',{}))
