"""Run python audit.py from this directory. No external dependencies."""
import json, wave, statistics as st, hashlib, itertools, math, array
from pathlib import Path
def load(tag,case):
    p=Path(tag)/case
    rows=json.loads((p/'manifest.json').read_text())
    a=json.loads((p/'metrics.json').read_text())
    assert len(rows)==len(set(x['id'] for x in rows))
    mismatches=[]
    status=[]
    chunks={}
    for x in rows:
        key=x['id']
        wf=p/(key+'.wav')
        assert x['sha256']==hashlib.sha256(wf.read_bytes()).hexdigest()
        with wave.open(str(wf)) as w:
            assert (w.getnchannels(),w.getsampwidth(),w.getframerate())==(1,2,x['rate'])
            pcm=w.readframes(w.getnframes())
            assert len(pcm)==x['frames']*2
        if case=='c8':
            assert pcm and any(pcm) and not x['errors']
        for i in range(0,len(pcm)-11999,1920):
            buf=pcm[i:i+12000]
            if max(map(abs,array.array('h',buf)))>256:
                h=hashlib.sha256(buf).digest()
                chunks.setdefault(h,set()).add(key)
        status+=x['statuses']
    print(tag,case,'rows',len(rows),'nonempty',sum(x['nonzero'] for x in rows),'overlap',max(sum(y['start']<=x['start']<y['end'] for y in rows) for x in rows),'statuses',{s:status.count(s) for s in set(status)},'shared active 250ms windows',sum(len(v)>1 for v in chunks.values()))
    metrics={str(x['sample_id']):x for x in a['duplex_request_metrics']}
    result={}
    if case=='c8':
        assert a['completed']==len(rows)==len(metrics)==66 and not a['failed']
        for x in rows:
            key=x['id']
            z=metrics[key]
            assert z['server_stats_final'] and set(z['server_stage_ids'])=={0,1,2}
            if abs(z['server_audio_ms']-x['frames']*1000/x['rate'])>1:
                mismatches.append(key)
            result[key]=(z['server_generation_ms'],z['server_audio_ms'],x.get('correction'))
        print('duration mismatches',mismatches,'mean Busy RTF',st.mean(g/t for g,t,_ in result.values()),'correct',sum(bool(c) for _,_,c in result.values()))
    return result,chunks
arms=[]
for tag in ['control','candidate']:
    r,_=load(tag,'c8')
    arms.append(r)
    if (Path(tag)/'reuse16/manifest.json').exists():
        _,a=load(tag,'wrap16')
        _,b=load(tag,'reuse16')
        print('cross-wave shared active windows',len(a.keys()&b.keys()))
a,b=arms
assert a.keys()==b.keys()
print('fixed main audio',st.mean(b[k][0]/a[k][1] for k in a))
print('losses',[k for k in a if a[k][2] and not b[k][2]],'gains',[k for k in a if b[k][2] and not a[k][2]])
for k in ('12','23','26','68'):
 print('prior loss',k,a[k],b[k])
