import json, csv, re, numpy as np
from pathlib import Path
labels=json.load(open('labels.json'))
runs={}
summary=[]
paired=[]
def save(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for d in ['ab','ba','cap']:
 for c,n in [(16,96),(32,128)]:
  for q in [0,1]:
   f=Path(d)/f'q{q}-main-speech-c{c}.jsonl'
   if not f.exists():continue
   rows=[json.loads(l) for l in f.read_text(encoding='utf8').splitlines()]
   a={r['id']:r for r in rows}
   assert len(rows)==len(a)==n and set(a)==set(list(labels)[:n])
   for r in rows:
    assert r['ok'] and r['done'] and r['audio']>0 and r['tok']<=256 and r['pcm']
    m=re.match(r'^[\s*]*Option\s+([ABCD])\b',r['text'],re.I)
    r['option']=m[1].upper() if m else '?'
   runs[d+str(q),c]=a
   times=[r['ttfp'] for r in rows]
   s=json.loads(f.with_suffix('.json').read_text())
   summary.append(dict(run=d+str(q),c=c,n=n,rps=round(s['rps'],4),mean=round(np.mean(times),4),p95=round(np.percentile(times,95),4),correct=sum(a[k]['option']==labels[k] for k in a),unparsed=sum(r['option']=='?' for r in rows)))
for x,y in [('ab0','ab1'),('ba0','ba1'),('ab0','ba0'),('ab1','ba1'),('cap0','cap1')]:
 for c in [16,32]:
  if (y,c) not in runs or (x,c) not in runs:continue
  a,b=runs[x,c],runs[y,c]
  paired.append(dict(x=x,y=y,c=c,n=len(a),**{p:sum(a[k][p]==b[k][p] for k in a) for p in ['option','text','ids','pcm']},lost=sum(a[k]['option']==labels[k]!=b[k]['option'] for k in a),gained=sum(b[k]['option']==labels[k]!=a[k]['option'] for k in a)))
save('summary',summary)
if paired:save('paired',paired)
