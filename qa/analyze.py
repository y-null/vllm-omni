import json,csv,statistics,hashlib,re,math,sys,collections
from pathlib import Path
import numpy as np
labels=json.load(open('labels.json'))
manifest=json.load(open('manifest.json'))
def dump(name,rows):
 with open(name+'.csv','w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def result(data):
 t=sum(i['n'] for i in data)
 def agg(k):return sum(i[k] for i in data)
 def avg(k):return agg(k)/len(data)
 return dict(n_requests=len(data),correct=agg('correct'),accuracy=avg('correct')*100,words=t,subs=agg('S'),insertions=agg('I'),deletions=agg('D'),WER=100*(agg('S')+agg('I')+agg('D'))/t,del_pct=100*agg('D')/t,tail5=sum(i['tail']>=5 for i in data),gap10=sum(i['gap']>=10 for i in data),max_tail=max(i['tail'] for i in data),max_deletion=max(i['gap'] for i in data),cap=sum(i['tok']>=256 for i in data),ttfp=avg('ttfp'),p95=np.percentile([i['ttfp'] for i in data],95),ttft=avg('ttft'),audio=avg('audio'),maxgap_p95=np.percentile([i['maxgap'] for i in data],95),token_mean=avg('tok'))
allrows=[];groups=[];pairs=[];rng=np.random.default_rng(12611)
for c,n in [(16,96),(32,128)]:
 ids=[x[0] for x in manifest['main'][:n]]
 arms=[]
 for a in [0,1]:
  k=f'q{a}-main-speech-c{c}'
  rows=list(map(json.loads,open(k+'.jsonl')))
  assert len(rows)==n and set(ids)=={x['id'] for x in rows}
  j={x['id']:x for x in rows};data=[]
  for i in ids:
   x=j[i];z=json.load(open('asr/'+k+'-'+i+'.asr'))
   assert x['done'] and x['ok'] and x['audio']>0 and x['pcm']==z['pcm'] and x['rid']==z['rid']
   m=re.match(r'^[\s*]*Option\s+([ABCD])\b',x['text'],re.I)
   pred=m[1].upper() if m else '?'
   d=dict(c=c,enabled=a,answer=labels[i],pred=pred,correct=int(pred==labels[i]),**z,**{f:x[f] for f in ('input','text','tok','ttft','ttfp','maxgap','audio','elapsed')})
   data.append(d)
  arms.append(data);allrows+=data
  g=dict(c=c,enabled=a,**result(data));groups.append(g)
  print(c,a,{k:round(float(v),4) for k,v in g.items()})
  print('invalid',[(x['id'],x['text'][:40]) for x in data if x['pred']=='?'])
 left,right=arms;assert all(x['input']==y['input'] for x,y in zip(left,right))
 sample=rng.integers(n,size=(10000,n))
 def metrics(arr):
  def v(k):return np.array([x[k] for x in arr])[sample]
  return np.array([v('correct').mean(1)*100,100*(v('S')+v('I')+v('D')).sum(1)/v('n').sum(1),v('ttfp').mean(1)])
 ci=np.percentile(metrics(right)-metrics(left),[2.5,97.5],axis=1).T
 p=dict(c=c,correct_to_wrong=sum(x['correct']>y['correct'] for x,y in zip(left,right)),wrong_to_correct=sum(x['correct']<y['correct'] for x,y in zip(left,right)),exact_text=sum(x['text']==y['text'] for x,y in zip(left,right)),same_option=sum(x['pred']==y['pred'] for x,y in zip(left,right)))
 for metric,bounds in zip(['acc_pp','wer_pp','ttfp_s'],ci):
  p[metric+'_lo'],p[metric+'_hi']=bounds
 print(p);pairs.append(p)
dump('per_request',allrows);dump('summary',groups);dump('paired',pairs)
