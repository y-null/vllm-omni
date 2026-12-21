import sys,os,urllib.request as u,json,base64,io,wave,hashlib,time,concurrent.futures as cf,statistics,traceback,re
from pathlib import Path
name,port=sys.argv[1:3];url="http://127.0.0.1:"+port
import random
def get(path):
 with u.urlopen(url+path,timeout=45) as f:return f.read()
model=json.loads(get('/v1/models'))['data'][0]['id']
words="red blue green black white yellow gold silver brown light dark cat dog horse mouse fish bird house car water cloud rain tree food book sun moon road city home name music sound river tree flower apple orange desk chair sky sea rock space train map box wind air hill lake grass boat bridge park".split()
def sample(i,n):
 return ' '.join(random.Random(42+i).choices(words,k=n))
length=240
clock=time.monotonic
def request(row,mode,phase):
 v=row; r=dict(id=v,mode=mode,phase=phase,ok=False)
 try:
  textlen=16 if phase=='cal' else 512
  content=sample(v,length)
  body=dict(model=model,temperature=0,seed=42,stream=True,return_token_ids=True,max_tokens=textlen,ignore_eos=True,modalities=['text','audio'],messages=[dict(role='user',content=content)],sampling_params_list=[dict(max_tokens=textlen,min_tokens=textlen,ignore_eos=True,temperature=0),dict(max_tokens=128,min_tokens=128,ignore_eos=True)])
  req=u.Request(url+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
  ids=[];text=[];pcm=hashlib.sha256();ttft=ttfp=last=None;audio=0;gaps=[];arrivals=[];done=False
  t=clock();r.update(start=t)
  with u.urlopen(req,timeout=1800) as resp:
   for line in resp:
    if not line.startswith(b'data: '):continue
    if line[6:].strip()==b'[DONE]':done=True;break
    x=json.loads(line[6:]);now=clock()-t
    if 'error' in x:raise RuntimeError(str(x['error'])[:500])
    r.setdefault('rid',x.get('id'))
    if x.get('prompt_token_ids'):r['input']=len(x['prompt_token_ids'])
    for c in x.get('choices',[]):
     z=c.get('delta',{}).get('content') or ''
     if c.get('audio_metadata') or z.startswith('UklGR'):
      if not z:continue
      with wave.open(io.BytesIO(base64.b64decode(z))) as w:
       if not w.getnframes():continue
       if ttfp is None:ttfp=clock()-t
       if last is not None:gaps.append(now-last)
       last=now;audio+=w.getnframes()/w.getframerate();chunk=w.readframes(w.getnframes());pcm.update(chunk);open(f"{name}-{phase}-{v}.pcm","ab").write(chunk)
     else:
      new=c.get('token_ids') or []
      if z or new:
       if ttft is None and z:ttft=now
       arrivals.append(now);ids.extend(new);text.append(z)
      if c.get('finish_reason'):r['finish']=c['finish_reason']
  elapsed=clock()-t
  r.update(timeline=arrivals[::100],done=done,elapsed=elapsed,ttft=ttft,ttfp=ttfp,audio=audio,rtf=elapsed/audio if audio else None,maxgap=max(gaps,default=0),tok=len(ids),ids=ids,text=''.join(text),pcm=pcm.hexdigest(),tpot=(arrivals[-1]-ttft)/(len(ids)-1) if len(ids)>1 and ttft else None)
  r['ok']=bool(done and ttft and ids and ((audio>0)==(mode=='speech')))
 except u.HTTPError as e:r['error']=e.read()[:700].decode(errors='replace')
 except Exception as e:r['error']=repr(e)[:650]
 return r
def batch(phase,mode,c,rows):
 key=f'{name}-{phase}-{mode}-c{c}';f=Path(key+'.jsonl')
 def metrics(side):
  data=get('/metrics').decode()
  Path(key+'-'+side+'.prom').write_text(data)
  return {'talker':sum(float(l.split()[-1]) for l in data.splitlines() if l.startswith('vllm:generation_tokens_total{') and 'stage="1"' in l)} | {l.split('{')[0]:float(l.split()[-1]) for l in data.splitlines() if 'stage="0"' in l and re.match('vllm:(spec_decode_num_(accepted_tokens|draft_tokens|drafts)|generation_tokens)_total',l)}
 before=metrics('before');out=[];t=clock()
 with cf.ThreadPoolExecutor(c) as pool, f.open('w') as log:
  jobs=[pool.submit(request,row,mode,phase) for row in rows]
  for job in cf.as_completed(jobs):
   r=job.result();out.append(r);print(json.dumps(r,ensure_ascii=False),file=log,flush=True)
   if not r['ok']:
    print(key,str(r.get('error',r.get('finish')))[:480],flush=True)
    if phase!='main' or len(out)-sum(x['ok'] for x in out)>3:
     for j in jobs:j.cancel()
     break
 wall=clock()-t
 after=metrics('after')
 good=[r for r in out if r['ok']]
 def mean(k):return statistics.mean([r[k] for r in good if r.get(k)!=None] or [0])
 stats=dict(key=key,ok=len(good),n=len(rows),wall=wall,tps=sum(r['tok'] for r in good)/wall,rps=len(good)/wall,aps=sum(r['audio'] for r in good)/wall,**{k:mean(k) for k in ('input','tok','ttft','ttfp','tpot','rtf','audio','elapsed')},metrics={k:v-before.get(k,0) for k,v in after.items()})
 print(json.dumps(stats),flush=True);Path(key+'.json').write_text(json.dumps(stats))
 if len(good)!=len(rows):raise RuntimeError('incomplete '+key)
 return stats
def report(a):
 print(a['key'],a['input'],a['tok'],a['audio'],a['metrics'],flush=True)
a=batch('cal','speech',1,[999])
report(a)
length+=256-int(a['input'])
Path(name+'.length').write_text(str(length))

for c,n in [(16,32)]:
 batch('warm','speech',c,list(range(1000+c*10,1000+c*10+c)))
 a=batch('main','speech',c,list(range(100*c,100*c+n)))
 assert a['input']==256 and a['tok']==512 and a['audio']>0
 batch('repeat','speech',c,list(range(100*c,100*c+n)))
Path(name+'.ok').touch()
