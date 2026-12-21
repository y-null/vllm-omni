import sys,os,urllib.request as u,json,base64,io,wave,hashlib,time,concurrent.futures as cf,statistics,traceback,re
from pathlib import Path
name,port=sys.argv[1:3];url="http://127.0.0.1:"+port
manifest=json.load(open('manifest.json'))
def get(path):
 with u.urlopen(url+path,timeout=45) as f:return f.read()
model=json.loads(get('/v1/models'))['data'][0]['id']
questions=json.load(open('qa.json'))
def prompt(v):
 q=questions[v]
 return 'Watch and listen to the video, then answer the multiple-choice question. Start your answer with "Option X." replacing X with A, B, C or D. Then explain the relevant visual and audio evidence in 50 to 80 English words in natural spoken sentences. Do not use markdown.\n'+q['Question']+'\n'+'\n'.join(q['Choice'])
clock=time.monotonic
def request(row,mode,phase,key):
 v=row[0]; r=dict(id=v,mode=mode,phase=phase,ok=False)
 try:
  content=[]
  for typ,ext in [('video','mp4'),('audio','wav')]:
   data=Path('media',v+'.'+ext).read_bytes()
   content.append({'type':typ+'_url',typ+'_url':{'url':'data:'+typ+'/'+ext+';base64,'+base64.b64encode(data).decode()}})
  if mode=='plain':content=[]
  content.append(dict(type='text',text=prompt(v) if mode!='plain' else 'Please count from one to ten.'))
  body=dict(model=model,temperature=0,seed=42,stream=True,return_token_ids=True,max_tokens=256,modalities=['text','audio'] if mode=='speech' else ['text'],messages=[dict(role='user',content=content)])
  req=u.Request(url+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
  samples=bytearray();ids=[];text=[];pcm=hashlib.sha256();ttft=ttfp=last=None;audio=0;gaps=[];frames=[];arrivals=[];done=False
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
       frames.append((now,audio));last=now;audio+=w.getnframes()/w.getframerate();raw=w.readframes(w.getnframes());pcm.update(raw);samples.extend(raw);params=w.getparams()
     else:
      new=c.get('token_ids') or []
      if z or new:
       if ttft is None and z:ttft=now
       arrivals.append(now);ids.extend(new);text.append(z)
      if c.get('finish_reason'):r['finish']=c['finish_reason']
  elapsed=clock()-t
  if phase in ('main','pilot') and samples:
   with wave.open(f'{key}-{v}.wav','wb') as f:f.setparams(params);f.writeframes(samples)
  r.update(frames=frames,done=done,elapsed=elapsed,ttft=ttft,ttfp=ttfp,audio=audio,rtf=elapsed/audio if audio else None,maxgap=max(gaps,default=0),tok=len(ids),ids=ids,text=''.join(text),pcm=pcm.hexdigest(),tpot=(arrivals[-1]-ttft)/(len(ids)-1) if len(ids)>1 and ttft else None)
  r['ok']=bool(done and ttft and ids and ((audio>0)==(mode=='speech')))
 except u.HTTPError as e:r['error']=e.read()[:700].decode(errors='replace')
 except Exception as e:r['error']=repr(e)[:650]
 return r
def batch(phase,mode,c,rows):
 key=f'{name}-{phase}-{mode}-c{c}';f=Path(key+'.jsonl')
 def metrics(side):
  data=get('/metrics').decode()
  Path(key+'-'+side+'.prom').write_text(data)
  return {l.split('{')[0]:float(l.split()[-1]) for l in data.splitlines() if 'stage="0"' in l and re.match('vllm:(spec_decode_num_(accepted_tokens|draft_tokens|drafts)|generation_tokens)_total',l)}
 before=metrics('before');out=[];t=clock()
 with cf.ThreadPoolExecutor(c) as pool, f.open('w') as log:
  jobs=[pool.submit(request,row,mode,phase,key) for row in rows]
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
def full():
 for c,n in [(16,96),(32,128)]:
  summary=Path(f"{name}-main-speech-c{c}.json")
  if summary.exists() and json.loads(summary.read_text())['ok']==n:continue
  batch('warm','speech',c,manifest['warm'][:max(2,c)])
  batch('main','speech',c,manifest['main'][:n])
if __name__=='__main__':

 for mode in ['speech']:
  batch('start',mode,2,manifest['warm'][:4 if mode=='text' else 6])

 Path(name+'.pilot').touch()
 batch('pilot','speech',4,manifest['pilot'])
 full()
 Path(name+'.ok').touch()

