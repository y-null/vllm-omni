import os,sys,hashlib,json,wave,torch,whisper,jiwer,time
from pathlib import Path
from whisper.normalizers import EnglishTextNormalizer
torch.set_num_threads(4);torch.set_num_interop_threads(1)
norm=EnglishTextNormalizer()
model=whisper.load_model('/path/to/small.pt',device='cpu')
rank=int(sys.argv[1])
for _ in range(720):
 for s in sorted(Path('.').glob('q?-main-speech-c*.jsonl')):
  if not s.with_suffix('.ready').exists():continue
  for i,row in enumerate(map(json.loads,s.read_text().splitlines())):
   if i%6!=rank:continue
   stem=s.stem+'-'+row['id']
   dst=Path(stem+'.asr')
   if dst.exists():continue
   with wave.open(stem+'.wav') as w:
    assert hashlib.sha256(w.readframes(w.getnframes())).hexdigest()==row['pcm']
   raw=model.transcribe(stem+'.wav',language='en',temperature=0,condition_on_previous_text=False,verbose=None,fp16=False)['text']
   r=norm(row['text']);h=norm(raw);assert r
   z=jiwer.process_words(r,h)
   dels=[(a.ref_start_idx,a.ref_end_idx) for a in z.alignments[0] if a.type=='delete']
   n=z.hits+z.deletions+z.substitutions
   tail=max([v-u for u,v in dels if v==n] or [0])
   gap=max([v-u for u,v in dels] or [0])
   d=dict(id=row['id'],rid=row['rid'],pcm=row['pcm'],ref=r,hyp=h,raw=raw,n=n,S=z.substitutions,D=z.deletions,I=z.insertions,wer=z.wer,tail=tail,gap=gap)
   dst.with_suffix('.tmp').write_text(json.dumps(d));dst.with_suffix('.tmp').rename(dst)
   print(stem,round(z.wer,3),tail,gap,flush=True)
 if Path('done').exists() or len(list(Path('.').glob('*.asr')))==448:break
 time.sleep(10)
