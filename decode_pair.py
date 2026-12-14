"""Compare the unmodified camera decode methods on the same recorded inputs."""
from pathlib import Path
import ast,base64,hashlib,json,random,statistics,time,sys
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from vllm_omni.benchmarks.duplex.omni_duplex_eval_dataset import load_samples
from vllm_omni.benchmarks.duplex.omni_duplex_eval_media import iter_jpegs,materialize_media
from vllm_omni.model_executor.models.minicpmo_4_5.duplex import stage0
base,head,mirror,output=map(Path,sys.argv[1:])
def method(tree):
    p=tree/'vllm_omni/model_executor/models/minicpmo_4_5/duplex/stage0.py'
    func=next(n for n in ast.walk(ast.parse(p.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='_decode_video_frames_payload')
    ns=dict(vars(stage0))
    exec('from __future__ import annotations\n'+ast.unparse(func),ns)
    return ns[func.name]
decoders=[method(tree) for tree in (base,head)]
frames=[]
ids='7 8 11 12 13 16 20 22'.split()
with TemporaryDirectory() as tmp:
    for sample in load_samples(str(mirror),split='PR_correction',ids=ids):
        path=materialize_media(sample.video,Path(tmp),sample.id,'.mp4')
        for i,(_,jpeg) in enumerate(iter_jpegs(path,fps=1.,duration=sample.video_duration or None)):
            if i in (0,3,6):
                frames.append((sample.id,i,{'video_frames':[base64.b64encode(jpeg).decode('ascii')]}))
            if i>=6:break
assert len(frames)==24
results={'pixels':[],'rounds':[]}
for sid,i,payload in frames:
    a,b=[decode(payload)[0] for decode in decoders]
    assert a.mode==b.mode=='RGB' and a.size==b.size and a.tobytes()==b.tobytes()
    results['pixels'].append([sid,i,a.size,hashlib.sha256(a.tobytes()).hexdigest()])
for workers in (1,4):
    for seed in (91,92,93):
        rng=random.Random(seed)
        times=[[],[]]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for repeat in range(6):
                for index in range(0,len(frames),workers):
                    group=[x[2] for x in frames[index:index+workers]]
                    for k in rng.sample([0,1],2):
                        start=time.perf_counter_ns()
                        images=list(pool.map(decoders[k],group))
                        elapsed=(time.perf_counter_ns()-start)/1e6
                        del images
                        if repeat:times[k].append(elapsed)
        mid=[statistics.median(t) for t in times]
        print(workers,seed,mid,flush=True)
        results['rounds'].append(dict(workers=workers,seed=seed,median_ms=mid,base_ms=times[0],head_ms=times[1]))
        output.write_text(json.dumps(results,indent=2))

