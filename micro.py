import json
import statistics
import torch
from vllm_omni.model_executor.models.minicpmo_4_5.ops import talker_frame_state as rows

def eager(h,s,f):
    out=h.new_full((len(h),2),float("-inf"))
    return out.scatter_(1,s[f,:,None].long(),0.0)

def capture(fn,h,s):
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        outputs=[fn(h,s,f) for f in range(25)]
    return g,outputs

def time_us(g):
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(200):
        g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*1000/200

torch.manual_seed(0)
results={}
for n in [1,13,64]:
    h=torch.empty((n,8),device="cuda",dtype=torch.bfloat16)
    s=torch.rand((25,n),device="cuda")>0.5
    assert rows.warmup_stop_rows(h.device,h.dtype)
    graphs=[capture(fn,h,s) for fn in (eager,rows.build_stop_rows)]
    assert rows.stop_rows_supported(h,s,0)
    for g,_ in graphs:
        for i in range(20):g.replay()
    assert all(torch.equal(a,b) for a,b in zip(graphs[0][1],graphs[1][1]))
    values=[[],[]]
    for i in range(20):
        for j in [i%2,1-i%2]:
            values[j].append(time_us(graphs[j][0]))
    results[n]=dict(eager_us=values[0],fused_us=values[1])
    print(n,*map(statistics.median,values))
with open("micro.json","w") as f:json.dump(results,f,indent=2)
