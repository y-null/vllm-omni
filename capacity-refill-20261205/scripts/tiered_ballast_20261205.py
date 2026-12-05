import json,subprocess,sys,time
from pathlib import Path
import torch
assert torch.cuda.device_count()==1
before=float(sys.argv[3])
free,cuda_total=torch.cuda.mem_get_info()
used,nvml_total=map(float,subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.used,memory.total','--format=csv,noheader,nounits'],text=True).strip().split(','))
overhead=max(0,used-before)
capacity=int(sys.argv[1])
reserve=int((nvml_total-capacity-overhead)*1024**2)
assert 0<reserve<free,('current service cannot fit target budget',reserve,free)
ballast=torch.empty((reserve,),dtype=torch.uint8,device='cuda')
after,_=torch.cuda.mem_get_info()
Path(sys.argv[2]).write_text(json.dumps({'cuda_total_MiB':cuda_total/1024**2,'nvml_total_MiB':nvml_total,'nvml_used_before_helper_MiB':before,'nvml_used_after_context_MiB':used,'free_before_MiB':free/1024**2,'free_after_MiB':after/1024**2,'allocated_MiB':ballast.numel()/1024**2,'helper_overhead_MiB':overhead,'requested_effective_capacity_MiB':capacity,'scope':'NVML-calibrated available-memory pressure after native startup; physical GPU remains L20X, not H100/H200 performance or startup emulation.'},indent=2))
while True:time.sleep(10)
