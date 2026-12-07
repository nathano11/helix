import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_learning import frontier_engines as f
n=1000000007*1000000009
t=time.time(); out=f.factor_gnfs(n,budget_s=60.0,use_gpu=True,sieve_mode='hybrid'); dt=time.time()-t
print('wall_s',round(dt,3))
print({k:out.get(k) for k in ('engine','bits','complete','factors','sieve_mode','gnfs_info')})
