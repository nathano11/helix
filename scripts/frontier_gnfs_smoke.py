import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
from qwen_learning import frontier_engines as f
s=f.frontier_status()
print('caps', {k:s.get('engines',{}).get(k) for k in ('gnfs','gpu_block_lanczos','batch_gcd','gpu_siqs')})
mods=[1000003*1000033, 1000003*1000037]
try:
    print('batch', f.batch_gcd(mods))
except Exception as exc:
    print('batch unavailable', type(exc).__name__, str(exc)[:160])
out=f.factor_gnfs(1000003*1000033, budget_s=30.0, use_gpu=True, sieve_mode='hybrid')
print('gnfs', {k:out.get(k) for k in ('engine','bits','complete','factors','sieve_mode','gnfs_info')})
