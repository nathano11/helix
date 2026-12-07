import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_learning import frontier_engines as f
rows=[[0,1],[1,2],[0,2]]
print('dep matrix', f.gf2_sparse_nullspace(rows, max_deps=4))
print('independent', f.gf2_sparse_nullspace([[0],[1]], max_deps=4))
