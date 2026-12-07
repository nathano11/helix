"""End-to-end smoke: HELIX frontier bridge -> provider RTX 5090 GPU SIQS.

Requires the Reimann checkout and an OpenCL GPU. Uses a deterministic ~223-bit
safe-prime semiprime; prints the provider backend and verifies the factors.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, r'C:\code\Reimann')
from homonculus.test_round25_rtx5090_gpu_siqs_gf2 import _next_safe_prime
from qwen_learning import frontier_engines
p = _next_safe_prime((1 << 111) + 25501)
q = _next_safe_prime((1 << 111) + (1 << 109) + 25507)
n = p * q
out = frontier_engines.factor_spsc(n, budget_s=90.0, use_gpu=True)
print('bits', out['bits'])
print('engine', out['engine'])
print('complete', out['complete'])
print('gpu_requested', out['gpu_requested'])
print('hardware', out['hardware'])
print('backend', out.get('siqs_info', {}).get('backend'))
print('elapsed_s', out.get('siqs_info', {}).get('elapsed_s'))
print('factors_ok', [int(x) for x in out['factors']] == sorted([p, q]))
