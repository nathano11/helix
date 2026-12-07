# Coding benchmark

Open-book coding tasks with executable tests. Reads are allowed anywhere; writes are
confined to the task sandbox; network, subprocess and ctypes are denied by an audit hook.
Tasks are self-contained with unambiguous prompts and reference solutions.

    helix coding-bench status
    helix coding-bench selftest
    helix coding-bench check --task fib --solution solution.py

Scores persist under state/coding-bench/ (receipts + history.jsonl) for self-improvement
evidence. This is a measurement harness, not a kernel sandbox: the audit hook enforces the
write/network policy in-process, with temp-dir isolation, time/memory rlimits and timeouts.
