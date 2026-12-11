# HELIX-v0.3 agent rules (read before acting)

One shared working tree at `C:\code\HELIX-v0.3`. Many agents edit it at once. Protect other people's work.

## Delegation chain
- Coordinator (Opus) -> Sonnet devs -> Haiku juniors -> local-model interns (`scripts/local_agent.py`).
- Each level verifies the output of the level below before using it.
- Intern (local model) output is an unverified draft. Never ship it unchecked.
- Interns: `python scripts/local_agent.py --intern ...` only.

## Git (shared tree)
- Only the designated git steward writes to git. Everyone else uses read-only git (`status`, `diff`, `log`, `show`).
- Never run: `reset`, `checkout`, `switch`, `restore`, `clean`, `stash`, `rebase`, `merge`, `cherry-pick`, `revert`,
  `commit --amend`, `rm`, `mv`, branch delete/rename/force, `gc`, `prune`, `reflog expire`, `filter-*`,
  `worktree`, `remote`, `config` writes, `push`, `--no-verify`.
- Never run `git add -A`, `git add .`, `git add -u` or `git commit -a`.
- Commits use explicit pathspecs of files the workstream owns, and only the steward commits.
- Do not switch branches, clone, or create worktrees. This is the only local repo.
- Never push. Push needs explicit user approval.
- Never discard, revert or overwrite another agent's uncommitted changes. Many files are dirty and not yours.
- Do not commit. Send the coordinator your list of changed files; the steward commits.
- Safety snapshots live under `refs/backup/*`. Restore one file with
  `git show refs/backup/<name>:<path> > <path>`.

## Deleting and temp files
- Never delete or move tracked files, or model/state directories, without explicit coordinator approval.
- Put temp files under `C:\Users\natha\AppData\Local\Temp\opencode\`.

## Secrets
- Never write passwords, keys or tokens to files, logs, commits or reports.
- Do not read `*.env` credential files.

## DGX Spark (192.168.68.63)
- Read-only unless the coordinator approves.
- Its three repos are mid-merge. Do not touch them.
- No restarts and no sudo without approval.

## Live services
- Do not send traffic to the PC on `:8000` or `:8787` while the official benchmark runs.
- No service restarts without approval.
- The PC RTX 5090 is reserved for :8000 and the official benchmark. Run every python/pytest on the PC with CUDA_VISIBLE_DEVICES=-1 unless the coordinator assigns GPU work.

## Parity or it doesn't ship
- Any replacement of NVIDIA or llama components must show measured parity (outputs, accuracy, speed) against the
  original on the same inputs before it is enabled or merged. No parity evidence, no ship.

## Reporting
- Report files changed, exact checks run, results, and blockers. Do not claim success without a check you ran.
