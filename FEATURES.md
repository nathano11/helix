# HELIX feature map

Every feature a serious harness needs, with its status.

## Remote & interface
- [x] Minimalist dashboard (single file, dark, token-embedded)
- [x] REST API + API.md reference + bench client (local or remote)
- [x] Remote bind (0.0.0.0 + pre-shared token) - deployed on the Spark
- [x] Telegram bot (pure-stdlib long-polling, threaded into the serve)
- [ ] Webhooks for external notification
- [ ] Streaming (SSE) chat with live tokens-per-second

## Observation & operations
- [x] Receipts with independent verification, HMAC-sealed
- [x] Action log (agent-actions.jsonl - nothing silent)
- [x] Prometheus /metrics endpoint (token-gated)
- [x] Backup/restore of the state dir (zip with a pre-restore keeper)
- [ ] Rate limiting and per-token quotas
- [ ] Audit trail of policy changes

## The organism's learning
- [x] Constants study, contribution study, router, episode priors
- [x] Gene memory, chain evolution, combo/omni with meta-weights
- [x] Cross-validation gate, int8 decision-invariant quantization
- [x] Weight-write gate for model proposals
- [x] Learn from agent actions (action-priors.json from verified outcomes)
- [ ] Live A/B of policies on incoming jobs

## Agent capabilities
- [x] Long-term goals (create/list/advance/complete)
- [x] Actions: http, browse, make_file (xlsx/pdf/docx), env (WSL/bash)
- [ ] Search through the local SearXNG (planned this wave)
- [x] Scheduled jobs (interval/daily/weekly, exact due stamps)
- [x] Game episodes: the learners play bounded deterministic games with
      exact verified scores (the learn-to-play path)
- [ ] Vision: read images/PDFs server-side
- [ ] Multi-model routing (the Spark runs several models)

## The math (done or costed)
- [x] 136-bit verified receipts, ECPP, BLS75 T1/T2/T3, tower, SAT,
      Coppersmith, smoothness, double-large-prime
- [ ] SIQS past 136 (the frozen kernel contract)
- [ ] ECPP h>1 (class polynomial tables)
- [ ] GPU sieving at grid scale (the Spark's Blackwell)

## Deployment
- [x] One-command setup script + venv on the Spark
- [x] systemd unit + Dockerfile for the serve
