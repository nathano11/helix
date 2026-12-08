# Why chat felt slow, what changed, and what you run on the Spark

This is the plain-language version of the chat/inference audit in
`scratchpad/audit/chat-pipeline.md` (read-only trace) and its adversarial
check `chat-pipeline-verify.md`. It explains why interactive chat was slow and
felt frozen, what is now fixed **in the code**, and the short list of things
only you can do **on the Spark**.

Throughput figures (≈39 tok/s, prompt-eval times) are the repository's own
numbers from `docs/DEPLOY.md`; they describe the live box and are not re-measured
here. Everything attributed to the code was verified against the current tree.

---

## 1. Why it was slow

Four causes, in order of how much they hurt an ordinary turn.

1. **The model thought in silence, without a limit.** Reasoning tokens (up to
   the full 32,768-token output budget) were generated *before* a single visible
   character, at ~39 tok/s — up to ~14 minutes of a static "Thinking…" with no
   way to see it, bound it, or turn it off from chat. A reasoning-only reply
   produced an empty bubble.

2. **Chat waited in line behind the AI's own background work.** llama-server
   runs one slot (`-np 1`): night-autonomy, continuous research, and company
   workers all share it. Chat queued behind whatever was already generating —
   seconds for a research turn, up to the 591 s read timeout behind a long one,
   at which point chat failed with "timed out". Worse, **chat never asked the
   background to step aside**: the foreground "lease" was only taken by the
   `/v1` relay, so autonomy and workers never even knew a person was typing.

3. **The cache kept getting thrown away.** The single slot caches one
   conversation. Every background turn overwrote it (and background turns run
   `cache_prompt: false`), so the *next* chat turn re-read its entire history
   from cold — a few seconds on a short chat, far longer on a long one. Most
   turns right after a pause paid this cost.

4. **No feedback and no stop.** The page showed a frozen "Thinking…": no
   streamed thoughts, no elapsed time, no token counter, no Stop button. Closing
   or reloading the tab mid-think did **not** free the slot (nothing was being
   written to detect the disconnect), so the model kept generating and the next
   request got "a request is already running".

A side effect of the same design: the chat path sent the model **no tools and
no system prompt**, which is why it would say it had none — the whole tool suite
existed but was wired only into the autonomy/solve paths, never into chat.

---

## 2. What is fixed in the code (shipped in this tree)

All of these are in the current repository and covered by tests.

- **Thoughts and text stream live.** The client now forwards
  `reasoning_content`/`reasoning` and assembles `tool_calls`; the service emits
  `reasoning`, `status`, `tool_call`, `tool_result` and `stats` SSE events; the
  page renders a collapsible thinking block (and also splits inline
  `<think>…</think>` for servers that don't separate it). Visible output now
  starts after the queue + prompt-eval, not after all the thinking.

- **A real status line.** Phase (waiting / thinking / using a tool / writing),
  elapsed seconds, a live **tokens/second** meter, and a **context meter**
  showing how full the window is. No more zero-feedback "Thinking…".

- **Thinking is controllable.** A per-person "think out loud" toggle maps to
  `enable_thinking`; there's a "Retry without thinking" action; and
  `chat_max_tokens` can cap the whole reply (thinking included).

- **Chat gets priority over background work.** A chat stream now takes the
  foreground lease the moment it starts and holds a short **grace lease** for a
  couple of minutes after each turn (`chat_priority`, on by default). Autonomy,
  research and workers wait while someone is chatting, so the queue clears and
  the KV cache survives between a person's turns.

- **A working Stop button.** `/api/chat-stop` cancels the stream server-side by
  stream id — including during the thinking phase — and the partial reply is
  kept. A dropped tab is now noticed quickly because status frames are being
  written.

- **The full tool suite is wired into chat.** Search, browse, memory, math and
  the declared extensions, shown in the Tools panel, gated by `chat_tools`
  (on by default) and role. The model now has tools and a system prompt.

- **The global lock was narrowed.** Signing in, registering, listing chats,
  changing settings, voice and ComfyUI no longer return "a request is already
  running" while someone else is streaming.

- **Honest end-of-stream.** A truncated upstream or an empty reply is reported
  rather than silently saved as a successful answer.

See `API.md` for the SSE event table and `docs/SETTINGS.md` for every setting.

---

## 3. What you do on the Spark (only you can)

### a. Deploy this version
None of section 2 takes effect until the Spark is running this code. Sync the
repo to the Spark and restart the service (and the autonomy/worker units, so
they pick up the lease-honouring behaviour). The SSH step needs your password,
which I can't enter — run it yourself.

### b. Settings (Settings → System / Chat) — most are already the right default
- `chat_priority` — **on by default.** Leave it on; this is the fix that makes
  chat pre-empt background work.
- `chat_tools` — **on by default.** Leave on to keep the tool suite in chat.
- `chat_temperature` — default `0.6`; set your preferred creativity.
- `chat_max_tokens` — default `0` (uncapped). Set e.g. `8192` if you want
  shorter, faster, more predictable replies (caps thinking + answer together).
- `chat_tool_rounds` — default `6`; how many tool steps before it must answer.

### c. Free the slot during the day (optional, biggest single win if you chat a lot)
With `chat_priority` on, background now yields — but it still runs between your
turns. If you want the slot fully clear while you work:
- turn `autonomy_enabled` and/or `company_workers` **off** during the day, or
- raise `autonomy_sleep` (default 180 s) so cycles are rarer.
This is also the quickest way to **confirm the diagnosis**: turn them off, chat,
and watch time-to-first-token collapse — that proves queueing/eviction was the cause.

### d. Let people sign themselves up
By default `open_registration` is **off** (operator creates accounts). To let
signed-out people register:
- turn on `open_registration` for username/password self-signup, **and/or**
- configure email sign-up below (magic link).

### e. Email sign-up (magic link)
`magic_link` is on by default but does nothing until SMTP is set. Fill in
(Settings → the email section):
- `smtp_host` (unset = email sign-in stays off), `smtp_port` (587 STARTTLS /
  465 SSL), `smtp_security` (`starttls` | `ssl` | `none`)
- `smtp_user`, `smtp_from` (defaults to the user), and **`smtp_password`** —
  **you enter this yourself; I don't handle mailbox passwords.**
- `public_url` — the address people actually reach the page at, used to build
  the emailed link. Leave unset to use the address the request arrived on
  (fine for a single LAN/Tailscale address; set it if you're behind a proxy or
  custom domain).

### f. Bigger throughput wins (optional — verify against your llama build first)
- **A second slot** (`-np 2` in `deploy/serve-1m-vision.sh`) with chat pinned to
  one slot removes queueing and cache eviction outright. Cost: context memory per
  slot, and two streams share memory bandwidth (the stated generation bottleneck).
- **Lower quant or speculative decoding** raises raw tok/s. Q8 weights are the
  current throughput limit per `deploy/serve-1m-vision.sh`.
- **Prompt-cache persistence / a reasoning budget flag** if build b12994 offers
  them. Confirm with `llama-server --help` on the box before relying on either.

---

## 4. How to confirm it worked
- Watch the new status line: first token should appear quickly, and the tok/s
  and context meters update live while it writes.
- A/B test: with autonomy/workers off vs on, compare time-to-first-token on the
  same prompt.
- In the browser network panel, the `stats` SSE event reports
  `tokens_per_second` and elapsed time per turn; `tokens − chars/4` approximates
  how much of a turn was hidden thinking.
