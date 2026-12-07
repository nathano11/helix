# ComfyUI + music media pipeline on the Spark

**Status (2026-12-07):** deployed and verified for image generation/refinement/upscale,
video *refinement* (frame level), and local music generation/continuation. Video
*diffusion* generation, 3D generation, and ACE-Step music are authored as staged
workflows because they need more unified GPU memory than is currently free while
the live llama-server is resident. Containers are **stopped** as of the last handoff
so LLM benchmarks are uncontaminated (see "Pause state" below).

Everything is local and loopback-only; no HELIX service (helix.service, llama.service,
autonomy, GPU timer) was restarted or reconfigured.

---

## 1. Host constraint that drives every decision

Measured on the Spark (aarch64 NVIDIA GB10, 121.7 GiB unified memory, driver 580.x):

| measurement | value |
|---|---|
| total unified GPU memory | 130,661,003,264 B (121.7 GiB) |
| llama-server resident allocation | 57,523 MiB (~56 GiB) |
| **free GPU memory while llama is live** | **~5.7 GiB** (`torch.cuda.mem_get_info`) |
| ComfyUI dynamic-VRAM headroom reported at start | 7,788 MB |
| host MemAvailable | ~30-32 GiB |
| prior kernel OOM evidence | `Dec 06 10:38 ... Out of memory ... NVRM: Out of memory` |

A unified-memory OOM on this host can hard-hang the machine, so the deployment is
deliberately restricted to models that fit in the single-digit GiB range and the
container has a 24 GiB memory cap with `--read-only`, `--cap-drop=ALL`,
`no-new-privileges`, loopback-only publishing, and `--reserve-vram 1`.

**Currently safe:** SD1.5-class image models (~2.7 GiB weights), RealESRGAN x4
(~64 MiB), MusicGen-small (~2.4 GiB).
**Staged, needs an operator-approved paused/stopped llama window:** SDXL (~7 GiB),
Wan2.1 1.3B video (~10 GiB), Hunyuan3D 2.1 (~7.4 GiB), ACE-Step 1.5 (~10 GiB).

---

## 2. Installed components and paths

### Image

`helix-comfy:local` - 19.8 GB image, built **FROM `helix-gpu:local`** (the
validated NGC CUDA 13 / torch 2.9 arm64 base; the 18 GB base is never pulled again).

- ComfyUI **v0.47.0** (tag `v0.47.0`, commit `4ff9e84...`), `/opt/comfyui`.
- Python dependencies installed at build time from ComfyUI's `requirements.txt`
  with the torch/torchvision/torchaudio lines filtered out (the base image owns
  torch `2.9.0a0+50eac811a6.nv25.09`; a PyPI arm64 wheel would break the ABI).
- ffmpeg + libsndfile1 installed via apt (video/audio encode/decode).
- The optional music service is baked in at `/opt/helix-music/music_server.py`.
- Container flags: `--runtime nvidia --network bridge -p 127.0.0.1:8188:8188
  --read-only --tmpfs /tmp:rw,noexec,nosuid,size=2g --cap-drop=ALL
  --security-opt=no-new-privileges --memory=24g --cpus=12 -e HOME=/tmp
  -v /home/nollspark/comfyui-data:/data --restart unless-stopped`.
- ComfyUI flags: `--listen 0.0.0.0 --port 8188 --disable-auto-launch
  --base-directory /data --reserve-vram 1 --disable-pinned-memory`.
  (Loopback-only is enforced by the docker publish binding, not by `--listen`.)
- Data root: `/home/nollspark/comfyui-data/` -> `/data`
  (`models/`, `input/`, `output/`, `user/`, `temp/`, `cache/`, `music/`).

### Music

`helix-music` - second container from the **same** `helix-comfy:local` image,
entrypoint `python /opt/helix-music/music_server.py`, published on
`127.0.0.1:8189` only, `--memory=12g --cpus=8`, same read-only hardening,
`--restart unless-stopped`.

- Model: `facebook/musicgen-small` (300M, 2.36 GB fp32), **CC-BY-NC-4.0**
  (non-commercial licence - flagged deliberately; do not use commercially without
  a different model/licence decision).
- Weights: `/home/nollspark/comfyui-data/music/models/musicgen-small/`
  (`model.safetensors` 2,364,427,288 B + tokenizer/config files; inventory sidecar).
- Why not ComfyUI ACE-Step audio nodes: ACE-Step 1.5 turbo needs ~10 GB of weights
  (diffusion 4.79 GB + Qwen 0.6B 1.19 GB + Qwen 1.7B 3.71 GB + VAE 0.34 GB) and
  ~12-14 GB peak, which does not fit the ~5.7 GiB free GPU memory; and upstream
  arm64 torchaudio wheels are ABI-incompatible with the NGC torch build. The
  isolated service uses pure `transformers` inference (no torchaudio) and is
  wired to the same HELIX workflow store; ACE-Step remains a staged graph.

---

## 3. Model inventory (exact sizes, downloaded)

| file | bytes | purpose | dir |
|---|---:|---|---|
| `v1-5-pruned-emaonly-fp16.safetensors` | 2,132,696,762 | SD1.5 base | `models/checkpoints/` |
| `RealESRGAN_x4plus.safetensors` | 66,857,836 | 4x GAN upscale | `models/upscale_models/` |
| `musicgen-small/model.safetensors` | 2,364,427,288 | text-to-music + continuation | `music/models/musicgen-small/` |
| `musicgen-small` config/tokenizer/spiece | ~3.3 MB total | MusicGen text pipeline | same |

Sources:
`Comfy-Org/stable-diffusion-1.5`, `Comfy-Org/Real-ESRGAN`, `facebook/musicgen-small`
(Hugging Face). Receipts: `deploy/comfyui/evidence/models-inventory.json`,
`music-models-inventory.json`.

**Not downloaded (staged, see section 7):** SDXL base 6.94 GB, Wan2.1 T2V-1.3B
2.84 GB + umt5-xxl fp8 6.74 GB + wan VAE 0.25 GB, Hunyuan3D 2.1 checkpoint 7.37 GB,
ACE-Step 1.5 10.03 GB.

---

## 4. HELIX-owned workflows (state store)

Store: `/home/nollspark/helix-state/comfyui/workflows/*.json`
(repo source: `deploy/comfyui/workflows/`, installed with
`scripts/comfyui_workflows.py`). 14 workflows installed, all validated by
`qwen_learning.comfyui.save_workflow`.

| workflow | kind | verified | timing / evidence |
|---|---|---|---|
| `image-sd15-txt2img` | graph | **yes** | 10.03 s first run (incl. model load), 512x512, 20 steps; output 369,127 B sha256 `3b80ae...` |
| `image-sd15-img2img-refine` | graph | **yes** | 4.09 s; denoise 0.45, 20 steps; 372,241 B `185a25...` |
| `image-upscale-esrgan` | graph | **yes** | 6.02 s; 512 -> 2048 px, 4,436,626 B `e3a81f...` |
| `image-sd15-refine-chain` | graph | **yes** | 10.44 s; img2img + 4x upscale in one run; 4,364,915 B `eafa52...` |
| `style-cinematic-still` | graph + `_meta.helix_style` | **yes** | 6.19 s; style library entry; 385,890 B `9969a4...` |
| `style-storybook-illustration` | graph + style meta | installed (same graph shape) | style library |
| `style-soft-product-shot` | graph + style meta | installed (same graph shape) | style library |
| `video-frame-refine-sd15` | graph | **yes** | 30.08 s for 16 frames 512x512, 15 steps denoise 0.35; mp4 440,458 B `006398...` (h264 512x512 16 fps 1.0 s) |
| `music-txt2music-ambient` | music preset | **yes** | 8 s audio -> 508,204 B WAV (7.94 s, 32 kHz mono) `e9f17f...`; 12.11 s warm, cuda |
| `music-continuation-ambient` | music preset | **yes** | 7.94 s prompt audio -> 13.88 s WAV (888,364 B) `81d3b5...`; 9.74 s warm (true EnCodec audio-prompt continuation via transformers) |
| `video-wan21-txt2vid-staged` | staged graph | structurally validated | 400: `value_not_in_list` for missing models only |
| `video-wan21-refine-staged` | staged graph | structurally validated | Wan 1.3B two-pass refinement (KSampler denoise 0.35 second pass) |
| `3d-hunyuan21-img2mesh-staged` | staged graph | structurally validated | includes DecimateMesh -> MeshSmoothNormals -> SaveGLB refinement stage |
| `music-acestep15-staged` | staged graph | structurally validated | native ACE-Step 1.5 turbo graph for a paused-llama window |
| (pre-existing) `audit-panel` | graph | left untouched | owned by another workstream |

Staged graphs were submitted to ComfyUI and rejected **only** with
`value_not_in_list` for model names that were not downloaded - proof the graphs,
node classes and wiring are otherwise valid against ComfyUI 0.47.0
(`/object_info` exposes all of `ImageOnlyCheckpointLoader`,
`EmptyLatentHunyuan3Dv2`, `VAEDecodeHunyuan3D`, `VoxelToMesh`, `SaveGLB`,
`DecimateMesh`, `MeshSmoothNormals`, `Wan22ImageToVideoLatent`, `UNETLoader`,
`CLIPLoader`, `SaveVideo`, `TextEncodeAceStepAudio1.5`, `VAEDecodeAudio`, ...).

### Style / metadata representation

A **style is a runnable workflow plus bounded metadata**, not a separate database:

- The graph is a normal ComfyUI API workflow, so `harness_comfyui run` works unchanged.
- Any node may carry `"_meta": {"helix_style": {...}}` (ComfyUI ignores node-level
  `_meta`, verified: the style workflow executed successfully with the metadata present).
- Fields: `name, description, tags, target, base_model, loras, prompt_prefix,
  negative_prompt, params, notes, created`.
- `comfyui.list_workflows` (and therefore `harness_comfyui list` and
  `/api/comfyui {"op":"list"}`) now returns each row's `style` block plus a
  `styles` summary array. `save_workflow` also returns the parsed `style`.
- To add/iterate a style: `harness_comfyui load` a style workflow, edit the
  prompt/params and the `helix_style` block, then `harness_comfyui save` under a
  new name (or the same name to iterate). The workflow store is the single source
  of truth; `list` exposes names + metadata.

### Music presets in the same store

Music presets are `{"helix_music": {...}, "output": {...}}` JSON documents in the
same `workflows/` directory, so `list`/`load`/`run` work through the same
tool surface. `comfyui.submit` routes them to `127.0.0.1:8189`; ComfyUI graphs go
to `127.0.0.1:8188`. `comfyui.history` falls back to the music service and
reports `source: "comfyui"|"helix-music"`.

---

## 5. Service commands (on the Spark)

All commands are run as `nollspark`; **no sudo and no root/sudo step is needed**
(docker is available to the user, all state is under `/home/nollspark`).

    cd ~/helix

    # build the image (base helix-gpu:local must exist; no base pull)
    scripts/comfyui_build.sh

    # fetch the image models (SD1.5 + RealESRGAN); resumable, size-checked, hashed
    scripts/comfyui_models.sh --stage image

    # fetch MusicGen-small weights
    scripts/comfyui_music_models.sh

    # install/update HELIX-owned workflows and style presets
    .venv/bin/python scripts/comfyui_workflows.py --state ~/helix-state
    .venv/bin/python scripts/comfyui_workflows.py --state ~/helix-state --list

    # ComfyUI: start/stop/status/logs/free (unload resident models)
    scripts/comfyui_run.sh start        # 127.0.0.1:8188
    scripts/comfyui_run.sh status
    scripts/comfyui_run.sh free
    scripts/comfyui_run.sh stop

    # MusicGen service: same verbs on 127.0.0.1:8189
    scripts/comfyui_music_run.sh start
    scripts/comfyui_music_run.sh status
    scripts/comfyui_music_run.sh free
    scripts/comfyui_music_run.sh stop

    # end-to-end verification (writes JSON receipts)
    python3 scripts/comfyui_smoke.py \
      --workflow deploy/comfyui/workflows/image-sd15-txt2img.json \
      --output-dir ~/comfyui-data/output
    python3 scripts/comfyui_music_smoke.py \
      --output-dir ~/comfyui-data/output --duration 8 --continuation 6

    # timing benchmark (resume the paused optimization round with this)
    python3 scripts/comfyui_bench.py --reps 2 --label baseline \
      --workflows deploy/comfyui/workflows/image-sd15-txt2img.json \
                  deploy/comfyui/workflows/image-sd15-img2img-refine.json \
                  deploy/comfyui/workflows/video-frame-refine-sd15.json \
                  deploy/comfyui/workflows/music-txt2music-ambient.json \
      --output-dir ~/comfyui-data/output --json ~/comfyui-data/perf-baseline.json

A/B flag testing without rebuilding:

    HELIX_COMFY_EXTRA_ARGS="--fast" scripts/comfyui_run.sh restart

(The extra-flag hook needs the image rebuilt once from the current repo Dockerfile,
which adds `/opt/helix-media/entrypoint.sh`; the image used for the verified runs
predates that hook. Rebuild + restart is the only step required.)

---

## 6. HELIX integration status

Bridge: `qwen_learning/comfyui.py` (extended in this work; existing 3 unit tests
still pass: `3 passed`).

- `status` returns ComfyUI availability **and** a `music` sub-status.
- `list_workflows` returns `{"workflows": [...], "styles": [...]}`; rows carry
  `kind` (`workflow`/`music`) and optional `style` metadata. Fully backward
  compatible (the UI/agent still see `workflows`).
- `validate_workflow` accepts music presets (bounded: prompt <= 4000 chars,
  0.5-60 s, safe output prefix, 512 KiB cap) as well as ComfyUI graphs.
- `submit` routes music presets to 8189 and graphs to 8188; `history` queries
  both and reports its source.
- `/api/comfyui` (service) and `harness_comfyui` (agent tool) call these
  functions, so both surfaces gained the same behaviour with no service code change.
- **Verified through `harness_comfyui`**: status (comfyui available, music
  available, device cuda), list (14 workflows, 3 styles), load of a style workflow
  with metadata, save round-trip, music preset save (`kind: music`), music
  `run` -> routed to 8189 -> `query` -> `source: helix-music`, `status: success`,
  WAV output listed.
- **Verified through `/api/comfyui`** on an isolated temporary serve (port 8093,
  throwaway state, legacy-operator auth) because the live serve requires an
  operator login session for `/api/*`: no token -> 403; status 200
  (comfyui+music available); list 200 (14 workflows, styles); load style 200;
  save graph + save music preset 200; `run` image workflow -> `success`
  (512x512 PNG); `run` music preset -> `success` (WAV). Temp serve was stopped
  and the throwaway state removed. This proves the endpoint code path end to end
  without touching the running HELIX service.
- **Live-serve caveat:** `POST /api/comfyui {"op":"save"|"run"}` requires an
  operator session (`X-Qwen-Session`); with only the UI token it returns
  `401 Login required` (pre-existing auth policy). Read-only `status`/`list`/
  `load` work with the UI token.
- **Restart caveat:** the extended `comfyui.py` is already deployed to
  `~/helix/qwen_learning/comfyui.py`, but a long-lived serve process that already
  imported the old module will keep serving the old functions until HELIX is
  restarted. Graphs/status/list work either way; music preset save/run through
  the live API will start working for the agent after the next HELIX restart
  (root's call - not performed here).

Settings: no new `HELIX_*` variable was added (the settings registry is out of
scope); the music service URL is the fixed deployment constant
`http://127.0.0.1:8189`. `HELIX_COMFYUI_URL` keeps its registered default
`http://127.0.0.1:8188`, which is exactly this deployment, so no settings change
is required.

---

## 7. Blockers and staged plan (video generation, 3D, ACE-Step)

**Blocker:** ~5.7 GiB free GPU memory with llama resident; these stacks need
9-14 GiB. Unified-memory OOM can hang the host, so they are not launched while
llama holds 56 GiB. Everything else (graph, model URLs, sizes, node classes) is
ready; the only missing input is an operator-approved window with llama paused.

| staged item | models (bytes) | est. peak | graph |
|---|---|---|---|
| video T2V | wan2.1_t2v_1.3B_fp16 2.84 GB; umt5_xxl_fp8 6.74 GB; wan_2.1_vae 0.25 GB | ~11-13 GB | `video-wan21-txt2vid-staged` (480x272x17, 20 steps, uni_pc/cfg 6) |
| video refinement | same | same | `video-wan21-refine-staged` (second KSampler, denoise 0.35) |
| 3D image->mesh | hunyuan_3d_v2.1.safetensors 7.37 GB (single ImageOnlyCheckpoint) | ~9-11 GB | `3d-hunyuan21-img2mesh-staged` (4096 latent, 30 steps cfg 5, voxel 8000/256, mesh decimate+smooth) |
| music upgrade | ACE-Step 1.5 turbo 4.79 + qwen 0.6B 1.19 + qwen 1.7B 3.71 + VAE 0.34 GB | ~12-14 GB | `music-acestep15-staged` (8 steps, cfg 1, euler) |
| (optional) SDXL | sd_xl_base_1.0 6.94 GB | ~13-15 GB | not authored - deliberately out of scope per audit |

Model URLs (for the paused-llama window; not downloaded):
`Comfy-Org/Wan_2.1_ComfyUI_repackaged` split_files,
`Comfy-Org/Hunyuan-3D-2.1` `hunyuan_3d_v2.1.safetensors`,
`Comfy-Org/ACE-Step-1.5` split_files,
`stabilityai/stable-diffusion-xl-base-1.0`.

To promote one: pause llama (root/operator decision), fetch the models into the
matching `/home/nollspark/comfyui-data/models/` subdir, run the staged workflow
through `scripts/comfyui_smoke.py`, then record timings in this document and keep
the workflow name (drop the `-staged` suffix only after a verified run).

---

## 8. Performance directive (paused)

Measured **baseline** before the pause (same host state, llama resident, warm
process, 512x512 SD1.5, 20 steps unless noted):

| workload | time |
|---|---|
| txt2img 512x512, 20 steps | 10.03 s (first, cold load) / 6.19 s (warm run of the style variant) |
| img2img refine, 20 steps, denoise 0.45 | 4.09 s |
| 4x ESRGAN upscale 512 -> 2048 | 6.02 s |
| img2img + 4x upscale chain | 10.44 s |
| video frame-refine 16 x 512x512, 15 steps | 30.08 s |
| music text2music 8 s audio (warm, cuda) | 12.11 s |
| music continuation 8 s prompt + 6 s | 9.74 s |

The optimization round was **paused before any A/B experiment** by the user's
priority to keep the GPU clean for an LLM benchmark, so **no optimized workflow
variant is shipped**: shipping an unmeasured "fast" graph would violate the
"measured winners only" rule. Candidate experiments, ready to run with
`scripts/comfyui_bench.py` when the GPU is free again:

1. `--fast` and `--fast fp16_accumulation` (fp16 accumulation; ComfyUI also
   exposes `fp8_matrix_mult/cublas_ops/autotune`, untested/unavailable deps).
2. Attention backend: `--use-ck-attention` (comfy-kitchen is installed),
   `--use-sage-attention`/`--use-flash-attention` (libraries absent today).
3. SD1.5 step reduction 20 -> 12 and/or 512 -> 448 resolution (quality caveat).
4. LCM-LoRA / Hyper-SD LoRA + 4-6 steps (needs a ~135 MB LoRA download and
   quality review; not downloaded yet).
5. `--fast-disk`, `--disable-smart-memory`, `--disable-mmap`, async-offload
   stream count (cold-load vs steady-state trade-off).
6. Music: fp16 model load (halves memory and may speed decode) - measure before
   changing the default.

Rejected as unsafe/unmeasurable in this round: enabling SDXL/video/3D models to
"benchmark" them (memory OOM risk), torch.compile benchmarking while llama is
live (first-call compile contaminates the LLM benchmark and is not representative),
and re-enabling pinned memory (contradicts the memory-safety audit).

---

## 8b. Learning-tools tuning round (PRELIMINARY - not adopted)

Tool: `scripts/comfyui_tune.py`. It deliberately mirrors the existing harness
learning tools (`qwen_learning/gpu_autotune.py`, `self_improve` media domain)
instead of shipping blind fixed settings:

- fixed small candidate grid per domain (steps / sampler / resolution / LoRA),
- repeated, interleaved measurement with the baseline in every round (paired
  comparison so llama/background load drift cancels out),
- UCB-style explore/exploit score for the extra round (least-sampled arms first,
  ties by best mean - same shape as `choose_configs` in gpu_autotune),
- explicit degeneracy gate (missing/short output, near-uniform image, tiny
  video/audio) - aesthetic quality still requires human review,
- advisory adoption only: originals are never modified; a variant is saved as a
  new workflow with `_meta.helix_tuning` evidence,
- persistent ledger: `<state>/comfyui/tuning/` with `tune-state.json`
  (bandit stats + adoption), `tune-history.jsonl` (one line per measured run),
  `tune-plan.json` (advisory decisions), `variants/<name>.json` (exact JSON
  measured). Repo copy: `deploy/comfyui/evidence/tuning/`.

**Two measurement defects found in this round - therefore NO winner is claimed:**

1. The *installed* `helix-comfy:local` image predates the entrypoint hook
   (`Entrypoint=[]`, `Cmd=[python main.py ...]`), so
   `HELIX_COMFY_EXTRA_ARGS` could not be applied: the `--cache-none` and
   `--fast fp16_accumulation` phases silently ran with the default flags. The
   repo Dockerfile/entrypoint and `scripts/comfyui_run.sh` now have the hook and
   a fallback for old images; the image must be rebuilt once.
2. ComfyUI 0.47.0 with its default RAM result cache can serve a repeated
   identical submission (same graph + fixed seed) in ~0.25 s. Repeated-run means
   for identical workflows are therefore cache contaminated unless the server
   runs with `--cache-none` (or a varying seed is injected). This is exactly why
   the round is label-led "preliminary".

Preliminary numbers (default flags, warm ComfyUI, interleaved, **do not adopt**):

| domain | candidate | mean s | vs baseline | gate |
|---|---|---:|---:|---|
| image | baseline (512x512, 20 steps, dpmpp_2m/karras) | 2.62 | 1.00x | pass |
| image | steps 12 | 1.08 | 2.42x | pass (degeneracy only) |
| image | steps 8 | 0.83 | 3.15x | pass (expected detail loss) |
| image | 448x448 + 12 steps | 1.05 | 2.49x | pass (smaller output) |
| image | LCM-LoRA 6 steps (lcm/sgm_uniform, cfg 1.5) | 1.91 | 1.37x | pass (style shift; needs visual review) |
| image | LCM-LoRA 8 steps | 1.06 | 2.48x | pass (style shift; needs visual review) |
| video-refine | baseline (16 x 512x512, 15 steps) | 23.80 | 1.00x | pass |
| video-refine | 10 steps | 16.69 | 1.43x | pass |
| video-refine | 8 steps | 12.92 | 1.84x | pass |
| video-refine | 384x384 + 8 steps | 8.03 | 2.96x | pass (lower resolution) |
| music | text2music 8 s (warm, cuda) | 12.11 | - | pass (from section 4) |
| music | continuation 8 s prompt + 6 s | 9.74 | - | pass (from section 4) |

The 8 candidate variants were saved under
`~/helix-state/comfyui/workflows/*-fast-*.json` and mirrored into
`deploy/comfyui/workflows/`; each carries
`"_meta": {"helix_tuning": {"adoption_status": "preliminary-cache-contaminated"}}`.
They are useful only as starting points until the clean re-run below; the
originals remain the default workflows.

**Clean re-run (the exact next step, needs an uncontended GPU window):**

    scripts/comfyui_build.sh                    # bake the entrypoint hook
    HELIX_COMFY_EXTRA_ARGS="--cache-none" scripts/comfyui_run.sh restart
    python3 scripts/comfyui_tune.py --domain image \
      --base-workflow deploy/comfyui/workflows/image-sd15-txt2img.json \
      --candidates deploy/comfyui/tuning/image-candidates.json \
      --reps 3 --extra-rounds 1 --install-variants
    python3 scripts/comfyui_tune.py --domain video-refine \
      --base-workflow deploy/comfyui/workflows/video-frame-refine-sd15.json \
      --candidates deploy/comfyui/tuning/video-candidates.json \
      --reps 2 --extra-rounds 0 --install-variants

Re-run after `rm ~/helix-state/comfyui/tuning/{tune-state.json,tune-plan.json}`
for a clean ledger (keep the current preliminary files as evidence), and only
then promote a variant (drop the `-fast-` name or save under a chosen name) and
record the durable default.

**Durable settings:** no `HELIX_*` environment variable was added for any of
this (the settings registry completeness test would fail and the registry is
outside this workstream's edit scope). Workflow variants are data/docs, not
settings. If the re-run adopts a *server-level* flag (`--cache-none`,
`--fast fp16_accumulation`, an attention backend), the correct home is a
`qwen_learning/settings.py` entry consumed by `scripts/comfyui_run.sh` - a root
integration step, not a magic env var.

**Music tuning:** workflow-level music variants were not A/B'd this round (GPU
window was handed to the LLM/CUDA benchmark owners). The clean next step is a
server-level precision A/B: add `--dtype auto|float32|float16` to
`deploy/comfyui/music/music_server.py` (model load dtype), rebuild, and measure
8 s text2music with 3 interleaved repetitions per dtype; record in the same
`tuning/` ledger. The isolated service makes this a low-risk experiment.

## 9. Pause state / how to resume

As delivered (last action): `docker stop helix-music helix-comfy`; containers
`helix-comfy` and `helix-music` are stopped (restart policy `unless-stopped`,
so they stay down until explicitly started). Verified afterwards:

- `docker ps` -> no media containers; only pre-existing services.
- `nvidia-smi --query-compute-apps` -> only llama-server (57,523 MiB).
- host MemAvailable back to ~30 GiB.
- ports 8188/8189 closed; 8094/8091 untouched.
- `systemctl is-active helix.service llama.service` -> `active active`.

Resume commands: `scripts/comfyui_run.sh start` and
`scripts/comfyui_music_run.sh start` (after an optional
`scripts/comfyui_build.sh` rebuild to pick up the new entrypoint/extra-flag hook).

---

## 10. Files changed (for the root to integrate)

Local repo (this checkout):

- `deploy/comfyui/Dockerfile` (new) - `helix-comfy:local` build, v0.47.0 pin,
  filtered requirements, music service, entrypoint.
- `deploy/comfyui/entrypoint.sh` (new) - base flags + extra-flag hook.
- `deploy/comfyui/music/music_server.py` (new) - isolated MusicGen HTTP service.
- `deploy/comfyui/music/README.md` (new).
- `deploy/comfyui/workflows/*.json` (new, 14 files) - image, style, music,
  video-refine and staged video/3D/music graphs.
- `deploy/comfyui/evidence/*` (new) - verified outputs, receipts, inventories.
- `scripts/comfyui_build.sh`, `comfyui_models.sh`, `comfyui_run.sh`,
  `comfyui_smoke.py`, `comfyui_workflows.py`, `comfyui_music_models.sh`,
  `comfyui_music_run.sh`, `comfyui_music_smoke.py`, `comfyui_bench.py`,
  `comfyui_tune.py` (new).
- `deploy/comfyui/tuning/*.json` (new) - candidate grids for the tuning tool.
- `deploy/comfyui/workflows/*-fast-*.json` (new, preliminary) - the 8 measured
  candidates (marked `preliminary-cache-contaminated` in `_meta.helix_tuning`;
  originals unchanged).
- `deploy/comfyui/evidence/tuning/*` (new) - tuning ledger copy
  (`tune-state.json`, `tune-plan.json`, `tune-history*.jsonl`, variants,
  receipts).
- `qwen_learning/comfyui.py` (modified) - style listing, music presets,
  music-aware submit/history/status; existing tests pass.
- `docs/COMFYUI.md` (this file).

Deployed to the Spark checkout `~/helix` (untracked/modified working tree, not
committed): the same files; state at `~/helix-state/comfyui/workflows/`
(14 workflows) and `~/comfyui-data/` (models/output/input/music, receipts).
No changes were made to `qwen_learning/ui.html`, HELIX/llama/autonomy units, or
the GPU timer.
