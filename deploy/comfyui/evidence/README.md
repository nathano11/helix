# Evidence bundle (2026-12-07)

Verified artifacts and receipts for the Spark ComfyUI + music deployment.
Everything here was produced by the scripts in `scripts/comfyui_*` against the
live services on `127.0.0.1:8188` (ComfyUI v0.47.0) and `127.0.0.1:8189`
(isolated MusicGen-small service). Containers are currently stopped.

## Image / video outputs (verified)

| file | workflow | timing | notes |
|---|---|---|---|
| `image-sd15-txt2img_00001_.png` | image-sd15-txt2img | 10.03 s first run | 512x512, sha256 in the run receipt |
| `style-cinematic-still_00001_.png` | style-cinematic-still | 6.19 s | style metadata present in workflow, ComfyUI ignored it |
| `image-sd15-img2img-refine_00001_.png` | image-sd15-img2img-refine | 4.09 s | denoise 0.45 |
| `image-upscale-esrgan_00001_.png` | image-upscale-esrgan | 6.02 s | 512 -> 2048 px |
| `video-frame-refine-sd15_00001_.mp4` | video-frame-refine-sd15 | 30.08 s | h264 512x512 16 fps 1.0 s, 440,458 B |
| `video-frame-refine-frame4.png` | (ffmpeg extract) | - | visual check of the refined clip |

## Music outputs (verified)

| file | mode | timing | duration |
|---|---|---|---|
| `20261207-213552_2a3ac697_text2music.wav` | text2music | 12.11 s warm (cuda) | 7.94 s, 32 kHz mono, 508,204 B |
| `20261207-213602_aca22af8_continue.wav` | continuation (audio prompt) | 9.74 s warm | 13.88 s (7.94 s prompt + ~5.94 s new), 888,364 B |
| `20261207-213602_aca22af8_continue.json` | receipt | - | same sha256 as the WAV sidecar |

## Receipts / inventories

- `frame-refine.receipt.json`, `music-smoke.receipt.json` - full HTTP receipts
  (prompt ids, wall times, output paths, sha256, system stats).
- `workflows-install.receipt.json` - HELIX workflow store install log (14
  workflows, 3 styles).
- `models-inventory.json`, `music-models-inventory.json` - exact model sizes.
- `tuning/` - preliminary learning-tools tuning round: ledger
  (`tune-state.json`, `tune-plan.json`, `tune-history*.jsonl`), receipts, and
  the marked candidate variants. Read the PRELIMINARY note in docs/COMFYUI.md
  section 8b before using those numbers: the round is cache/flag-hook
  contaminated and no winner is adopted.
