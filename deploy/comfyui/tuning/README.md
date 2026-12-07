# Workflow tuning candidates

Candidate grids for `scripts/comfyui_tune.py` (gated UCB repeated measurement).
The originals in `deploy/comfyui/workflows/` are never modified; adopted variants
are written as new workflows named after the candidate and carry a
`_meta.helix_tuning` evidence block.

| file | domain | base workflow | candidates |
|---|---|---|---|
| image-candidates.json | image | image-sd15-txt2img | steps 12/8, 448px, LCM-LoRA 6/8 steps |
| video-candidates.json | video | video-frame-refine-sd15 | 10 steps, 8 steps, 384px + 8 steps |

Quality gates only reject corrupt/degenerate output (missing output, near-uniform
image, tiny video/audio). Aesthetic differences (especially the LCM-LoRA style
shift) still require human review before a variant replaces anything.
