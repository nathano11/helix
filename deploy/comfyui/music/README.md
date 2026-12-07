# HELIX music service (isolated container, port 8189)

This directory holds the optional local music-generation service that reuses the
`helix-comfy:local` image (transformers + torch are already installed there). It is
deliberately separate from ComfyUI: MusicGen inference is a small HTTP service on
loopback port 8189 so it never sits in ComfyUI's model-memory budget.

See `docs/COMFYUI.md` for the format of `helix_music` presets and the run commands.
