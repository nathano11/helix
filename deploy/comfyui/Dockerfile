# HELIX ComfyUI media image (aarch64 / NVIDIA GB10 Spark)
#
# Built FROM the already-validated helix-gpu:local layer (NGC CUDA 13 / torch 2.9
# arm64), so building never pulls the 18 GB NVIDIA base again. ComfyUI and its
# Python dependencies are installed at build time (network required); model
# weights live outside the image in the host data directory.
#
#   docker build -f deploy/comfyui/Dockerfile -t helix-comfy:local deploy/comfyui
#
# Runtime contract (see scripts/comfyui_run.sh):
#   - loopback only: 127.0.0.1:8188
#   - /data is the only writable bind mount (models, input, output, user, temp)
#   - root filesystem read-only, /tmp is a noexec tmpfs
#   - run as uid 1000:1000 so host state files stay owned by nollspark
#
# The base image is pinned by the local tag; the ComfyUI version is pinned by
# tag so a rebuild inside this repo is byte-stable for the checked-out commit.
ARG BASE_IMAGE=helix-gpu:local
FROM ${BASE_IMAGE}

USER root
ENV DEBIAN_FRONTEND=noninteractive \
    HF_HOME=/data/cache/huggingface \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# ffmpeg is required by ComfyUI's video/audio encoders at runtime; libsndfile1
# by scipy/waveform io paths. Both are Debian packages, no pip build needed.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl ffmpeg libsndfile1 \
 && rm -rf /var/lib/apt/lists/*

ARG COMFYUI_REPO=https://github.com/comfyanonymous/ComfyUI
ARG COMFYUI_REF=v0.47.0
RUN git clone --depth 1 --branch ${COMFYUI_REF} ${COMFYUI_REPO} /opt/comfyui \
 && rm -rf /opt/comfyui/.git \
 && grep -m1 '^version' /opt/comfyui/pyproject.toml

# torch/torchvision/torchaudio are provided (and validated) by the base image.
# Installing them from PyPI would replace the NGC arm64 cu130 build, so the
# filtered requirement file is what we install. Everything else is upstream.
RUN grep -viE '^(torch|torchvision|torchaudio)([=<>!~ ].*)?$' /opt/comfyui/requirements.txt \
      > /tmp/comfy-requirements.txt \
 && echo "--- filtered requirements ---" \
 && cat /tmp/comfy-requirements.txt \
 && python -m pip install --no-cache-dir -r /tmp/comfy-requirements.txt \
 && rm -f /tmp/comfy-requirements.txt

# HELIX-owned isolated music service (optional, its own container/port 8189).
COPY music/ /opt/helix-music/
COPY entrypoint.sh /opt/helix-media/entrypoint.sh
RUN chmod 0755 /opt/helix-media/entrypoint.sh

USER 1000:1000
WORKDIR /opt/comfyui
# --base-directory puts models/input/output/temp/user under /data so the rest of
# the image can stay read-only. reserve-vram keeps headroom for the live
# llama-server; pinned memory is disabled because unified-memory hosts get no
# benefit from it and it can worsen the OOM margin. Extra flags can be appended
# by the caller (scripts/comfyui_run.sh honours HELIX_COMFY_EXTRA_ARGS).
ENTRYPOINT ["/opt/helix-media/entrypoint.sh"]
CMD []
