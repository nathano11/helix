# HELIX GPU tuning image (aarch64 / NVIDIA GB10 Spark) - lean variant
#
# Base dominates size (~18 GB): it is the validated NGC CUDA 13 / torch 2.9
# arm64 stack. This image adds only the tuning modules (no pip install, no
# package metadata, no build tools), runs unprivileged, and keeps every cache
# in /tmp so the root filesystem can be mounted read-only.
#
#   docker build -f deploy/gpu/Dockerfile -t helix-gpu:local .
#   docker run --rm --runtime nvidia --network none --read-only \
#     --tmpfs /tmp:rw,noexec,nosuid,size=2g --cap-drop=ALL \
#     --security-opt=no-new-privileges --memory=12g --cpus=8 --pids-limit=256 \
#     -v $HOME/helix-state:/state helix-gpu:local \
#     --state /state gpu-autotune --budget-s 120
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:25.09-py3
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.title="HELIX GPU tuning lab" \
      org.opencontainers.image.description="Sandboxed torch/CUDA tuning for the HELIX harness" \
      org.opencontainers.image.source="https://github.com/nathano11/helix"

ARG UID=1000
ARG GID=1000
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
    TRITON_CACHE_DIR=/tmp/triton \
    CUDA_CACHE_PATH=/tmp/cuda-cache

WORKDIR /opt/helix
COPY --chown=${UID}:${GID} qwen_learning/__init__.py \
     qwen_learning/gpu_cli.py \
     qwen_learning/gpu_tuner.py \
     qwen_learning/gpu_autotune.py \
     qwen_learning/torch_int2.py \
     ./qwen_learning/

USER ${UID}:${GID}
ENTRYPOINT ["python", "-B", "-m", "qwen_learning.gpu_cli"]
CMD ["--state", "/state", "gpu-autotune", "--budget-s", "120", "--max-util", "25", "--wait-idle", "300"]
