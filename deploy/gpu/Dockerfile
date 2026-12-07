# HELIX GPU tuning image (aarch64 / NVIDIA GB10 Spark)
#
# The host venv deliberately has no torch; this image supplies a custom,
# version-pinned CUDA/torch stack from NVIDIA NGC so tuning results are
# attributable to a known environment. Build on the Spark itself:
#   docker build -f deploy/gpu/Dockerfile -t helix-gpu:local .
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:25.09-py3
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
WORKDIR /opt/helix

COPY pyproject.toml README.md ./
COPY qwen_learning ./qwen_learning
RUN python -m pip install --no-cache-dir --no-build-isolation -e . \
    && (python -m pip install --no-cache-dir gmpy2 pycosat || true)

# Unit tests are optional at image build time; run them from the mounted repo if wanted.
ENV HELIX_IN_CONTAINER=1
ENTRYPOINT ["python", "-B", "-m", "qwen_learning"]
CMD ["--state", "/state", "gpu-autotune", "--budget-s", "120", "--max-util", "25", "--wait-idle", "300"]
