"""The HELIX harness package: bounded, offline, independently verified."""

try:
    from .arms import VERSION as __version__  # single source of truth
except ImportError:  # slim GPU-lab image ships only the tuning modules
    __version__ = "0+gpulab"
