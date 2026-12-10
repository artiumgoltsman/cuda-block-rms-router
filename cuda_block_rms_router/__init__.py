"""64x64 block-RMS disagreement router and single-stream CUDA fallback pool fix."""

from .metrics import DEFAULT_BLOCK_SIZE, DEFAULT_GUARD_RMS, block_rms_disagreement
from .router import (
    NullStream,
    NullStreamBackend,
    RoutingResult,
    RoutingStats,
    SingleStreamFallbackRouter,
    StreamBackend,
    StreamProtocol,
    TorchCudaStreamBackend,
    resolve_stream_backend,
)

__all__ = [
    "DEFAULT_BLOCK_SIZE",
    "DEFAULT_GUARD_RMS",
    "NullStream",
    "NullStreamBackend",
    "RoutingResult",
    "RoutingStats",
    "SingleStreamFallbackRouter",
    "StreamBackend",
    "StreamProtocol",
    "TorchCudaStreamBackend",
    "block_rms_disagreement",
    "resolve_stream_backend",
]

__version__ = "0.3.0"
