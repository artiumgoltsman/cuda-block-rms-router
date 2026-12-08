"""Single-stream CUDA fallback router with deterministic stream handoff.

Why pin the fallback interpolator to ONE dedicated CUDA stream inside a lock?
PyTorch's CUDA caching allocator tracks freed memory pools per CUDA stream.
When concurrent caller threads invoke a secondary model (e.g., RIFE 4.26) on
their own caller streams, each stream retains its own cached activation pool
even when invocations are serialized with ``threading.Lock()``—driving VRAM
past 15.5 GB into host RAM paging.

Pinning fallback execution onto one dedicated stream inside the lock with
explicit ``wait_stream(caller_stream)`` -> run -> ``synchronize()`` handoffs
eliminates cross-stream allocator fragmentation while preserving ordering.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
import threading
from typing import Any, Callable, Protocol, runtime_checkable

from .metrics import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_GUARD_RMS,
    _is_numpy_array,
    _is_torch_tensor,
    block_rms_disagreement,
)


@runtime_checkable
class StreamProtocol(Protocol):
    """Minimal CUDA-stream interface for explicit cross-stream synchronization."""

    def wait_stream(self, stream: Any) -> None: ...

    def synchronize(self) -> None: ...


@runtime_checkable
class StreamBackend(Protocol):
    """Injectable stream lifecycle backend for CUDA execution or deterministic testing."""

    def current_stream(self) -> Any: ...

    def create_stream(self) -> StreamProtocol: ...

    def stream_context(self, stream: StreamProtocol) -> AbstractContextManager[Any]: ...


class NullStream:
    """No-op stream implementation used on CPU-only environments."""

    def __init__(self, name: str = "cpu-null") -> None:
        self.name = name

    def wait_stream(self, stream: Any) -> None:
        return None

    def synchronize(self) -> None:
        return None


class NullStreamBackend:
    """CPU-safe backend mirroring CUDA stream handoff calls as deterministic no-ops."""

    def __init__(self) -> None:
        self._default = NullStream("cpu-default")

    def current_stream(self) -> NullStream:
        return self._default

    def create_stream(self) -> NullStream:
        return NullStream("cpu-fallback")

    def stream_context(self, stream: StreamProtocol) -> AbstractContextManager[None]:
        return nullcontext()


class TorchCudaStreamBackend:
    """PyTorch CUDA stream backend using ``torch.cuda.Stream`` and ``torch.cuda.stream``."""

    def __init__(self, device: Any = None) -> None:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("TorchCudaStreamBackend requires an available CUDA device")
        self._torch = torch
        self._device = device

    def current_stream(self) -> Any:
        return self._torch.cuda.current_stream(self._device)

    def create_stream(self) -> Any:
        return self._torch.cuda.Stream(device=self._device)

    def stream_context(self, stream: StreamProtocol) -> AbstractContextManager[Any]:
        return self._torch.cuda.stream(stream)


def resolve_stream_backend(prefer_cuda: bool = True) -> StreamBackend:
    """Return ``TorchCudaStreamBackend`` when CUDA is available, else ``NullStreamBackend``."""
    if prefer_cuda:
        try:
            import torch

            if torch.cuda.is_available():
                return TorchCudaStreamBackend()
        except ImportError:
            pass
    return NullStreamBackend()


@dataclass(frozen=True)
class RoutingStats:
    """Immutable snapshot of router fallback telemetry."""

    fallback_frames: int
    total_frames: int
    calls: int
    max_rms_seen: float
    mean_rms: float

    @property
    def fallback_rate(self) -> float:
        return (self.fallback_frames / self.total_frames) if self.total_frames > 0 else 0.0


@dataclass(frozen=True)
class RoutingResult:
    """Detailed routing output for a single batch."""

    output: Any
    block_rms: Any
    fallback_mask: list[bool]
    fallback_count: int
    batch_size: int


def _invoke_interpolator(interpolator: Any, frame_a: Any, frame_b: Any, t: Any) -> Any:
    if hasattr(interpolator, "between") and callable(interpolator.between):
        return interpolator.between(frame_a, frame_b, t)
    if callable(interpolator):
        return interpolator(frame_a, frame_b, t)
    raise TypeError("Interpolator must be callable or expose a .between(a, b, t) method")


def _extract_rms_values(rms: Any) -> list[float]:
    if _is_torch_tensor(rms):
        return [float(v) for v in rms.detach().cpu().tolist()]
    if _is_numpy_array(rms):
        return [float(v) for v in rms.tolist()]
    return [float(v) for v in rms]


def _select_outputs(primary: Any, fallback: Any, rms: Any, guard_rms: float) -> tuple[Any, list[bool]]:
    rms_values = _extract_rms_values(rms)
    mask = [val > guard_rms for val in rms_values]

    if _is_torch_tensor(primary) and _is_torch_tensor(fallback):
        import torch

        bad = rms > guard_rms
        selected = torch.where(bad.view(-1, 1, 1, 1), fallback, primary)
        return selected, mask

    if _is_numpy_array(primary) and _is_numpy_array(fallback):
        import numpy as np

        bad = np.asarray(mask, dtype=bool).reshape(-1, 1, 1, 1)
        selected = np.where(bad, fallback, primary)
        return selected, mask

    selected_list = [fallback[i] if use_fb else primary[i] for i, use_fb in enumerate(mask)]
    return selected_list, mask


class SingleStreamFallbackRouter:
    """Routes frames to a fast primary interpolator, picking a single-stream fallback on block-RMS disagreement.

    The fallback model is pinned to a single dedicated stream guarded by a lock
    with explicit ``wait_stream(caller_stream)`` -> run -> ``synchronize()``
    ordering so multi-threaded callers do not create per-stream VRAM allocator
    pools.
    """

    def __init__(
        self,
        primary: Callable[..., Any] | Any,
        fallback: Callable[..., Any] | Any,
        *,
        block_size: int = DEFAULT_BLOCK_SIZE,
        guard_rms: float = DEFAULT_GUARD_RMS,
        stream_backend: StreamBackend | None = None,
        lock: Any | None = None,
    ) -> None:
        if guard_rms < 0.0:
            raise ValueError(f"guard_rms must be non-negative, got {guard_rms!r}")
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
            raise ValueError(f"block_size must be a positive integer, got {block_size!r}")

        self._primary = primary
        self._fallback = fallback
        self.block_size = block_size
        self.guard_rms = float(guard_rms)
        self._backend: StreamBackend = stream_backend or resolve_stream_backend(prefer_cuda=True)
        self._lock = lock if lock is not None else threading.Lock()
        self._fallback_stream: StreamProtocol = self._backend.create_stream()

        self._fallback_frames = 0
        self._total_frames = 0
        self._calls = 0
        self._max_rms_seen = 0.0
        self._sum_rms = 0.0

    @property
    def fallback_stream(self) -> StreamProtocol:
        """The single dedicated stream allocated for fallback inference."""
        return self._fallback_stream

    def route(self, frame_a: Any, frame_b: Any, t: Any = 0.5) -> RoutingResult:
        """Interpolate a batch and return selected frames alongside block-RMS diagnostics."""
        primary_out = _invoke_interpolator(self._primary, frame_a, frame_b, t)

        with self._lock:
            caller_stream = self._backend.current_stream()
            self._fallback_stream.wait_stream(caller_stream)
            with self._backend.stream_context(self._fallback_stream):
                fallback_out = _invoke_interpolator(self._fallback, frame_a, frame_b, t)
            self._fallback_stream.synchronize()

            rms = block_rms_disagreement(primary_out, fallback_out, block_size=self.block_size)
            selected, mask = _select_outputs(primary_out, fallback_out, rms, self.guard_rms)

            rms_values = _extract_rms_values(rms)
            fb_count = sum(1 for flag in mask if flag)
            batch_size = len(mask)
            self._fallback_frames += fb_count
            self._total_frames += batch_size
            self._calls += 1
            if rms_values:
                batch_max = max(rms_values)
                if batch_max > self._max_rms_seen:
                    self._max_rms_seen = batch_max
                self._sum_rms += sum(rms_values)

        return RoutingResult(
            output=selected,
            block_rms=rms,
            fallback_mask=mask,
            fallback_count=fb_count,
            batch_size=batch_size,
        )

    def between(self, frame_a: Any, frame_b: Any, t: Any = 0.5) -> Any:
        """Drop-in ``Interp.between(a, b, t)`` interface returning only the selected batch."""
        return self.route(frame_a, frame_b, t).output

    def stats(self) -> RoutingStats:
        """Return a thread-safe snapshot of cumulative routing telemetry."""
        with self._lock:
            mean_rms = (self._sum_rms / self._total_frames) if self._total_frames > 0 else 0.0
            return RoutingStats(
                fallback_frames=self._fallback_frames,
                total_frames=self._total_frames,
                calls=self._calls,
                max_rms_seen=self._max_rms_seen,
                mean_rms=mean_rms,
            )

    def reset_stats(self) -> None:
        """Reset cumulative routing counters."""
        with self._lock:
            self._fallback_frames = 0
            self._total_frames = 0
            self._calls = 0
            self._max_rms_seen = 0.0
            self._sum_rms = 0.0
