"""One-command synthetic throughput & selective output-gating benchmark.

Usage::

    python -m cuda_block_rms_router.benchmark
    python -m cuda_block_rms_router.benchmark --backend torch --frames 80 --height 256 --width 256
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import importlib
import importlib.util
import random
import time
from typing import Any, Literal

from .metrics import DEFAULT_BLOCK_SIZE, DEFAULT_GUARD_RMS
from .router import NullStreamBackend, SingleStreamFallbackRouter

BackendName = Literal["auto", "torch", "numpy", "stdlib"]

HAS_NUMPY: bool = importlib.util.find_spec("numpy") is not None
HAS_TORCH: bool = importlib.util.find_spec("torch") is not None


@dataclass(frozen=True)
class BenchmarkSummary:
    backend: str
    frames: int
    height: int
    width: int
    block_size: int
    guard_rms: float
    workers: int
    injected_anomalies: int
    routed_to_fallback: int
    fallback_rate: float
    elapsed_seconds: float
    frames_per_second: float
    max_rms_seen: float
    mean_rms: float


def _resolve_backend(backend: BackendName, force_pure_python: bool) -> str:
    if force_pure_python or backend == "stdlib":
        return "stdlib"
    if backend == "torch":
        if not HAS_TORCH:
            raise RuntimeError("PyTorch backend requested but 'torch' is not installed")
        return "torch"
    if backend == "numpy":
        if not HAS_NUMPY:
            raise RuntimeError("NumPy backend requested but 'numpy' is not installed")
        return "numpy"
    if HAS_TORCH:
        return "torch"
    if HAS_NUMPY:
        return "numpy"
    return "stdlib"


def _build_synthetic_pair(
    *,
    height: int,
    width: int,
    block_size: int,
    anomaly: bool,
    rng: random.Random,
    backend: str,
) -> tuple[Any, Any]:
    """Generate a synthetic (primary, fallback) frame pair.

    Nominal frames share gentle sub-threshold noise (~0.012 RMS). Anomaly
    frames inject a localized artifact inside one spatial tile simulating
    volumetric smoke or a thin-pole fast-pan collapse (~0.20+ block RMS).
    """
    tile_h = min(block_size, height)
    tile_w = min(block_size, width)
    ph = max(1, (tile_h + 1) // 2)
    pw = max(1, (tile_w + 1) // 2)

    if backend == "torch":
        torch = importlib.import_module("torch")
        gen = torch.Generator().manual_seed(rng.randrange(1 << 30))
        base = torch.empty((1, 3, height, width), dtype=torch.float32).uniform_(
            0.10,
            0.55,
            generator=gen,
        )
        noise = torch.empty((1, 3, height, width), dtype=torch.float32).normal_(
            0.0,
            0.010,
            generator=gen,
        )
        primary = (base + noise).clamp(0.0, 1.0)
        fallback = base.clone()
        if anomaly:
            primary[:, :, :ph, :pw] = (fallback[:, :, :ph, :pw] + 0.40).clamp(0.0, 1.0)
        return primary, fallback

    if backend == "numpy":
        np = importlib.import_module("numpy")
        np_rng = np.random.default_rng(rng.randrange(1 << 30))
        base = np_rng.uniform(0.10, 0.55, size=(1, 3, height, width)).astype(np.float32)
        noise = np_rng.normal(0.0, 0.010, size=(1, 3, height, width)).astype(np.float32)
        primary = np.clip(base + noise, 0.0, 1.0)
        fallback = base.copy()
        if anomaly:
            primary[:, :, :ph, :pw] = np.clip(fallback[:, :, :ph, :pw] + 0.40, 0.0, 1.0)
        return primary, fallback

    base_val = rng.uniform(0.15, 0.50)
    primary_frame = [
        [[base_val + rng.uniform(-0.01, 0.01) for _ in range(width)] for _ in range(height)]
        for _ in range(3)
    ]
    fallback_frame = [[[base_val for _ in range(width)] for _ in range(height)] for _ in range(3)]
    if anomaly:
        for ch in range(3):
            for r in range(ph):
                for c in range(pw):
                    primary_frame[ch][r][c] = min(1.0, fallback_frame[ch][r][c] + 0.40)
    return [primary_frame], [fallback_frame]


def run_benchmark(
    *,
    frames: int = 60,
    height: int = 128,
    width: int = 128,
    block_size: int = DEFAULT_BLOCK_SIZE,
    guard_rms: float = DEFAULT_GUARD_RMS,
    anomaly_rate: float = 0.10,
    workers: int = 4,
    seed: int = 42,
    backend: BackendName = "auto",
    force_pure_python: bool = False,
) -> BenchmarkSummary:
    """Run synthetic multi-threaded quality-gating benchmark and return metrics."""
    active_backend = _resolve_backend(backend, force_pure_python)
    rng = random.Random(seed)

    anomaly_flags = [rng.random() < anomaly_rate for _ in range(frames)]
    if frames >= 5 and not any(anomaly_flags):
        anomaly_flags[0] = True

    pairs = [
        _build_synthetic_pair(
            height=height,
            width=width,
            block_size=block_size,
            anomaly=is_anom,
            rng=rng,
            backend=active_backend,
        )
        for is_anom in anomaly_flags
    ]

    router = SingleStreamFallbackRouter(
        primary=lambda a, b, t: a,
        fallback=lambda a, b, t: b,
        block_size=block_size,
        guard_rms=guard_rms,
        stream_backend=NullStreamBackend(),
    )

    t0 = time.perf_counter()
    if workers <= 1:
        for primary_in, fallback_in in pairs:
            router.route(primary_in, fallback_in, 0.5)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(router.route, p, f, 0.5) for p, f in pairs]
            for fut in futures:
                fut.result()
    elapsed = max(time.perf_counter() - t0, 1e-9)

    stats = router.stats()
    return BenchmarkSummary(
        backend=active_backend,
        frames=stats.total_frames,
        height=height,
        width=width,
        block_size=block_size,
        guard_rms=guard_rms,
        workers=workers,
        injected_anomalies=sum(1 for flag in anomaly_flags if flag),
        routed_to_fallback=stats.fallback_frames,
        fallback_rate=stats.fallback_rate,
        elapsed_seconds=elapsed,
        frames_per_second=stats.total_frames / elapsed,
        max_rms_seen=stats.max_rms_seen,
        mean_rms=stats.mean_rms,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Synthetic benchmark for 64x64 block-RMS disagreement quality gating."
    )
    parser.add_argument("--frames", type=int, default=60, help="Frames to evaluate (default: 60)")
    parser.add_argument("--height", type=int, default=128, help="Frame height (default: 128)")
    parser.add_argument("--width", type=int, default=128, help="Frame width (default: 128)")
    parser.add_argument(
        "--block-size",
        type=int,
        default=DEFAULT_BLOCK_SIZE,
        help="Spatial RMS tile size",
    )
    parser.add_argument(
        "--guard-rms",
        type=float,
        default=DEFAULT_GUARD_RMS,
        help="Fallback RMS threshold",
    )
    parser.add_argument(
        "--anomaly-rate",
        type=float,
        default=0.10,
        help="Fraction of frames with localized artifacts",
    )
    parser.add_argument("--workers", type=int, default=4, help="Concurrent caller threads")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument(
        "--backend",
        choices=["auto", "torch", "numpy", "stdlib"],
        default="auto",
        help="Compute backend (default: auto)",
    )
    parser.add_argument(
        "--pure-python",
        action="store_true",
        help="Force pure-stdlib path even if NumPy/PyTorch are installed",
    )
    args = parser.parse_args(argv)

    active_backend = _resolve_backend(args.backend, args.pure_python)
    h, w = args.height, args.width
    if active_backend == "stdlib" and argv is None and h == 128 and w == 128:
        h, w = 32, 32

    summary = run_benchmark(
        frames=args.frames,
        height=h,
        width=w,
        block_size=args.block_size,
        guard_rms=args.guard_rms,
        anomaly_rate=args.anomaly_rate,
        workers=args.workers,
        seed=args.seed,
        backend=args.backend,
        force_pure_python=args.pure_python,
    )

    print("cuda-block-rms-router benchmark")
    print("-" * 44)
    print(f"Backend            : {summary.backend}")
    print(
        f"Resolution / Block : {summary.width}x{summary.height} "
        f"(block={summary.block_size}, guard_rms={summary.guard_rms:.2f})"
    )
    print(f"Frames / Workers   : {summary.frames} frames across {summary.workers} threads")
    print(f"Injected Anomalies : {summary.injected_anomalies} / {summary.frames}")
    print(
        f"Selected Fallback  : {summary.routed_to_fallback} / {summary.frames} "
        f"({summary.fallback_rate * 100:.1f}%)"
    )
    print(f"Max / Mean RMS     : {summary.max_rms_seen:.4f} / {summary.mean_rms:.4f}")
    print(
        f"Throughput         : {summary.frames_per_second:.1f} frames/s "
        f"({summary.elapsed_seconds * 1000:.1f} ms)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
