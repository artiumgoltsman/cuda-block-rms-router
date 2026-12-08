"""One-command synthetic throughput & selective routing benchmark.

Usage::

    python -m cuda_block_rms_router.benchmark
    python -m cuda_block_rms_router.benchmark --frames 80 --height 256 --width 256 --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import random
import time
from typing import Any

from .metrics import DEFAULT_BLOCK_SIZE, DEFAULT_GUARD_RMS
from .router import NullStreamBackend, SingleStreamFallbackRouter

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - pure stdlib fallback exercised on minimal CI
    np = None  # type: ignore[assignment]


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


def _build_synthetic_pair(
    *,
    height: int,
    width: int,
    block_size: int,
    anomaly: bool,
    rng: random.Random,
    use_numpy: bool,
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

    if use_numpy and np is not None:
        np_rng = np.random.default_rng(rng.randrange(1 << 30))
        base = np_rng.uniform(0.10, 0.55, size=(1, 3, height, width)).astype(np.float32)
        noise = np_rng.normal(0.0, 0.010, size=(1, 3, height, width)).astype(np.float32)
        primary = np.clip(base + noise, 0.0, 1.0)
        fallback = base.copy()
        if anomaly:
            # Align patch cleanly inside the first block so tile RMS ~ 0.20+
            primary[:, :, :ph, :pw] = np.clip(fallback[:, :, :ph, :pw] + 0.40, 0.0, 1.0)
        return primary, fallback

    # Pure Python compact representation (no external deps required)
    base_val = rng.uniform(0.15, 0.50)
    primary_frame = [
        [[base_val + rng.uniform(-0.01, 0.01) for _ in range(width)] for _ in range(height)]
        for _ in range(3)
    ]
    fallback_frame = [
        [[base_val for _ in range(width)] for _ in range(height)]
        for _ in range(3)
    ]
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
    force_pure_python: bool = False,
) -> BenchmarkSummary:
    """Run synthetic multi-threaded routing benchmark and return metrics."""
    use_numpy = (np is not None) and (not force_pure_python)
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
            use_numpy=use_numpy,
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
        backend="numpy" if use_numpy else "stdlib",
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
        description="Synthetic benchmark for 64x64 block-RMS disagreement routing."
    )
    parser.add_argument("--frames", type=int, default=60, help="Number of frames to evaluate (default: 60)")
    parser.add_argument("--height", type=int, default=128, help="Synthetic frame height (default: 128)")
    parser.add_argument("--width", type=int, default=128, help="Synthetic frame width (default: 128)")
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE, help="Spatial RMS tile size")
    parser.add_argument("--guard-rms", type=float, default=DEFAULT_GUARD_RMS, help="Fallback RMS threshold")
    parser.add_argument("--anomaly-rate", type=float, default=0.10, help="Fraction of frames with localized artifacts")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent caller threads")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--pure-python", action="store_true", help="Force pure-stdlib path even if NumPy is installed")
    args = parser.parse_args(argv)

    # Keep pure-stdlib default dimensions snappy if NumPy is absent and user didn't override
    h, w = args.height, args.width
    if (np is None or args.pure_python) and argv is None and h == 128 and w == 128:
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
        force_pure_python=args.pure_python,
    )

    print("cuda-block-rms-router benchmark")
    print("-" * 44)
    print(f"Backend            : {summary.backend}")
    print(f"Resolution / Block : {summary.width}x{summary.height} (block={summary.block_size}, guard_rms={summary.guard_rms:.2f})")
    print(f"Frames / Workers   : {summary.frames} frames across {summary.workers} threads")
    print(f"Injected Anomalies : {summary.injected_anomalies} / {summary.frames}")
    print(f"Routed to Fallback : {summary.routed_to_fallback} / {summary.frames} ({summary.fallback_rate * 100:.1f}%)")
    print(f"Max / Mean RMS     : {summary.max_rms_seen:.4f} / {summary.mean_rms:.4f}")
    print(f"Throughput         : {summary.frames_per_second:.1f} frames/s ({summary.elapsed_seconds * 1000:.1f} ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
