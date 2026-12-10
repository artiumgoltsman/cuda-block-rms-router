"""Unit tests for cuda_block_rms_router."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import importlib
import importlib.util
import math
import os
import threading
import time
from types import SimpleNamespace
from typing import Any
import unittest

from cuda_block_rms_router import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_GUARD_RMS,
    NullStreamBackend,
    SingleStreamFallbackRouter,
    TorchCudaStreamBackend,
    block_rms_disagreement,
    resolve_stream_backend,
)
from cuda_block_rms_router.benchmark import main as benchmark_main
from cuda_block_rms_router.benchmark import run_benchmark

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None
REQUIRE_TORCH = os.environ.get("REQUIRE_TORCH_TESTS") == "1"


def _make_py_batch(
    n: int,
    c: int,
    h: int,
    w: int,
    value: float = 0.0,
) -> list[list[list[list[float]]]]:
    return [[[[value for _ in range(w)] for _ in range(h)] for _ in range(c)] for _ in range(n)]


class RecordingStream:
    """Mock CUDA stream recording exact wait_stream / synchronize events."""

    def __init__(self, name: str, log: list[str], log_lock: threading.Lock) -> None:
        self.name = name
        self._log = log
        self._log_lock = log_lock

    def wait_stream(self, stream: Any) -> None:
        other = getattr(stream, "name", str(stream))
        with self._log_lock:
            self._log.append(f"{self.name}.wait_stream({other})")

    def synchronize(self) -> None:
        with self._log_lock:
            self._log.append(f"{self.name}.synchronize()")


class RecordingLock:
    """Mock lock wrapping threading.Lock and recording acquire/release order."""

    def __init__(self, log: list[str], log_lock: threading.Lock) -> None:
        self._inner = threading.Lock()
        self._log = log
        self._log_lock = log_lock

    def __enter__(self) -> RecordingLock:
        self._inner.acquire()
        with self._log_lock:
            self._log.append("lock.acquire")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        with self._log_lock:
            self._log.append("lock.release")
        self._inner.release()


class RecordingStreamBackend:
    """Deterministic mock StreamBackend that assigns distinct streams per thread."""

    def __init__(self, log: list[str], log_lock: threading.Lock) -> None:
        self._log = log
        self._log_lock = log_lock
        self._created = 0
        self._thread_streams: dict[int, RecordingStream] = {}
        self.active_stream_name: str | None = None

    def current_stream(self) -> RecordingStream:
        tid = threading.get_ident()
        with self._log_lock:
            stream = self._thread_streams.get(tid)
            if stream is None:
                stream = RecordingStream(
                    f"caller-{len(self._thread_streams)}",
                    self._log,
                    self._log_lock,
                )
                self._thread_streams[tid] = stream
            self._log.append(f"backend.current_stream()->{stream.name}")
            return stream

    def create_stream(self) -> RecordingStream:
        with self._log_lock:
            name = f"dedicated-{self._created}"
            self._created += 1
            self._log.append(f"backend.create_stream()->{name}")
        return RecordingStream(name, self._log, self._log_lock)

    @contextmanager
    def stream_context(self, stream: Any):
        prev = self.active_stream_name
        with self._log_lock:
            self._log.append(f"stream_context.enter({stream.name})")
        self.active_stream_name = stream.name
        try:
            yield stream
        finally:
            self.active_stream_name = prev
            with self._log_lock:
                self._log.append(f"stream_context.exit({stream.name})")


class TrackedCudaInput(list):
    """List subclass emulating a CUDA tensor exposing ``is_cuda`` and ``record_stream``."""

    is_cuda = True

    def __init__(self, data: Any, log: list[str], label: str) -> None:
        super().__init__(data)
        self._log = log
        self._label = label

    def record_stream(self, stream: Any) -> None:
        self._log.append(f"{self._label}.record_stream({getattr(stream, 'name', stream)})")


class BlockRmsDisagreementTests(unittest.TestCase):
    def test_zero_disagreement_fast_path(self) -> None:
        x = _make_py_batch(2, 3, 16, 16, 0.42)
        y = _make_py_batch(2, 3, 16, 16, 0.42)
        rms = block_rms_disagreement(x, y, block_size=8)
        self.assertEqual(rms, [0.0, 0.0])

    def test_uniform_delta_exact_rms(self) -> None:
        x = _make_py_batch(1, 3, 16, 16, 0.25)
        y = _make_py_batch(1, 3, 16, 16, 0.50)
        rms = block_rms_disagreement(x, y, block_size=8)
        self.assertAlmostEqual(rms[0], 0.25, places=6)

    def test_odd_non_divisible_edge_block_ceil_mode(self) -> None:
        # 70x70 with block_size=64 -> bottom-right edge tile is 6x6.
        # Under ceil_mode=True, averaging only valid in-bounds pixels gives RMS == 0.50.
        x = _make_py_batch(1, 3, 70, 70, 0.0)
        y = _make_py_batch(1, 3, 70, 70, 0.0)
        for ch in range(3):
            for r in range(64, 70):
                for c in range(64, 70):
                    x[0][ch][r][c] = 0.50
        rms = block_rms_disagreement(x, y, block_size=64)
        self.assertAlmostEqual(rms[0], 0.50, places=6)

    def test_frame_smaller_than_block_size(self) -> None:
        x = _make_py_batch(1, 3, 7, 11, 0.1)
        y = _make_py_batch(1, 3, 7, 11, 0.1)
        x[0][0][3][5] = 0.7
        expected = math.sqrt((0.36 / 3.0) / (7 * 11))
        rms = block_rms_disagreement(x, y, block_size=64)
        self.assertAlmostEqual(rms[0], expected, places=6)

    def test_single_pixel_frame(self) -> None:
        x = [[[[0.0]], [[0.3]], [[0.4]]]]
        y = [[[[0.0]], [[0.0]], [[0.0]]]]
        expected = math.sqrt(0.25 / 3.0)
        rms = block_rms_disagreement(x, y, block_size=64)
        self.assertAlmostEqual(rms[0], expected, places=6)

    def test_multi_batch_independent_scores(self) -> None:
        x = _make_py_batch(3, 3, 8, 8, 0.0)
        y = _make_py_batch(3, 3, 8, 8, 0.0)
        for ch in range(3):
            for r in range(8):
                for c in range(8):
                    x[1][ch][r][c] = 0.08
            for r in range(4):
                for c in range(4):
                    x[2][ch][r][c] = 0.20
        rms = block_rms_disagreement(x, y, block_size=4)
        self.assertAlmostEqual(rms[0], 0.0, places=6)
        self.assertAlmostEqual(rms[1], 0.08, places=6)
        self.assertAlmostEqual(rms[2], 0.20, places=6)

    def test_validation_errors(self) -> None:
        x = _make_py_batch(1, 3, 8, 8, 0.0)
        y_bad = _make_py_batch(1, 3, 8, 9, 0.0)
        with self.assertRaises(ValueError):
            block_rms_disagreement(x, y_bad, block_size=4)
        with self.assertRaises(ValueError):
            block_rms_disagreement(x, x, block_size=0)
        with self.assertRaises(ValueError):
            block_rms_disagreement(x, x, block_size=-8)
        with self.assertRaises(ValueError):
            block_rms_disagreement(x, x, block_size=True)

    @unittest.skipUnless(HAS_NUMPY or REQUIRE_TORCH, "numpy not installed")
    def test_numpy_matches_pure_python_on_odd_dimensions(self) -> None:
        np = importlib.import_module("numpy")

        rng = np.random.default_rng(7)
        a_np = rng.uniform(0.0, 1.0, size=(2, 3, 19, 27)).astype(np.float64)
        b_np = rng.uniform(0.0, 1.0, size=(2, 3, 19, 27)).astype(np.float64)
        rms_np = block_rms_disagreement(a_np, b_np, block_size=8)
        rms_py = block_rms_disagreement(a_np.tolist(), b_np.tolist(), block_size=8)
        for v_np, v_py in zip(rms_np.tolist(), rms_py, strict=True):
            self.assertAlmostEqual(v_np, v_py, places=6)

    @unittest.skipUnless((HAS_TORCH and HAS_NUMPY) or REQUIRE_TORCH, "torch/numpy not installed")
    def test_torch_matches_numpy_on_odd_1080p_remainder_and_small_dims(self) -> None:
        np = importlib.import_module("numpy")
        torch = importlib.import_module("torch")

        rng = np.random.default_rng(123)
        shapes = [
            ((2, 3, 70, 70), 64),
            ((2, 3, 17, 23), 64),
            ((1, 3, 120, 136), 64),  # 120 = 64 + 56 (1080p vertical remainder semantics)
            ((3, 3, 64, 128), 32),
        ]
        for shape, bsize in shapes:
            a_np = rng.uniform(0.0, 1.0, size=shape).astype(np.float32)
            b_np = rng.uniform(0.0, 1.0, size=shape).astype(np.float32)
            rms_np = block_rms_disagreement(a_np, b_np, block_size=bsize)
            rms_t = block_rms_disagreement(
                torch.from_numpy(a_np),
                torch.from_numpy(b_np),
                block_size=bsize,
            )
            for v_np, v_t in zip(rms_np.tolist(), rms_t.tolist(), strict=True):
                self.assertAlmostEqual(v_np, v_t, places=5)


class SingleStreamFallbackRouterTests(unittest.TestCase):
    def test_exact_cuda_stream_handoff_and_record_stream_order(self) -> None:
        log: list[str] = []
        log_lock = threading.Lock()
        backend = RecordingStreamBackend(log, log_lock)
        lock = RecordingLock(log, log_lock)

        def primary(a: Any, b: Any, t: float) -> Any:
            with log_lock:
                log.append("primary.run")
            return TrackedCudaInput(a, log, "primary_out")

        def fallback(a: Any, b: Any, t: float) -> Any:
            with log_lock:
                log.append(f"fallback.run(active={backend.active_stream_name})")
            return b

        router = SingleStreamFallbackRouter(
            primary=primary,
            fallback=fallback,
            block_size=8,
            guard_rms=DEFAULT_GUARD_RMS,
            stream_backend=backend,
            lock=lock,
        )
        frame_a = TrackedCudaInput(_make_py_batch(1, 3, 8, 8, 0.2), log, "frame_a")
        frame_b = TrackedCudaInput(_make_py_batch(1, 3, 8, 8, 0.2), log, "frame_b")
        t_cuda = TrackedCudaInput([0.5], log, "t_tensor")
        result = router.route(frame_a, frame_b, t_cuda)

        self.assertEqual(result.fallback_mask, [False])
        self.assertEqual(
            log,
            [
                "backend.create_stream()->dedicated-0",
                "primary.run",
                "lock.acquire",
                "backend.current_stream()->caller-0",
                "dedicated-0.wait_stream(caller-0)",
                "frame_a.record_stream(dedicated-0)",
                "frame_b.record_stream(dedicated-0)",
                "t_tensor.record_stream(dedicated-0)",
                "primary_out.record_stream(dedicated-0)",
                "stream_context.enter(dedicated-0)",
                "fallback.run(active=dedicated-0)",
                "stream_context.exit(dedicated-0)",
                "dedicated-0.synchronize()",
                "lock.release",
            ],
        )

    def test_torch_cuda_stream_backend_and_resolver_with_mock_torch(self) -> None:
        log: list[str] = []
        log_lock = threading.Lock()
        backend_events = RecordingStreamBackend(log, log_lock)

        fake_cuda_off = SimpleNamespace(is_available=lambda: False)
        fake_torch_off = SimpleNamespace(cuda=fake_cuda_off)
        with self.assertRaises(RuntimeError):
            TorchCudaStreamBackend(torch_module=fake_torch_off)
        self.assertIsInstance(
            resolve_stream_backend(prefer_cuda=True, torch_module=fake_torch_off),
            NullStreamBackend,
        )

        fake_cuda_on = SimpleNamespace(
            is_available=lambda: True,
            current_stream=lambda device=None: backend_events.current_stream(),
            Stream=lambda device=None: backend_events.create_stream(),
            stream=lambda s: backend_events.stream_context(s),
        )
        fake_torch_on = SimpleNamespace(cuda=fake_cuda_on)
        resolved = resolve_stream_backend(prefer_cuda=True, torch_module=fake_torch_on)
        self.assertIsInstance(resolved, TorchCudaStreamBackend)

        router = SingleStreamFallbackRouter(
            primary=lambda a, b, t: a,
            fallback=lambda a, b, t: b,
            block_size=8,
            guard_rms=DEFAULT_GUARD_RMS,
            stream_backend=resolved,
        )
        batch = _make_py_batch(1, 3, 8, 8, 0.25)
        out = router.route(batch, batch, 0.5)
        self.assertEqual(out.fallback_mask, [False])
        self.assertIn("dedicated-0.wait_stream(caller-0)", log)
        self.assertIn("stream_context.enter(dedicated-0)", log)
        self.assertIn("dedicated-0.synchronize()", log)

    def test_single_rms_host_sync_per_route_call(self) -> None:
        from unittest.mock import patch

        from cuda_block_rms_router import router as router_mod

        calls = 0
        orig_extract = router_mod._extract_rms_values

        def counting_extract(rms: Any) -> list[float]:
            nonlocal calls
            calls += 1
            return orig_extract(rms)

        router = SingleStreamFallbackRouter(
            primary=lambda a, b, t: a,
            fallback=lambda a, b, t: b,
            block_size=8,
            guard_rms=DEFAULT_GUARD_RMS,
            stream_backend=NullStreamBackend(),
        )
        a = _make_py_batch(2, 3, 8, 8, 0.1)
        b = _make_py_batch(2, 3, 8, 8, 0.3)

        with patch.object(router_mod, "_extract_rms_values", side_effect=counting_extract):
            res = router.route(a, b, 0.5)

        self.assertEqual(res.fallback_mask, [True, True])
        self.assertEqual(calls, 1, "RMS values must only be transferred to host once per batch")

    def test_threshold_boundary_strict_greater_than(self) -> None:
        primary_eq = _make_py_batch(1, 3, 8, 8, 0.0)
        fallback_eq = _make_py_batch(1, 3, 8, 8, 0.125)

        primary_over = _make_py_batch(1, 3, 8, 8, 0.0)
        fallback_over = _make_py_batch(1, 3, 8, 8, 0.1255)

        router = SingleStreamFallbackRouter(
            primary=lambda a, b, t: a,
            fallback=lambda a, b, t: b,
            block_size=8,
            guard_rms=0.125,
            stream_backend=NullStreamBackend(),
        )

        res_eq = router.route(primary_eq, fallback_eq, 0.5)
        self.assertEqual(res_eq.fallback_mask, [False])
        self.assertEqual(res_eq.output[0][0][0][0], 0.0)

        res_over = router.route(primary_over, fallback_over, 0.5)
        self.assertEqual(res_over.fallback_mask, [True])
        self.assertAlmostEqual(res_over.output[0][0][0][0], 0.1255, places=6)

        stats = router.stats()
        self.assertEqual(stats.total_frames, 2)
        self.assertEqual(stats.fallback_frames, 1)
        self.assertEqual(stats.calls, 2)
        self.assertAlmostEqual(stats.fallback_rate, 0.5, places=6)

    def test_supports_between_method_objects_and_per_frame_batch_selection(self) -> None:
        class PrimaryStub:
            def between(self, a: Any, b: Any, t: float) -> Any:
                return a

        class FallbackStub:
            def between(self, a: Any, b: Any, t: float) -> Any:
                return b

        p_batch = _make_py_batch(2, 3, 8, 8, 0.1)
        f_batch = _make_py_batch(2, 3, 8, 8, 0.1)
        for ch in range(3):
            for r in range(8):
                for c in range(8):
                    f_batch[1][ch][r][c] = 0.35

        router = SingleStreamFallbackRouter(
            primary=PrimaryStub(),
            fallback=FallbackStub(),
            block_size=4,
            guard_rms=0.10,
            stream_backend=NullStreamBackend(),
        )
        selected = router.between(p_batch, f_batch, 0.5)
        self.assertAlmostEqual(selected[0][0][0][0], 0.1, places=6)
        self.assertAlmostEqual(selected[1][0][0][0], 0.35, places=6)
        self.assertEqual(router.stats().fallback_frames, 1)
        self.assertEqual(router.stats().total_frames, 2)

        router.reset_stats()
        self.assertEqual(router.stats().total_frames, 0)
        self.assertEqual(router.stats().fallback_rate, 0.0)

    def test_thread_safety_single_stream_mutual_exclusion(self) -> None:
        log: list[str] = []
        log_lock = threading.Lock()
        backend = RecordingStreamBackend(log, log_lock)

        active_fallback = 0
        max_concurrent_fallback = 0
        counter_lock = threading.Lock()

        def primary(a: Any, b: Any, t: float) -> Any:
            return a

        def fallback(a: Any, b: Any, t: float) -> Any:
            nonlocal active_fallback, max_concurrent_fallback
            with counter_lock:
                active_fallback += 1
                if active_fallback > max_concurrent_fallback:
                    max_concurrent_fallback = active_fallback
            time.sleep(0.002)
            with counter_lock:
                active_fallback -= 1
            return b

        router = SingleStreamFallbackRouter(
            primary=primary,
            fallback=fallback,
            block_size=8,
            guard_rms=0.10,
            stream_backend=backend,
        )

        clean_a = _make_py_batch(1, 3, 8, 8, 0.2)
        clean_b = _make_py_batch(1, 3, 8, 8, 0.21)
        anom_a = _make_py_batch(1, 3, 8, 8, 0.2)
        anom_b = _make_py_batch(1, 3, 8, 8, 0.5)

        total_jobs = 32
        expected_fallbacks = 8

        def worker(idx: int) -> bool:
            if idx < expected_fallbacks:
                return router.route(anom_a, anom_b, 0.5).fallback_mask[0]
            return router.route(clean_a, clean_b, 0.5).fallback_mask[0]

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(worker, range(total_jobs)))

        self.assertEqual(max_concurrent_fallback, 1, "Fallback stream must never run concurrently")
        self.assertEqual(sum(1 for r in results if r), expected_fallbacks)
        stats = router.stats()
        self.assertEqual(stats.total_frames, total_jobs)
        self.assertEqual(stats.fallback_frames, expected_fallbacks)
        self.assertEqual(stats.calls, total_jobs)
        create_events = [entry for entry in log if entry.startswith("backend.create_stream()")]
        self.assertEqual(len(create_events), 1)

    @unittest.skipUnless(HAS_TORCH or REQUIRE_TORCH, "torch not installed")
    def test_torch_batch_routing_runs_selection_inside_dedicated_stream(self) -> None:
        torch = importlib.import_module("torch")

        log: list[str] = []
        log_lock = threading.Lock()
        backend = RecordingStreamBackend(log, log_lock)

        primary = torch.zeros(2, 3, 16, 16)
        fallback = torch.zeros(2, 3, 16, 16)
        fallback[1] = 0.25

        router = SingleStreamFallbackRouter(
            primary=lambda a, b, t: a,
            fallback=lambda a, b, t: b,
            block_size=DEFAULT_BLOCK_SIZE,
            guard_rms=DEFAULT_GUARD_RMS,
            stream_backend=backend,
        )
        res = router.route(primary, fallback, 0.5)
        self.assertEqual(res.fallback_mask, [False, True])
        self.assertAlmostEqual(float(res.output[0].mean().item()), 0.0, places=6)
        self.assertAlmostEqual(float(res.output[1].mean().item()), 0.25, places=6)
        self.assertEqual(res.output.requires_grad, False)
        self.assertIn("stream_context.enter(dedicated-0)", log)
        self.assertIn("dedicated-0.synchronize()", log)

    def test_nan_and_inf_fail_closed_stdlib_and_raise_when_both_non_finite(self) -> None:
        # Primary NaN/Inf -> routed to finite fallback (never fail-open!)
        for bad_val in (float("nan"), float("inf")):
            primary = _make_py_batch(2, 3, 8, 8, 0.2)
            fallback = _make_py_batch(2, 3, 8, 8, 0.2)
            primary[1][0][3][3] = bad_val
            fallback[1] = _make_py_batch(1, 3, 8, 8, 0.45)[0]

            router = SingleStreamFallbackRouter(
                primary=lambda a, b, t: a,
                fallback=lambda a, b, t: b,
                block_size=4,
                guard_rms=0.10,
                stream_backend=NullStreamBackend(),
            )
            res = router.route(primary, fallback, 0.5)
            self.assertEqual(res.fallback_mask, [False, True])
            self.assertAlmostEqual(res.output[0][0][0][0], 0.2, places=6)
            self.assertAlmostEqual(res.output[1][0][3][3], 0.45, places=6)
            self.assertTrue(math.isfinite(router.stats().mean_rms))

        # Both primary and fallback non-finite -> explicit ValueError
        p_nan = _make_py_batch(1, 3, 8, 8, 0.2)
        f_nan = _make_py_batch(1, 3, 8, 8, 0.2)
        p_nan[0][0][0][0] = float("nan")
        f_nan[0][0][0][0] = float("inf")
        router_err = SingleStreamFallbackRouter(
            primary=lambda a, b, t: a,
            fallback=lambda a, b, t: b,
            block_size=4,
            guard_rms=0.10,
            stream_backend=NullStreamBackend(),
        )
        with self.assertRaises(ValueError):
            router_err.route(p_nan, f_nan, 0.5)

    @unittest.skipUnless(HAS_NUMPY or REQUIRE_TORCH, "numpy not installed")
    def test_nan_and_inf_fail_closed_numpy(self) -> None:
        np = importlib.import_module("numpy")

        primary = np.full((2, 3, 8, 8), 0.2, dtype=np.float32)
        fallback = np.full((2, 3, 8, 8), 0.2, dtype=np.float32)
        primary[1, 0, 2, 2] = np.nan
        fallback[1] = 0.4

        router = SingleStreamFallbackRouter(
            primary=lambda a, b, t: a,
            fallback=lambda a, b, t: b,
            block_size=4,
            guard_rms=0.10,
            stream_backend=NullStreamBackend(),
        )
        res = router.route(primary, fallback, 0.5)
        self.assertEqual(res.fallback_mask, [False, True])
        self.assertTrue(bool(np.all(np.isfinite(res.output))))
        self.assertAlmostEqual(float(res.output[1, 0, 2, 2]), 0.4, places=5)

        fallback_bad = fallback.copy()
        fallback_bad[1, 0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            router.route(primary, fallback_bad, 0.5)

    @unittest.skipUnless(HAS_TORCH or REQUIRE_TORCH, "torch not installed")
    def test_torch_nan_inf_fail_closed_no_grad_nn_module_and_float16(self) -> None:
        torch = importlib.import_module("torch")

        # 1. Real nn.Module fallback executes inside torch.no_grad() -> out.grad_fn is None
        class FallbackNet(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 3, kernel_size=1)
                with torch.no_grad():
                    self.conv.weight.fill_(0.0)
                    self.conv.bias.fill_(0.5)

            def between(self, a: Any, b: Any, t: Any) -> Any:
                return self.conv(b)

        fb_net = FallbackNet()
        a_grad = torch.zeros((1, 3, 16, 16), dtype=torch.float32, requires_grad=True)
        b_grad = torch.zeros((1, 3, 16, 16), dtype=torch.float32, requires_grad=True)
        router_ng = SingleStreamFallbackRouter(
            primary=lambda a, b, t: a.detach(),
            fallback=fb_net,
            block_size=8,
            guard_rms=0.10,
            stream_backend=NullStreamBackend(),
        )
        res_ng = router_ng.route(a_grad, b_grad, 0.5)
        self.assertEqual(res_ng.fallback_mask, [True])
        self.assertIsNone(res_ng.output.grad_fn)
        self.assertFalse(res_ng.output.requires_grad)

        # 2. NaN / Inf in primary routes fail-closed to finite fallback; both non-finite raises
        p_nan = torch.full((2, 3, 8, 8), 0.2, dtype=torch.float32)
        f_ok = torch.full((2, 3, 8, 8), 0.2, dtype=torch.float32)
        p_nan[1, 0, 1, 1] = float("nan")
        f_ok[1] = 0.6
        router_t = SingleStreamFallbackRouter(
            primary=lambda a, b, t: a,
            fallback=lambda a, b, t: b,
            block_size=4,
            guard_rms=0.10,
            stream_backend=NullStreamBackend(),
        )
        res_nan = router_t.route(p_nan, f_ok, 0.5)
        self.assertEqual(res_nan.fallback_mask, [False, True])
        self.assertTrue(bool(torch.isfinite(res_nan.output).all().item()))
        self.assertAlmostEqual(float(res_nan.output[1, 0, 1, 1].item()), 0.6, places=5)

        f_inf = f_ok.clone()
        f_inf[1, 0, 1, 1] = float("inf")
        with self.assertRaises(ValueError):
            router_t.route(p_nan, f_inf, 0.5)

        from unittest.mock import patch

        from cuda_block_rms_router import router as router_mod

        # 3. float16 batch routing preserves fp16 output & performs zero extra finite-check syncs
        p_fp16 = torch.full((2, 3, 16, 16), 0.2, dtype=torch.float16)
        f_fp16 = torch.full((2, 3, 16, 16), 0.2, dtype=torch.float16)
        f_fp16[1] = torch.tensor(0.5, dtype=torch.float16)
        with patch.object(
            router_mod,
            "_assert_all_finite",
            side_effect=AssertionError("finite fast-path must not trigger extra host sync"),
        ):
            res_fp16 = router_t.route(p_fp16, f_fp16, 0.5)
        self.assertEqual(res_fp16.output.dtype, torch.float16)
        self.assertEqual(res_fp16.fallback_mask, [False, True])
        self.assertAlmostEqual(float(res_fp16.output[1].mean().item()), 0.5, places=3)

    def test_benchmark_runs_cleanly_pure_python(self) -> None:
        summary = run_benchmark(
            frames=12,
            height=16,
            width=16,
            block_size=8,
            guard_rms=0.10,
            anomaly_rate=0.25,
            workers=2,
            seed=9,
            force_pure_python=True,
        )
        self.assertEqual(summary.backend, "stdlib")
        self.assertEqual(summary.frames, 12)
        self.assertEqual(summary.routed_to_fallback, summary.injected_anomalies)
        self.assertGreater(summary.frames_per_second, 0.0)
        rc = benchmark_main(["--frames", "8", "--height", "16", "--width", "16", "--pure-python"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
