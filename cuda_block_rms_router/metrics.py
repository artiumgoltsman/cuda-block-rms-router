"""Spatial 64x64 block-RMS disagreement metric for hybrid GPU frame interpolation.

Computes the per-frame maximum ``block_size x block_size`` root-mean-square
delta across RGB (or arbitrary ``C``) channels for 4D ``(N, C, H, W)`` batches.

Backends are resolved automatically without requiring CUDA or third-party
libraries:
- ``torch.Tensor`` -> ``torch.nn.functional.avg_pool2d(..., ceil_mode=True)``
- ``numpy.ndarray`` -> vectorized NumPy block reduction
- pure Python nested sequences -> zero-dependency ``math.sqrt`` fallback

All three backends implement identical ``ceil_mode=True`` boundary semantics:
partial edge blocks (e.g. the trailing 56 rows of 1080p under 64x64 tiling)
average strictly over valid in-bounds pixels rather than zero-padded area.
"""

from __future__ import annotations

from collections.abc import Sequence
import importlib
import math
from typing import Any

DEFAULT_BLOCK_SIZE: int = 64
DEFAULT_GUARD_RMS: float = 0.10


def _is_torch_tensor(obj: Any) -> bool:
    cls = type(obj)
    return cls.__module__.startswith("torch") and hasattr(obj, "ndim") and hasattr(obj, "detach")


def _is_numpy_array(obj: Any) -> bool:
    cls = type(obj)
    return cls.__module__ == "numpy" and cls.__name__ == "ndarray"


def _validate_block_size(block_size: int) -> None:
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ValueError(f"block_size must be a positive integer, got {block_size!r}")


def _block_rms_torch(primary: Any, fallback: Any, block_size: int) -> Any:
    torch = importlib.import_module("torch")
    functional = importlib.import_module("torch.nn.functional")

    if primary.ndim != 4 or fallback.ndim != 4:
        raise ValueError(
            "Expected 4D (N, C, H, W) tensors, "
            f"got shapes {tuple(primary.shape)} and {tuple(fallback.shape)}"
        )
    if tuple(primary.shape) != tuple(fallback.shape):
        raise ValueError(
            f"Frame batch shapes must match, got {tuple(primary.shape)} vs {tuple(fallback.shape)}"
        )
    if any(dim <= 0 for dim in primary.shape):
        raise ValueError(f"Frame dimensions must be non-empty, got {tuple(primary.shape)}")

    with torch.no_grad():
        p = primary if primary.dtype == torch.float32 else primary.to(dtype=torch.float32)
        f = fallback if fallback.dtype == torch.float32 else fallback.to(dtype=torch.float32)
        diff_sq_mean = ((p - f) ** 2).mean(dim=1, keepdim=True)
        # Clamp kernel to spatial dims so small frames (H or W < block_size) pool cleanly.
        h, w = int(primary.shape[2]), int(primary.shape[3])
        kh = min(block_size, h)
        kw = min(block_size, w)
        pooled = functional.avg_pool2d(
            diff_sq_mean,
            kernel_size=(kh, kw),
            stride=(kh, kw),
            ceil_mode=True,
        )
        return pooled.amax(dim=(1, 2, 3)).sqrt()


def _block_rms_numpy(primary: Any, fallback: Any, block_size: int) -> Any:
    np = importlib.import_module("numpy")

    a = np.asarray(primary, dtype=np.float64)
    b = np.asarray(fallback, dtype=np.float64)
    if a.ndim != 4 or b.ndim != 4:
        raise ValueError(f"Expected 4D (N, C, H, W) arrays, got shapes {a.shape} and {b.shape}")
    if a.shape != b.shape:
        raise ValueError(f"Frame batch shapes must match, got {a.shape} vs {b.shape}")
    if any(dim <= 0 for dim in a.shape):
        raise ValueError(f"Frame dimensions must be non-empty, got {a.shape}")

    mse_hw = np.mean((a - b) ** 2, axis=1)
    n, h, w = mse_hw.shape
    max_block_mse = np.zeros(n, dtype=np.float64)

    for r0 in range(0, h, block_size):
        r1 = min(r0 + block_size, h)
        for c0 in range(0, w, block_size):
            c1 = min(c0 + block_size, w)
            tile_mean = mse_hw[:, r0:r1, c0:c1].mean(axis=(1, 2))
            np.maximum(max_block_mse, tile_mean, out=max_block_mse)

    return np.sqrt(max_block_mse)


def _infer_python_shape(batch: Sequence[Any]) -> tuple[int, int, int, int]:
    if not isinstance(batch, (list, tuple)) or len(batch) == 0:
        raise ValueError("Expected non-empty 4D (N, C, H, W) sequence")
    n = len(batch)
    first_frame = batch[0]
    if not isinstance(first_frame, (list, tuple)) or len(first_frame) == 0:
        raise ValueError("Expected non-empty 4D (N, C, H, W) sequence")
    c = len(first_frame)
    first_chan = first_frame[0]
    if not isinstance(first_chan, (list, tuple)) or len(first_chan) == 0:
        raise ValueError("Expected non-empty 4D (N, C, H, W) sequence")
    h = len(first_chan)
    first_row = first_chan[0]
    if not isinstance(first_row, (list, tuple)) or len(first_row) == 0:
        raise ValueError("Expected non-empty 4D (N, C, H, W) sequence")
    w = len(first_row)

    for frame in batch:
        if not isinstance(frame, (list, tuple)) or len(frame) != c:
            raise ValueError("Ragged channel dimension in 4D sequence")
        for chan in frame:
            if not isinstance(chan, (list, tuple)) or len(chan) != h:
                raise ValueError("Ragged height dimension in 4D sequence")
            for row in chan:
                if not isinstance(row, (list, tuple)) or len(row) != w:
                    raise ValueError("Ragged width dimension in 4D sequence")
    return n, c, h, w


def _block_rms_python(
    primary: Sequence[Any],
    fallback: Sequence[Any],
    block_size: int,
) -> list[float]:
    shape_a = _infer_python_shape(primary)
    shape_b = _infer_python_shape(fallback)
    if shape_a != shape_b:
        raise ValueError(f"Frame batch shapes must match, got {shape_a} vs {shape_b}")

    n, c, h, w = shape_a
    results: list[float] = []

    for i in range(n):
        frame_a = primary[i]
        frame_b = fallback[i]
        mse_grid = [
            [
                sum(
                    (float(frame_a[ch][r][col]) - float(frame_b[ch][r][col])) ** 2
                    for ch in range(c)
                )
                / c
                for col in range(w)
            ]
            for r in range(h)
        ]

        max_tile_mse = 0.0
        has_nan = False
        for r0 in range(0, h, block_size):
            r1 = min(r0 + block_size, h)
            for c0 in range(0, w, block_size):
                c1 = min(c0 + block_size, w)
                tile_sum = 0.0
                for r in range(r0, r1):
                    row_vals = mse_grid[r]
                    for col in range(c0, c1):
                        tile_sum += row_vals[col]
                tile_area = (r1 - r0) * (c1 - c0)
                tile_mse = tile_sum / tile_area
                if math.isnan(tile_mse):
                    max_tile_mse = tile_mse
                    has_nan = True
                    break
                if tile_mse > max_tile_mse:
                    max_tile_mse = tile_mse
            if has_nan:
                break
        results.append(math.sqrt(max_tile_mse))

    return results


def block_rms_disagreement(
    primary: Any,
    fallback: Any,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> Any:
    """Return ``(N,)`` max ``block_size x block_size`` RMS delta between ``(N, C, H, W)`` batches.

    Parameters
    ----------
    primary:
        Primary interpolator output batch of shape ``(N, C, H, W)`` normalized to ``[0, 1]``.
    fallback:
        Fallback interpolator output batch with identical shape.
    block_size:
        Spatial tile edge length in pixels (default ``64``).

    Returns
    -------
    torch.Tensor | numpy.ndarray | list[float]
        1D container of length ``N`` holding the maximum tile RMS per frame.
    """
    _validate_block_size(block_size)

    if _is_torch_tensor(primary) and _is_torch_tensor(fallback):
        return _block_rms_torch(primary, fallback, block_size)

    if _is_numpy_array(primary) and _is_numpy_array(fallback):
        return _block_rms_numpy(primary, fallback, block_size)

    if _is_torch_tensor(primary) or _is_torch_tensor(fallback):
        raise TypeError("primary and fallback must both be torch.Tensor when using PyTorch inputs")

    if _is_numpy_array(primary) or _is_numpy_array(fallback):
        return _block_rms_numpy(primary, fallback, block_size)

    return _block_rms_python(primary, fallback, block_size)
