# cuda-block-rms-router

**64x64 block-RMS disagreement quality gate and single-stream CUDA allocator pinning for hybrid GPU frame interpolation.**

[![CI](https://github.com/artiumgoltsman/cuda-block-rms-router/actions/workflows/ci.yml/badge.svg)](https://github.com/artiumgoltsman/cuda-block-rms-router/actions/workflows/ci.yml)
[![Python 3.11-3.15](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14%20%7C%203.15-blue.svg)](pyproject.toml)
[![Checked with Ruff & ty](https://img.shields.io/badge/lint%20%26%20types-ruff%20%2B%20ty-261230.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> Extracted from a production hybrid CUDA video pipeline. Interactive architecture breakdown & telemetry lab: **[artium-goltsman.pages.dev/#lab-cuda](https://artium-goltsman.pages.dev/#lab-cuda)**

---

## 1. The Problem (ADR Context)

In offline 1080p/4K neural video interpolation, **NVIDIA Maxine VFG** runs at **3.4 ms/1080p** and beats **RIFE 4.26** by **+1.20 dB PSNR** across 256 held-out frames. However, VFG exhibits catastrophic localized failures on two real-world visual classes:
- **Volumetric smoke / translucency:** `-8.8 dB` collapse
- **Thin poles / high-frequency structures during fast camera pans:** `-9.7 dB` collapse

Global frame metrics (MSE/PSNR) miss thin-pole failures because a 40-pixel-wide artifact is diluted across `1920 x 1080` pixels.

To preserve VFG sharpness across ~90% of frames while catching the ~10% localized collapses, both models run in a **dual-model quality-preservation gate** that selects RIFE's output whenever the worst `64x64` spatial block exceeds `GUARD_RMS = 0.10`.

When deploying that dual-model gate across multi-threaded worker lanes, a second failure emerged: **even behind a `threading.Lock()`, VRAM blew past 15.5 GB into 5.5 GB host RAM paging**. The root cause is **PyTorch's CUDA caching allocator**: freed memory pools are retained *per CUDA stream*, so each caller thread's stream accumulated its own private cached copy of RIFE's intermediate activations.

---

## 2. Architecture & Stream Safety

```mermaid
flowchart TD
    IN["Caller Thread (caller_stream_i)"] --> P["Primary: Maxine VFG (3.4 ms/1080p) -> primary_out"]
    P --> LK["Acquire threading.Lock"]
    LK --> WS["dedicated_stream.wait_stream(caller_stream_i)<br/>record_stream(dedicated_stream) on a, b, t, primary_out"]
    WS --> CTX["with stream_context(dedicated_stream), torch.no_grad():"]
    CTX --> FB["Fallback: RIFE 4.26 -> fallback_out"]
    FB --> RMS["max_block_rms_64x64(primary_out, fallback_out) [ceil_mode=True]"]
    RMS --> SEL["bad = (rms > 0.10) | ~isfinite(rms)<br/>torch.where(bad, fallback_out, primary_out) -> raise ValueError if non-finite"]
    SEL --> SYNC["dedicated_stream.synchronize()<br/>Single host transfer of 1D (N,) rms vector"]
    SYNC --> OUT["Release Lock -> Return selected (~10% RIFE, +1.22 dB PSNR over RIFE alone)"]
```

### Spatial Block-RMS Disagreement (`64x64`, `ceil_mode=True`)

For two `(N, C, H, W)` normalized frame batches $x, y \in [0, 1]$:

$$
\text{RMS}_{\max}(x, y) = \sqrt{\max_{b \in \mathcal{B}_{64}} \left( \frac{1}{|b|} \sum_{(r, c) \in b} \frac{1}{C} \sum_{k=1}^{C} (x_{k,r,c} - y_{k,r,c})^2 \right)}
$$

- **`ceil_mode=True` boundary semantics:** On `1080p` (`1080 = 16 x 64 + 56`), the trailing `56`-pixel strip averages strictly over its valid in-bounds pixels (`|b|`), never zero-padded area, so edge collapses keep full RMS magnitude.
- **`GUARD_RMS = 0.10` + fail-closed `NaN`/`Inf` guard:** Empirically separates benign sub-pixel optical-flow differences from localized collapse, **selecting fallback output on ~10% of frames** while holding **+1.22 dB PSNR over RIFE alone** and **0 VRAM paging**. Non-finite RMS values (`NaN`/`Inf`) always route to the fallback across Torch, NumPy, and stdlib, and if both primary and fallback outputs contain non-finite values the router raises an explicit `ValueError`.
- **Stream-safe `no_grad` execution inside the lock:** Fallback inference runs inside `torch.no_grad()` (pure-stdlib safe when PyTorch is absent) alongside `record_stream` on `(frame_a, frame_b, t, primary_out)`, block-RMS scoring, and `torch.where` selection on the **single dedicated CUDA stream** before `synchronize()`. Keeping `torch.where` on the dedicated stream prevents PyTorch's caching allocator from recycling `fallback_out`'s buffer for the next thread while `caller_stream` is still reading it.

---

## 3. Trade-offs & Scope

| Decision | Benefit | Trade-off |
| --- | --- | --- |
| **Dual-model output gating** (run both, select RIFE on `rms > 0.10`) | Preserves VFG's `+1.22 dB` PSNR sharpness on ~90% of frames while eliminating `-8.8` to `-9.7 dB` localized collapses | Pays fallback compute on every frame (designed for offline quality-critical batch pipelines where VRAM, not fallback FLOPs, is the hard ceiling) |
| **Max `64x64` block RMS** vs global MSE | Catches thin-pole & smoke collapses invisible to full-frame averages | Threshold (`0.10`) must be tuned to input normalization (`[0, 1]`) and content noise floor |
| **Single dedicated CUDA stream + lock** | Bounds PyTorch's per-stream caching allocator to 1 stream (`15.5 GB OOM` -> `0` paging) and avoids cross-stream use-after-free | Serializes fallback execution across caller threads |
| **Zero mandatory dependencies** | Pure Python + optional NumPy / PyTorch dispatch; CI tests BOTH zero-dep stdlib (`3.11`-`3.15`) and real PyTorch CPU + NumPy parity (`0 skipped`) | GPU acceleration requires PyTorch + CUDA at deployment time |

---

## 4. Quick Start (1-Command Local Run & Test)

Zero external packages are required to test or run the stdlib benchmark (NumPy and PyTorch are dispatched automatically when installed):

```bash
# Run the full unit test suite (including mock CUDA stream handoff, record_stream, and concurrency tests)
python -I -X utf8 -m unittest discover -s tests -t . -v

# Run the synthetic multi-threaded quality-gating benchmark (auto-selects torch / numpy / stdlib)
python -X utf8 -m cuda_block_rms_router.benchmark

# Or via installed console script entry point
cuda-block-rms-bench --frames 60 --backend auto
```

### Python API

```python
from cuda_block_rms_router import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_GUARD_RMS,
    SingleStreamFallbackRouter,
)

router = SingleStreamFallbackRouter(
    primary=vfg_interpolator,  # callable or object with .between(a, b, t)
    fallback=rife_interpolator,  # pinned onto 1 dedicated CUDA stream inside a lock
    block_size=DEFAULT_BLOCK_SIZE,  # 64
    guard_rms=DEFAULT_GUARD_RMS,  # 0.10
)

blended = router.between(frame_a, frame_b, t=0.5)
print(router.stats())
```

---

## License

MIT License. Copyright (c) 2026 Artium Goltsman. See [LICENSE](LICENSE).
