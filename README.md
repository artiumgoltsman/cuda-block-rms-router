# cuda-block-rms-router

**64×64 block-RMS disagreement routing and single-stream CUDA allocator pinning for hybrid GPU frame interpolation.**

[![CI](https://github.com/artiumgoltsman/cuda-block-rms-router/actions/workflows/ci.yml/badge.svg)](https://github.com/artiumgoltsman/cuda-block-rms-router/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> Extracted from a production hybrid CUDA video pipeline. Interactive architecture breakdown & telemetry lab: **[artium-goltsman.pages.dev/#lab-cuda](https://artium-goltsman.pages.dev/#lab-cuda)**

---

## 1. The Problem (ADR Context)

In production 1080p/4K frame interpolation, **NVIDIA Maxine VFG** runs at **3.4 ms/1080p** and beats **RIFE 4.26** by **+1.20 dB PSNR** across 256 held-out frames. However, VFG exhibits catastrophic localized failures on two real-world visual classes:
- **Volumetric smoke / translucency:** `-8.8 dB` collapse
- **Thin poles / high-frequency structures during fast camera pans:** `-9.7 dB` collapse

Global frame metrics (MSE/PSNR) miss thin-pole failures because a 40-pixel-wide artifact is diluted across `1920 × 1080` pixels.

When pairing Maxine VFG with RIFE 4.26 as a fallback across multi-threaded worker lanes, a second failure emerged: **even behind a `threading.Lock()`, VRAM blew past 15.5 GB into 5.5 GB host RAM paging**. The root cause is how **PyTorch's CUDA caching allocator** works—freed tensor pools are retained *per CUDA stream*, so each concurrent caller thread's stream accumulated its own private cached copy of RIFE's intermediate activations.

---

## 2. Architecture & Math

```text
  caller thread (caller_stream_i)
       │
       ├──► Primary (Maxine VFG, 3.4 ms/1080p) ──► v
       │
       └──► acquire(threading.Lock)
              │
              ├─► dedicated_stream.wait_stream(caller_stream_i)
              ├─► with stream(dedicated_stream):
              │       r = Fallback (RIFE 4.26)
              ├─► dedicated_stream.synchronize()
              ├─► rms = max_block_rms_64x64(v, r)   # ceil_mode=True
              └─► select r where rms > 0.10 else v  # ~10% fallback frames
```

### Spatial Block-RMS Disagreement (`64×64`, `ceil_mode=True`)

For two `(N, C, H, W)` normalized frame batches $x, y \in [0, 1]$:

$$
\text{RMS}_{\max}(x, y) = \sqrt{\max_{b \in \mathcal{B}_{64}} \left( \frac{1}{|b|} \sum_{(r, c) \in b} \frac{1}{C} \sum_{k=1}^{C} (x_{k,r,c} - y_{k,r,c})^2 \right)}
$$

- **`ceil_mode=True` boundary semantics:** On `1080p` (`1080 = 16 × 64 + 56`), the trailing `56`-pixel strip averages strictly over its valid in-bounds pixels (`|b|`), never zero-padded area—so edge collapses keep full RMS magnitude.
- **`GUARD_RMS = 0.10`:** Empirically separates benign sub-pixel optical-flow differences from localized collapse, routing **~10%** of frames to RIFE while holding **+1.22 dB PSNR over RIFE alone** and **0 VRAM paging**.
- **Single-stream CUDA pinning:** All fallback executions share **one** `torch.cuda.Stream()` inside a `threading.Lock()` with explicit `wait_stream(caller_stream)` → run → `synchronize()` handoffs, bounding PyTorch's cached activation pool to a single stream regardless of caller thread count.

---

## 3. Trade-offs & Scope

| Decision | Benefit | Trade-off |
| --- | --- | --- |
| **Max `64×64` block RMS** vs global MSE | Catches thin-pole & smoke collapses invisible to full-frame averages | Sensitive to small local shifts; threshold (`0.10`) must match content dynamic range |
| **Single dedicated CUDA stream + lock** | Eliminates per-stream PyTorch VRAM pool duplication (`15.5 GB OOM` → `0` paging) | Serializes fallback execution across threads (acceptable when primary is fast and VRAM is the hard bottleneck) |
| **Zero mandatory dependencies** | Pure Python + optional NumPy / PyTorch dispatch; deterministic CPU CI with mock streams | Real GPU speedup requires PyTorch + CUDA at deployment time |

---

## 4. Quick Start (1-Command Local Run & Test)

Zero external packages are required to test or run the benchmark (NumPy and PyTorch are used automatically when installed):

```bash
# Run the full unit test suite (including mock CUDA stream handoff ordering & concurrency tests)
python -m unittest discover -s tests -v

# Run the synthetic multi-threaded routing benchmark
python -m cuda_block_rms_router.benchmark
```

### Python API

```python
from cuda_block_rms_router import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_GUARD_RMS,
    SingleStreamFallbackRouter,
    block_rms_disagreement,
)

router = SingleStreamFallbackRouter(
    primary=vfg_interpolator,       # callable or object with .between(a, b, t)
    fallback=rife_interpolator,     # pinned onto 1 dedicated CUDA stream inside a lock
    block_size=DEFAULT_BLOCK_SIZE,  # 64
    guard_rms=DEFAULT_GUARD_RMS,    # 0.10
)

blended = router.between(frame_a, frame_b, t=0.5)
print(router.stats())
```

---

## License

MIT License — Copyright (c) 2026 Artium Goltsman. See [LICENSE](LICENSE).
