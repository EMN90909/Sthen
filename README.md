# Sthen

Sthen is a Noqeri-native ternary inference and model-format runtime. Its canonical BitNet 1.58 representation is **T5**: five ternary values per byte. Legacy four-code 2-bit data is retained only behind explicitly named I2 compatibility APIs.

## Correctness and qualification

Sthen separates declarations from verified support. The registry contains 52 IDs because models and tooling need a stable inventory; an ID being present does **not** mean it has an independent native kernel.

| Area | Current contract |
|---|---|
| BitNet 1.58 packing | Canonical T5, 5 trits/byte; invalid bytes and non-neutral padding rejected |
| Legacy 2-bit packing | Compatibility-only sthen_i2_* API |
| CPU execution | 7 **software strategies** (scalar, unrolled2, unrolled4, unrolled8, pack5, chunked3, accumulator), not 7 claimed hardware architectures |
| NQONL | Noqeri structural gate checks controls, quotes, escaping, nested braces/brackets, depth, and incomplete line endings before host parsing |
| 52 registry IDs | 12 native-qualified, 33 reference-only, 7 unsupported backend IDs |
| Performance | Charlotte benchmark is regression-smoke-only; its numbers must not be generalized |
| Model quality | Release claim is blocked until a labeled baseline-vs-T5 qualification report passes |

The seven unsupported registry IDs are OpenBLAS, MKL, Accelerate, oneDNN, XNNPACK, KleidiAI, and T-MAC. Sthen returns STHEN_ERR_UNSUPPORTED for them rather than silently treating them as an internal FP32 path.

Reference-only codecs remain useful for interchange and testing, but sthen_kernel_is_qualified() returns true only for the native-qualified set. sthen_kernel_implementation() makes shared implementation families explicit.

## Build

A Noqeri compiler is required.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Or use the direct qualification build:

```bash
./scripts/build-noqeri.sh /path/to/noqeri
```

Build products go under build/ or build-noqeri/ and are ignored by Git.

## Canonical T5 API

```c
#include "sthen.h"

size_t bytes = sthen_b158_storage_bytes(count); /* ceil(count / 5) */
double scale = 0.0;
sthen_quantize_b158(weights, count, packed, bytes, &scale);
sthen_ternary_matvec_f64(packed, bytes, rows, cols, scale, x, out, rows);
```

The explicit sthen_t5_* spellings use the same canonical representation. Old four-2-bit-code artifacts use sthen_i2_*; new model conversion must not emit that legacy layout.

## Model-quality release gate

Sthen does not treat numerical smoke tests as proof of model quality. Run a labeled evaluation against the pre-conversion baseline and the T5 model:

```bash
python benchmarks/qualify_conversion.py \
  --baseline path/to/f32-model.nqnx \
  --converted path/to/t5-model.nqnx \
  --dataset path/to/eval.npz \
  --output-size 5 \
  --report benchmarks/quality-report.json
```

The dataset must contain inputs and labels and at least 32 labeled samples. The gate records model hashes, baseline/converted accuracy, accuracy drop, top-1 agreement, cosine similarity, and normalized RMSE. Thresholds are explicit CLI inputs (with conservative defaults) and a failing evaluation exits non-zero.

Generated quality reports are intentionally not committed. A release/performance claim should cite the report, dataset/version, model hashes, hardware, and command used.

The release qualification command enforces this gate:

```bash
QUALITY_REPORT=benchmarks/quality-report.json ./scripts/release-qualify.sh
```

It runs the native qualification tests and refuses to pass when the quality report is missing, malformed, or failed.

## Benchmark policy

benchmarks/bench_charlotte.py is a tiny regression fixture. It reports median/p95/min latency and environment metadata and labels itself regression-smoke-only. It is not evidence for universal speedups.

For published performance comparisons, use representative production-scale models and sequence lengths, multiple warmups/repetitions, identical hardware/threading, and report both latency distributions and throughput. Do not extrapolate from the Charlotte fixture.

## Bindings

Primary bindings use Sthen naming:

- C: include/sthen.h, include/sthen_kernels.h
- Noqeri: bindings/noqeri/sthen.noqeri
- Python: bindings/python/sthen_native.py (SthenNative)
- Rust crate/library: sthen

## Repository hygiene

Generated C, objects, shared libraries, executables, benchmark result JSON, and quality reports are ignored. Release artifacts belong in release packaging, not the source tree.

See docs/qualification.md for the support classifications and release evidence rules.
