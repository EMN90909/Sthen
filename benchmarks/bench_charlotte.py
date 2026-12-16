"""Charlotte smoke benchmark for Sthen.

This fixture is intentionally small and must not be used for broad performance claims.
Use it to catch regressions; publish model-scale numbers only from representative
models, workloads, hardware, and repeated measurements.
"""
import json
import pathlib
import platform
import statistics
import sys
import time
import numpy as np

STHEN_ROOT = pathlib.Path(__file__).resolve().parents[1]
WS_ROOT = STHEN_ROOT.parent
NQNX_ROOT = WS_ROOT / "NQNX"
CHARLOTTE_ROOT = WS_ROOT / "charlotte-1M"

sys.path.insert(0, str(NQNX_ROOT / "python"))
sys.path.insert(0, str(STHEN_ROOT / "bindings" / "python"))

from decoder import Decoder
from sthen_native import SthenNative


def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summarize_ms(times):
    return {
        "median_ms": round(statistics.median(times), 4),
        "p95_ms": round(percentile(times, 95), 4),
        "min_ms": round(min(times), 4),
        "iterations": len(times),
    }


def measure(fn, warmup=5, iters=50):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return summarize_ms(times)


def bench_classifier(sthen: SthenNative):
    f32_path = CHARLOTTE_ROOT / "models" / "charlotte_classifier" / "model.nqnx"
    t5_path = CHARLOTTE_ROOT / "models" / "charlotte_classifier_b158.nqnx"
    if not f32_path.exists() or not t5_path.exists():
        return {"status": "skipped", "reason": "Charlotte classifier fixtures not present"}

    import ctypes as ct
    x = np.ones(129, dtype=np.float64)
    out = np.empty(5, dtype=np.float64)
    out_len = ct.c_size_t(0)
    fn = sthen.lib.sthen_run_nqnx_file

    def run(path):
        pb = str(path).encode("utf-8")
        rc = fn(pb, x.ctypes.data_as(ct.POINTER(ct.c_double)), 129,
                out.ctypes.data_as(ct.POINTER(ct.c_double)), 5, ct.byref(out_len))
        if rc != 0:
            raise RuntimeError(f"sthen_run_nqnx_file({path}) failed: {rc}")

    return {
        "status": "smoke-only",
        "f32_bytes": f32_path.stat().st_size,
        "t5_bytes": t5_path.stat().st_size,
        "size_ratio": round(f32_path.stat().st_size / t5_path.stat().st_size, 3),
        "f32": measure(lambda: run(f32_path)),
        "t5": measure(lambda: run(t5_path)),
    }


def bench_llm(sthen: SthenNative):
    llm_dir = CHARLOTTE_ROOT / "models" / "charlotte_llm_b158"
    if not llm_dir.exists():
        return {"status": "skipped", "reason": "Charlotte LLM fixture not present"}

    prompt = list(b"User: Who are you?\nAssistant:")
    cpu = Decoder(llm_dir, backend="cpu")
    def run_decoder(dec):
        dec.generate(prompt, 16)

    def run_native():
        sthen.generate_transformer(llm_dir, prompt, 16)

    return {
        "status": "smoke-only",
        "weight_bytes": int(cpu.weight_bytes),
        "cpu_numpy": measure(lambda: run_decoder(cpu), warmup=2, iters=10),
        "sthen_native": measure(run_native, warmup=2, iters=20),
    }


def main():
    lib = STHEN_ROOT / "build" / "libsthen.so"
    sthen = SthenNative(lib)
    result = {
        "scope": "regression-smoke-only",
        "claim_policy": "Do not generalize these numbers to model-scale performance.",
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "classifier": bench_classifier(sthen),
        "llm": bench_llm(sthen),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
