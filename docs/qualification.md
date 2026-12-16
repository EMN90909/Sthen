# Sthen qualification policy

This file defines what Sthen may claim as supported.

## Terms

**Declared** means an ID exists in the stable registry. **Reference** means Sthen has a correctness-oriented generic codec/path but does not claim an independently optimized or format-authoritative native kernel. **Native-qualified** means the repository has a dedicated implementation family and its round-trip/matvec contract is exercised by the qualification tests. **Unsupported** means the ID is reserved/recognized but Sthen does not execute that backend and returns STHEN_ERR_UNSUPPORTED.

## Registry status

Native-qualified (12): B158/T5, Q4_1, Q5_1, IQ4_NL, MXFP4, MXFP8, NVFP4, FP8, F16, BF16, F32, NF4.

Unsupported (7): OpenBLAS, MKL, Accelerate, oneDNN, XNNPACK, KleidiAI, T-MAC.

All remaining declared IDs are reference-only. MXFP6 is explicitly reference-only: its current implementation is the generic symmetric 6-bit codec, not a format-authoritative native MXFP6 kernel. Several intentionally share generic implementation families; sthen_kernel_implementation() exposes that relationship instead of implying 52 independent kernels.

## Execution strategies

The seven execution IDs are software strategies, not hardware architectures:

1. scalar
2. unrolled2
3. unrolled4
4. unrolled8
5. pack5
6. chunked3
7. accumulator

The compiler and host runtime may map these to the same machine ISA. No hardware architecture claim should be inferred from the strategy number.

## Model-quality evidence

A T5-converted model is not quality-qualified merely because it loads or produces finite outputs. A release-quality claim requires benchmarks/qualify_conversion.py on a labeled, versioned evaluation set. The report must identify both model hashes and contain baseline accuracy, converted accuracy, accuracy drop, top-1 agreement, cosine similarity, and the configured thresholds.

No report means **unverified model quality**. A failing report blocks the quality claim.

## Performance evidence

Tiny fixtures are regression tests. Published performance claims require representative model scale/workload, hardware metadata, warmups, repeated measurements, latency distribution, throughput, and an equivalent baseline configuration.


## Upstream compatibility boundary

Sthen-owned public APIs, bindings, modules, tests, and active runtime symbols use the Sthen name. The pinned upstream BitNet llama.cpp fork still exposes compatibility identifiers such as `ggml-nana.h`, `GGML_nana_*`, `nana_float_type`, and published Hugging Face repository IDs containing `nana`. Those external names are preserved only where required to interoperate with that fork or locate externally published models; they are not Sthen hardware/support claims or public Sthen API names.
