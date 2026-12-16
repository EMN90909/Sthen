# Sthen source layout

The production core is emitted from Noqeri and linked through a small C11 host ABI.

- sthen_core.noqeri (spelled src/sthen_core.noqeri) imports the Noqeri validation/compute modules.
- kernels.noqeri implements canonical T5 ternary matvec and seven software execution strategies.
- formats.noqeri performs NQNX/NQSV header checks, legacy I2 validation, and structural NQONL line validation.
- stack.noqeri contains bounded-work contracts and the default software strategy.
- host_abi.c exposes the C ABI and the explicit 52-ID support/qualification registry.
- host_formats.c implements host-side serialization/model loading and preserves legacy I2 on-disk compatibility.

Legacy ggml/llama.cpp material under this source tree is optional upstream compatibility code. Historical benchmark numbers in legacy material are not Sthen performance claims; use the root benchmark policy and docs/qualification.md.
