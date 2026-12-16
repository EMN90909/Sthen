# Preset LUT kernels

These generated TL1/TL2 headers target the pinned upstream BitNet llama.cpp fork. That upstream compatibility ABI still names its integration header `ggml-nana.h` and exposes `GGML_nana_*` feature macros and `nana_*` types.

Those names are external compatibility identifiers. Sthen's public ABI, Noqeri modules, bindings, runtime, and qualification APIs use Sthen naming. Do not introduce new Sthen-owned `nana_*` symbols here; when regenerating presets, keep the upstream names limited to the compatibility boundary.
