# Sthen GPU & Spark compute

This directory contains the Noqeri compute bridge and Spark-lowerable primitives.

Sthen's canonical BitNet 1.58 packing is T5 (five trits per byte). src/pack_weight.noqeri validates T5 bytes and neutral final-byte padding; legacy 2-bit packing is not the GPU default.

SparkDispatch.execution_strategy selects a software scheduling strategy. It is not a hardware architecture identifier. Hardware/ISA lowering belongs to Noqeri/Spark and the host compiler.

Files:
- src/sthen_gpu.noqeri — validated host dispatch bridge.
- src/pack_weight.noqeri — T5 storage/decode/validation.
- src/spark_kernels.noqeri — scalar primitives suitable for compute lowering.
- src/model.noqeri — model/KV-budget validation.
- bitnet_kernels/ — optional legacy CUDA sources; their presence does not imply a qualified Sthen backend.
