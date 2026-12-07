# Clean-Room Training & Autodiff Floors

Compiler, runtime, whole-tensor `-expr`, and standalone reverse-AD (`@ radix backward`) micro-rungs and AD contracts (`gemm-layer-*`, `bf16-native-gemm`, `softmax-wide-*`, `-expr` comparisons, `record-gradient-*`, and standalone `-ad` companion benchmarks).

## Contract

- **Built-in compiler & Norma only:** Cases in this directory **must never** import `gradus:*` or any external library.
- A slow case here isolates a language, compiler, reverse-AD transform, or backend floor rather than library code.
- Both `faber corpus training` and `./scripta/corpus-ramp --suite training` discover these cases automatically alongside library-backed workloads in `../`.
