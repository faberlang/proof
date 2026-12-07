# Clean-Room Inference Floors

Compiler, runtime, and GPU-backend primitive throughput floors for inference (`launch-chain`, `launch-cost`, bare `⇇ ⋅` GEMV glyphs, `SharedInputGemv` QKV fusion, and `.softmax()` row-stats lowering).

## Contract

- **Built-in compiler & Norma only:** Cases in this directory **must never** import `gradus:*` or any external library.
- A slow case here isolates a language, compiler, or runtime floor rather than library code.
- Both `faber corpus inference` and `./scripta/corpus-ramp --suite inference` discover these cases automatically alongside library-backed workloads in `../`.
