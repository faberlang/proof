# Audio Workloads & Benchmarks

End-to-end audio/speech model workloads and kernel parity benchmarks built in Faber on top of reusable `gradus:*` ML primitives.

## Scope & Architecture Boundary

- **`proof/audio/`** owns audio-specific frontends (PCM chunking, STFT/Mel feature extraction), model assembly/wiring, and parity benchmarks against external engines.
- **`gradus/`** stays a general, device-neutral ML library (quantizers, quantized GEMV/GEMM, attention, convolutions, norms) with no audio I/O or model-specific container formats.

## Suites

- [`cohere-transcribe/`](cohere-transcribe/README.md) — [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) kernel parity rungs and benchmark roadmap against [`cohere-metal`](https://github.com/BradleyFarquharson/cohere-metal) and PyTorch MPS.

## Running

Pass `--library-home ..` when a sibling `gradus` checkout sits beside `proof`:

```bash
faber corpus audio --library-home .. --target clif-jit
faber run --device metal --library-home .. audio/cohere-transcribe/decoder-q4-gemv/main.fab -- 20 0
faber run --device metal --library-home .. audio/cohere-transcribe/encoder-gemm/main.fab -- 20 138 0
```
