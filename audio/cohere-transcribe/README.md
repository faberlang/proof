# Cohere Transcribe 2.0 Nano — Parity Benchmarks & Roadmap

Benchmarks and incremental port of [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (Conformer encoder + 4-bit group-32 affine cross-attention decoder) in Faber, importing reusable quantization and linear primitives from [`faberlang/gradus`](https://github.com/faberlang/gradus).

Reference baseline: [`BradleyFarquharson/cohere-metal`](https://github.com/BradleyFarquharson/cohere-metal) (hand-written Metal 4 kernels, 397× RTFx / 1.77% WER on LibriSpeech `test-clean` on Apple Silicon).

## Architecture Split

- **On-device runtime quantization (`gradus:quant/group_affine`):** Dense `f16` decoder weights are quantized at load time into 4-bit `GroupAffine` (`group_size = 32`, `f16` scales and biases) using `quantize_f16_4bit_scales` and `quantize_f16_4bit_pack_u32`.
- **Application & benchmarks (`proof/audio/cohere-transcribe/`):** Model shapes, synthetic/real weight loading, audio/Mel frontend, and parity verification against external references live here rather than in Gradus.

## Cases

| Case | Shape | What It Measures |
| --- | --- | --- |
| [`decoder-q4-gemv/`](decoder-q4-gemv/main.fab) | `16384 × 1024`, 4-bit `group_size=32`, `f16` scales/biases | Startup `f16 → GroupAffine 4-bit` quantization parity + decoder LM-head GEMV across Split-K (`form 0`), single-launch slab (`form 1`), fused pre-RMSNorm (`form 2`), and checked generic baseline (`form 3`). |
| [`encoder-gemm/`](encoder-gemm/main.fab) | `M = 138`, `D = 768`, `F = 2304` (Macaron half-step SwiGLU FFN) | Conformer encoder sequence FFN block (RMSNorm → gate/up GEMMs → SwiGLU → down GEMM → `0.5×` residual add) at ~6 s audio length, in `[out, in]` (`form 0`) and `[in, out]` (`form 1`) layouts. |

## Running

```bash
# Verify the whole audio corpus on CPU (clif-jit)
faber corpus audio --library-home .. --target clif-jit

# Time decoder 4-bit GEMV forms on Metal (N=100)
faber run --device metal --library-home .. audio/cohere-transcribe/decoder-q4-gemv/main.fab -- 100 0
faber run --device metal --library-home .. audio/cohere-transcribe/decoder-q4-gemv/main.fab -- 100 1
faber run --device metal --library-home .. audio/cohere-transcribe/decoder-q4-gemv/main.fab -- 100 2

# Time Conformer encoder FFN block on Metal (N=50, M=138 frames)
faber run --device metal --library-home .. audio/cohere-transcribe/encoder-gemm/main.fab -- 50 138 0
```

## Next Milestones

1. **Kernel parity & optimization:** Benchmark `decoder-q4-gemv` and `encoder-gemm` against `cohere-metal gemvbench` / `gemmbench` on Apple Silicon; drive Metal lowering and Gradus GEMV/GEMM improvements from measured gaps.
2. **Reusable ML primitives in Gradus:** General cross-attention, bidirectional self-attention, and 1D/2D convolution kernels.
3. **End-to-end transcriber driver here:** WAV/PCM loading, 35 s quiet-point chunking, GPU Mel/STFT frontend, full Conformer encoder + cross-attention decoder loop, SentencePiece detokenizer, and LibriSpeech WER/RTFx comparison.
