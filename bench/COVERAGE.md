# Benchmark Coverage Map (Faber 1.44.0)

Primary host mappings: 62 entries across 9 domains.

## Targets

| Target | Execution | Availability | Tier | Representative IDs |
| --- | --- | --- | --- | --- |
| `clif-jit` | `executable` | `available` | `mir` | bench:runtime-startup, bench:int-depth-0, bench:closure-pipeline, bench:async-await-chain |
| `clif` | `buildable_executable` | `available` | `mir` | bench:runtime-startup, bench:integer-loop, bench:tensor-matmul |
| `cpu` | `executable` | `available` | `kir` | bench:lanes-compute, bench:lanes-memory, bench:lanes-small |
| `metal` | `executable` | `available` | `kir` | bench-gpu:01-saxpy, bench-gpu:04-gemm, bench-gpu:05-gemv, inference:decode-layer, stencil:stencil-views, training:train-step-ad |
| `go` | `executable` | `available` | `hir` | bench:integer-loop, bench:list-sort, bench:map-histogram |
| `swift` | `executable` | `available` | `hir` | bench:integer-loop, bench:float-mandelbrot, bench:text-concat-format |
| `python` | `executable` | `available` | `hir` | bench:integer-loop, bench:float-mandelbrot, bench:call-fibonacci |
| `isa` | `executable` | `available` | `lir` | bench:runtime-startup, bench:int-depth-0, bench:integer-loop |
| `c` | `buildable_executable` | `available` | `hir` | bench:integer-loop, bench:float-mandelbrot, bench:workload-dot |
| `rust` | `buildable_executable` | `available` | `hir` | bench:integer-loop, bench:tensor-matmul, bench-gpu:numba-heat2d |
| `ts` | `buildable_executable` | `available` | `hir` | bench:integer-loop, bench:json-roundtrip |
| `llvm` | `buildable_executable` | `opt_in` | `lir` | bench:float-accum, bench:integer-loop |
| `faber` | `emit_only` | `available` | `hir` | none |
| `fhir` | `emit_only` | `available` | `fhir` | none |
| `cuda` | `emit_only` | `available` | `kir` | none |
| `amd` | `emit_only` | `available` | `kir` | none |
| `fortran` | `emit_only` | `unavailable` | `hir` | none |
| `haskell` | `emit_only` | `unavailable` | `hir` | none |
| `wasm` | `emit_only` | `unavailable` | `hir` | none |
| `wgsl` | `emit_only` | `unavailable` | `hir` | none |
| `odin` | `emit_only` | `unavailable` | `hir` | none |

## Feature Areas

| Area | Axis | Status | Measured IDs |
| --- | --- | --- | --- |
| `domain:numerics` | `host_domain` | `measured` | bench:bits-xorshift, bench:decimal-ledger, bench:float-accum, bench:float-mandelbrot, bench:float-nbody, bench:integer-collatz, bench:integer-inf, bench:integer-loop |
| `domain:tensors` | `host_domain` | `partial` | bench:tensor-elementwise, bench:tensor-matmul |
| `domain:text` | `host_domain` | `measured` | bench:json-roundtrip, bench:regex-record-scan, bench:text-char-scan, bench:text-concat-format, bench:text-split-wordcount |
| `domain:collections` | `host_domain` | `measured` | bench:list-copy-share, bench:list-sieve, bench:list-sort, bench:lista-fold, bench:map-histogram, bench:queue-fifo, bench:queue-priority, bench:set-membership, bench:sort-keyed-records |
| `domain:types` | `host_domain` | `partial` | bench:genus-particles, bench:optional-lookup, bench:union-shapes |
| `domain:control` | `host_domain` | `measured` | bench:call-chain, bench:call-fibonacci, bench:closure-pipeline, bench:closure-variable-callback, bench:error-channel, bench:recursion-tree |
| `domain:parallel` | `host_domain` | `partial` | bench:lanes-compute, bench:lanes-memory, bench:lanes-small, bench:loop-host-map, bench:thread-host-map |
| `domain:runtime` | `host_domain` | `partial` | bench:runtime-startup |
| `domain:workloads` | `host_domain` | `measured` | bench:workload-bfs, bench:workload-bytecode, bench:workload-dot, bench:workload-heat2d, bench:workload-life, bench:workload-nqueens, bench:workload-raytrace, bench:workload-smith-waterman |
| `compiler:frontend-lowering` | `compiler_phase` | `missing` | none |
| `compiler:cold-vs-warm` | `compiler_phase` | `missing` | none |
| `compiler:codegen` | `compiler_phase` | `partial` | bench:runtime-startup, bench:int-depth-0, bench:tensor-matmul |
| `compiler:static-cost-elision` | `compiler_phase` | `partial` | bench:int-depth-0, bench:int-depth-1, bench:int-depth-2, bench:int-depth-3, bench:int-depth-4, bench:int-operand-const, bench:int-operand-counter, bench:int-operand-mod, bench:int-operand-times, bench:int-operand-u64, bench:int-operand-var, bench:policy-saturating-blend, bench:policy-trapping-narrow, bench:policy-wrapping-hash |
| `runtime:startup-and-arena` | `execution_runtime` | `partial` | bench:runtime-startup, bench-gpu:list-append, bench-gpu:list-fill |
| `runtime:io-and-transport` | `execution_runtime` | `correctness_only` | none |
| `device:cpu-kernels` | `device_and_space` | `partial` | bench:lanes-compute, bench:lanes-memory, bench:lanes-small, bench-gpu:numba-heat2d, bench-gpu:numba-integer-dot |
| `device:metal-gpu` | `device_and_space` | `measured` | bench-gpu:01-saxpy, bench-gpu:02-grid-reduce, bench-gpu:03-scan, bench-gpu:04-gemm, bench-gpu:05-gemv, bench-gpu:06-rows, bench-gpu:07-a2-microsim, bench-gpu:10-lora-sft, bench-gpu:metal-counted-lane-loops, inference:clean-room/launch-chain, inference:clean-room/launch-cost, stencil:copy-state, stencil:stencil-views, stencil:stencil-guards, stencil:solver-advance |
| `device:cuda-amd-gpu` | `device_and_space` | `missing` | none |
| `device:quantized-and-low-precision` | `device_and_space` | `measured` | inference:attention-decode, inference:decode-layer, inference:decode-token, inference:prefill-layer, inference:exl3-trellis, inference:exl3-trellis-slab, inference:iq4-nl-linear, inference:mxfp8-mxfp4-linear, inference:nvfp4-linear, inference:ternary-tq-linear, training:bf16-native-adamw |
| `device:autodiff-training` | `device_and_space` | `measured` | training:adamw-layer-lane, training:attention-backward-hand, training:cross-entropy-hand, training:embedding-backward-hand, training:grad-clip-lane, training:lora-train-step-ad, training:lora-train-step-hand, training:moe-routed-backward-hand, training:muon-layer-lane, training:qat-ste-linear-hand, training:train-layer-ad, training:train-layer-hand, training:train-step-ad, training:train-step-hand |
| `space:domains-and-reductions` | `device_and_space` | `correctness_only` | none |
| `concurrency:async-and-streams` | `concurrency_and_scale` | `partial` | bench:async-await-chain |
| `concurrency:host-threads-and-ordered-scans` | `concurrency_and_scale` | `partial` | bench:loop-host-map, bench:thread-host-map, bench-gpu:03-scan |
| `multidevice:partitions-and-collectives` | `concurrency_and_scale` | `partial` | bench-gpu:09-placement |

## Prioritized Gaps

| Priority | Gap ID | Title | Feature Area | Proposed Useful Work Units | Target Scope |
| --- | --- | --- | --- | --- | --- |
| `P0` | `gap:cold-vs-warm-compile` | Cold vs warm IR cache compile benchmark | `compiler:cold-vs-warm` | ms per compile, source lines/sec, bytes cached, and peak build RSS on 1-file, 36-module, and 80-module packages | clif, isa, llvm, fhir |
| `P0` | `gap:frontend-lowering-phases` | Frontend and lowering phase cost breakdown | `compiler:frontend-lowering` | ms and MiB peak RSS per compiler phase (parse, check, mir, kir, lir, emit) per 1,000 AST/IR nodes | clif, isa, faber, fhir |
| `P0` | `gap:cuda-amd-execution` | Executable CUDA and AMD GPU ladder coverage | `device:cuda-amd-gpu` | useful GB/s, TFLOP/s, and launch latency (us) matched against device-specific theoretical ceilings | cuda, amd |
| `P1` | `gap:spaces-benchmarks` | Computational space and grouped reduction benchmarks | `space:domains-and-reductions` | points visited/sec, effective bytes/sec for compact ordinals, and grouped reduction throughput across bucket counts | clif, cpu, metal |
| `P1` | `gap:arena-and-gc` | Scoped arena pooling and tensor GC pressure | `runtime:startup-and-arena` | allocations avoided/sec, promoted bytes/call, and p50/p99 iteration latency under 256 MiB GC floor crossing | clif-jit, clif, isa, llvm |
| `P1` | `gap:multidevice-collectives` | Multi-device partition scaling and collectives | `multidevice:partitions-and-collectives` | aggregate useful payload GB/s over common wall interval, collective barrier latency (us), and strong/weak scaling efficiency | cpu, metal, cuda, amd |
| `P1` | `gap:async-streams-channels` | Generators, streams, route channels, and reactor idle cost | `concurrency:async-and-streams` | messages/sec, verified payload GB/s vs link capacity, p99 round-trip latency (us), and idle CPU time per second | clif-jit, clif, go, rust |
| `P2` | `gap:io-codecs-norma` | Bulk byte codecs, HTTP/SSE, and SQLite throughput | `runtime:io-and-transport` | verified payload MB/s against link or storage ceiling, decode bytes/sec, and transactions/sec | clif, rust, c, go |
| `P2` | `gap:text-zero-copy-host-tensors` | Zero-copy text, ascii[N], and packed host tensor formats | `domain:text` | UTF-8 bytes scanned/sec, joined bytes/sec, and elementwise/matmul GB/s or GFLOP/s per precision | clif, isa, llvm, rust |
| `P2` | `gap:codegen-size-rss` | Binary size, emit latency, and peak exec RSS tracking | `compiler:codegen` | emitted bytes, stripped executable MiB, emit ms/1,000 IR ops, and peak exec RSS (MiB) | clif, isa, llvm, c, rust, go, swift, ts |
