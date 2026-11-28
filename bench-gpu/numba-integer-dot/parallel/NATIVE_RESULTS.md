# Native async-generator scaling - 2026-11-01

**Historical completed pass.** The newer integrated-source refresh is paused and incomplete; see [PAUSED.md](PAUSED.md).

These receipts measure only the prepared native Faber route. All eight use source commit `852531b9b66e569ed48285b55e418754b46f8082`: medium runs use `parallel/native/faber`, and large runs use `parallel/native/large`. Each worker setting has three fresh processes and 21 warm samples (seven windows per process).

| Size (batch x length) | Producer budget | Warm median ns (min-max) | Speedup vs 1 | Peak RSS bytes (min-max) | Receipt |
| --- | ---: | ---: | ---: | ---: | --- |
| Medium (16 x 8191) | 1 | 217,166 (207,459-226,125) | 1.00x | 7,045,120-7,077,888 | [receipt](evidence/2026-11-01-parallel/native/medium/w1/receipt.json) |
| Medium (16 x 8191) | 2 | 155,667 (136,292-165,041) | 1.40x | 7,176,192-7,192,576 | [receipt](evidence/2026-11-01-parallel/native/medium/w2/receipt.json) |
| Medium (16 x 8191) | 4 | 138,667 (125,541-175,416) | 1.57x | 7,340,032-7,372,800 | [receipt](evidence/2026-11-01-parallel/native/medium/w4/receipt.json) |
| Medium (16 x 8191) | 8 | 198,000 (186,167-349,250) | 1.10x | 7,602,176-7,618,560 | [receipt](evidence/2026-11-01-parallel/native/medium/w8/receipt.json) |
| Large (64 x 131072) | 1 | 13,087,250 (11,878,334-15,035,042) | 1.00x | 241,287,168-241,336,320 | [receipt](evidence/2026-11-01-parallel/native/large/w1/receipt.json) |
| Large (64 x 131072) | 2 | 6,743,250 (6,540,333-6,881,458) | 1.94x | 275,595,264-275,628,032 | [receipt](evidence/2026-11-01-parallel/native/large/w2/receipt.json) |
| Large (64 x 131072) | 4 | 3,952,958 (3,843,125-4,007,125) | 3.31x | 276,856,832-276,889,600 | [receipt](evidence/2026-11-01-parallel/native/large/w4/receipt.json) |
| Large (64 x 131072) | 8 | 2,813,791 (2,652,417-3,102,917) | 4.65x | 279,298,048-279,363,584 | [receipt](evidence/2026-11-01-parallel/native/large/w8/receipt.json) |

The medium 8-producer median (198,000 ns) is 1.43x slower than the 4-producer median (138,667 ns). That is consistent with coordination overhead, but does not establish a cause. Large scaling reaches 4.65x from one to eight source-declared producers.

Each process exited successfully and validated eight complete output vectors against the arbitrary-precision oracle: one warmup vector and seven timed-window vectors. Across the eight receipts, that is 192 vectors and 7,680 integer outputs. All 24 processes recorded AC power at start and finish (48 AC snapshots). One-minute load ranged from 2.0518 to 2.1436 for medium and 1.9688 to 2.0513 for large. Every receipt is exploratory because no quiet host window was reserved.

The worker count is a source-verified producer budget: `parallel_N` creates N async-generator producers, each yields one complete slab, and all producers are declared before consumption. The generated native Rust route uses `std::thread::spawn` for those producers. The run records do not observe actual native thread IDs or QoS. One additional async controller may busy-yield while it waits for producers. This does not establish N active cores or matched utility QoS.

Warm samples time the complete `parallel_N` call, including slab and vector copies, producer creation, completion waits, slab yields, controller work, and result concatenation. Input file reads, tensor decode, and row-slab slicing happen before warmup. This report makes no Faber/Numba or Faber/CPU-MIR ratio claim; it records native-route scaling only. No Faber language or compiler change was made for this experiment.
