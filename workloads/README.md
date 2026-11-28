# Showcase Workloads (`workloads/`)

Curated end-to-end Faber showcase projects graduated from the compiler acceptance archive:

- [`bio-align/`](bio-align/) — Smith-Waterman sequence alignment benchmark and reference suite
- [`bio-md/`](bio-md/) — Molecular dynamics workload and scalar/device checks
- [`cad-slicer/`](cad-slicer/) — STL-to-G-code 3D slicer with analytical and fixture checks
- [`db-hardening/`](db-hardening/) — Database scope and hardening probes (`db1-smoke`, `db2-scopes`, `probes`)
- [`fuse-filesystem/`](fuse-filesystem/) — FUSE filesystem adapter, resource contract, and sequential read benchmark
- [`numpy-bench/`](numpy-bench/) — Numerical array benchmarks compared against NumPy
- [`qr-static/`](qr-static/) — Static QR encoder with frame-stream oracle
- [`video-decode/`](video-decode/) — JPEG/video decode pipeline with PNM SHA-256 golden verification

## Checking a Workload

```bash
faber check workloads/cad-slicer
faber check workloads/video-decode
```
