# Fusion Containment Scale (`scale/`)

Single-source portable 3D tokamak alpha-particle containment simulation designed to scale **unchanged** from a low-end M1 Mac Mini through M5 Max Laptop/Studio to 1× and 8× NVIDIA B300 SXM6 clusters (`--device cuda --partitions 8`) with one prebuilt `faber` binary.

## Single-Line Precision Toggle (`f32` / `f64`)

Line 41 of [`src/main.fab`](src/main.fab) controls the floating-point width of the entire device pipeline (field table, particle banks, SoA state slabs, Boris integrator, and block reductions):

```faber
type Real = f32   # default: runs on CPU, Apple Metal (M1..M5), and CUDA (1x..8x B300)
# type Real = f64 # flip one line for native IEEE binary64 on CPU and CUDA clusters
```

Because `f32` mode instantiates zero `f64` kernels, Apple Silicon Metal GPUs compile and run it natively. Flipping to `type Real = f64` doubles per-particle VRAM and reaches IEEE binary64 machine-epsilon energy conservation (`~7.5 × 10⁻¹⁵`) on CPU and datacenter CUDA GPUs while keeping 100% owned-slab multi-GPU placement.

## Physics & Architecture

- **D-shaped Solov'ev Grad–Shafranov equilibrium (`65 × 65` C¹ bicubic Hermite table):** Built 100% on-device (`0 B` host-to-device upload), guaranteeing `∇·B_pol = 0`.
- **3D 18-coil toroidal field (TF) ripple:** Computed via exact Chebyshev angle multiplication from `(x/R, y/R)` (zero `atan2`/`sin`/`cos` calls in the hot loop). Setting `ripple_bps = 0` and `coll_bps = 0` provides an exact axisymmetric control conserving both relativistic kinetic energy `K` and canonical toroidal angular momentum `P_φ = (x u_y − y u_x) + ψ(R, Z)`.
- **Relativistic 3.5 MeV D-T alpha Boris push + optional collisions:** Register-resident counter-based PRNG supports deterministic pitch-angle scattering and electron-drag slowing-down (`coll_bps > 0`).
- **D-shaped diverted first wall:** 12-iteration bisection localizes wall intersections and bins losses across four poloidal quadrants.
- **100% owned-slab multi-GPU placement (`--partitions 1|2|4|8`):** All particle banks (`SFlat = N × 8`), ping-pong SoA state arrays (`[N]`), and 256-particle hierarchical block summaries (`[N/256]`) achieve `Verdict::Slab` with zero `forced_by reduction` and zero multi-GB host readback.
- **Independent host `f64` seam oracle:** Verifies 16 boundary/seam particles straddling every 8-way GPU partition boundary per checked bank (32 particles when `banks >= 2`) plus population and physical conservation gates on every run.

## CLI Arguments

```text
faber run --device <cpu|metal|cuda> [--partitions P] simulations/fusion-containment/scale \
  -- [particles [steps [epochs [banks [ripple_bps [coll_bps]]]]]]
```

| Positional Arg | Default | Range | Description |
| --- | ---: | --- | --- |
| `particles` | `65536` | multiple of `2048` in `[2048, 262144000]` | Particles per owned-slab bank |
| `steps` | `250` | `[1, 50000]` | Relativistic Boris steps per epoch |
| `epochs` | `2` | `[1, 64]` | Ping-pong epochs per bank |
| `banks` | `2` | `[1, 512]` | Resident particle banks in VRAM |
| `ripple_bps` | `0` | `[0, 1000]` | 18-coil 3D TF ripple in basis points (`150` = `1.5%`) |
| `coll_bps` | `0` | `[0, 1000]` | Pitch-angle + slowing-down collision strength in bps |

## Hardware Scaling Ladder

Estimated resident VRAM is `((8 * banks + 20) * sizeof(Real) + 8) * particles` bytes:

| Tier | Target Hardware | `Real` | Command Arguments (`N steps epochs banks ripple coll`) | Total Particles | Est. VRAM |
| --- | --- | --- | --- | ---: | ---: |
| Smoke | CPU / Any Mac | `f32` | `65536 250 2 2 0 0` | `131 K` | `~10 MB` |
| Desktop | M1 Mac Mini (8–16 GB, Metal) | `f32` | `8388608 250 2 2 150 0` | `16.8 M` | `~1.28 GB` |
| Workstation | M5 Max (128 GB, Metal) | `f32` | `33554432 250 2 8 150 0` | `268.4 M` | `~11.56 GB` |
| Single B300 | 1× NVIDIA B300 (288 GB, CUDA) | `f32` | `262144000 250 2 24 150 0` | `6.29 B` | `~224 GB` |
| Single B300 (FP64) | 1× NVIDIA B300 (288 GB, CUDA) | `f64` | `134217728 250 2 22 150 0` | `2.95 B` | `~211 GB` |
| 8× B300 Cluster | 8× B300 (`--partitions 8`, 2.31 TB) | `f32` | `262144000 250 2 240 150 0` | `62.91 B` | `~2.04 TB` |
| 8× B300 (FP64) | 8× B300 (`--partitions 8`, 2.31 TB) | `f64` | `262144000 250 2 120 150 0` | `31.46 B` | `~2.06 TB` |
| Beyond 8× B300 | 8× B300+ (`--partitions 8`) | `f32` | `262144000 500 4 280 150 10` | `73.40 B` | `~2.38 TB` |

## Verification Commands

```bash
# Offline 8-GPU CUDA owned-slab placement audit (runs on any machine, no GPU needed)
faber check --device cuda --partitions 8 simulations/fusion-containment/scale

# Local Metal smoke (default: axisymmetric conservation + 32 seam checks)
faber run --device metal simulations/fusion-containment/scale

# Multi-partition CPU verification (4 logical partitions)
faber run --device cpu --threads 8 --partitions 4 simulations/fusion-containment/scale -- 8192 250 2 2 150 0
```
