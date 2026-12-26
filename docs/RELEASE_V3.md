# v3.0.0-beta Release Notes: Native P2P on Stock Driver, Inline ECC, cuBLAS Cliff & KVM/VFIO Passthrough

This release upgrades the evaluation stack from v2 (`gpu-unlock 1.1.1` + patched
`nvidia-open-p2p`) to **`gpu-unlock 3.0.0-beta.bar64`** (based on
[`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) branch `3.0.0-beta`,
commit `9c121fc` — verified latest upstream `3.0.0-beta` commit as of 2026-12-26)
paired with **unmodified stock `nvidia-open`** (`595.99.02`, subsequently upgraded
to `595.112.07` on Linux `7.0.0-56`).

All measurements below were collected on a dual-socket AMD EPYC SP3 host with
8× modified 48 GB RTX 4090 (`10de:2684`) GPUs and DOCA-OFED InfiniBand RDMA
(`nvidia-peermem`), plus a 4×48 GB RTX 4090 single-host reference system for
cross-checked cuBLAS profiling.

---

## 1. Architecture Upgrade: Zero-Patch Stock NVIDIA Driver

| Capability | v2 (`1.1.1-bar64` + `nvidia-open-p2p`) | v3 (`3.0.0-beta.bar64` + stock `nvidia-open`) |
| --- | --- | --- |
| `gpu_unlock` DKMS | `1.1.1-bar64.1` | `3.0.0-beta.bar64` (patch in `patches/gpu-unlock-3.0.0-beta.bar64.patch`) |
| NVIDIA kernel driver | Patched `nvidia-open-p2p/595.99.02-p2p3` | **Unmodified stock `nvidia-595.99.02` → `595.112.07`** |
| PCIe P2P mechanism | Out-of-tree driver patch | Native `3.0.0-beta` SYS PRI Trap #30 P2P Mailbox (8×8 all `OK`) |
| 64 GiB BAR1 | `1.1.1+bar64` + `gbr_layout/0.2` | `3.0.0-beta.bar64` (`bar1_64g=1`) + `gbr_layout/0.2` (8/8 × `65,536 MiB`) |
| Hardware inline ECC | Untested / blocked by `-ERANGE` | **Verified 5-in-1 simultaneously** (see §2) |
| GDDR6X per-chip temps | Unavailable (`nvidia-smi` N/A) | **192× `hwmon` channels** (8 GPUs × 24 GDDR6X chips + `Hottest`) |
| DOCA-OFED RDMA | `nvidia-peermem` + `mlx5_ib` | Preserved intact across `595.99.02` and `595.112.07` |
| Kernel errors / Xid | 0 | 0 |

### v2 → v3 A/B on 8×48 GB RTX 4090 (PyTorch `2.15.0+cu132`, stock `595.99.02` / `595.112.07`)

| Metric | v2 (patched driver) | v3 (`3.0.0-beta.bar64` + stock driver) | Delta |
| --- | ---: | ---: | --- |
| `FP16 → FP32` GEMM (`4096³`) | 147.97 TFLOPS | **148.42 TFLOPS** | +0.3% |
| `BF16 → FP32` GEMM (`8192³`, cu132) | 188.64 TFLOPS | **191.46 TFLOPS** | +1.5% |
| `TF32` GEMM (`8192³`) | 140.01 TFLOPS | **138.29 TFLOPS** | flat (stock locked ~85) |
| Intra-NUMA P2P (`GPU 0 → 1`, 512 MiB) | 24.34 GB/s | **24.45 GB/s** | Gen4 x16 line rate |
| Cross-NUMA P2P (`GPU 0 → 5`, 512 MiB) | 20.68 GB/s | **21.03 GB/s** | +1.7% |
| 6-GPU NCCL AllReduce (`64 MiB`) | 5.55 alg / 9.25 bus GB/s | **5.68 alg / 9.46 bus GB/s** | +2.3% |
| 6-GPU NCCL AllReduce (`256 MiB`) | 5.68 alg / 9.47 bus GB/s | **5.68 alg / 9.47 bus GB/s** | parity |

Upgrading from stock `595.99.02` (kernel `7.0.0-48`) to stock `595.112.07` (kernel
`7.0.0-56`) required **zero driver patches** and retained 8/8 unlock, 64 GiB BAR1,
8×8 native P2P (`24.4` / `21.1 GB/s`), `nvidia_peermem`, and flat GEMM throughput.

---

## 2. Five-in-One Verification: Hardware Inline GDDR6X ECC on 48 GB RTX 4090

Enabling ECC (`nvidia-smi -i <idx> -e 1` + reboot) on a single 48 GB card verified
that **Tensor unlock + Native P2P + 64 GiB BAR1 + Hardware Inline ECC + 24-chip
`hwmon` telemetry** operate simultaneously with zero errors:

| Metric | Control GPU (ECC Disabled) | Test GPU (ECC Enabled) | Notes |
| --- | --- | --- | --- |
| Usable VRAM | `49,140 MiB` | **`46,068 MiB`** (`-3,072 MiB` / `-6.25%`) | Exact 1/16 inline ECC overhead + 12 MiB top carveout |
| VRAM D2D bandwidth | `919.6 GB/s` | **`797.6 GB/s`** (`-13.3%`) | Real GDDR6X inline ECC read/write overhead |
| `FP16→FP32 / BF16→FP32 / TF32` (`8192³`, cu132) | `172.9 / 191.5 / 138.3 TFLOPS` | **`176.5 / 186.6 / 137.2 TFLOPS`** | Full unlocked Tensor rate retained |
| Native P2P (mixed ECC / non-ECC host) | 8×8 all `OK` | **8×8 all `OK`** (`24.36 / 20.97 GB/s`) | Interoperates seamlessly with non-ECC peers |
| 64 GiB BAR1 & 24-chip `hwmon` | `65,536 MiB` | **`65,536 MiB`** | Retained intact |
| 43.0 GiB bit-flip memory check | — | **PASS** (0 SBE, 0 DBE, 0 remapped rows) | ECC error counters active |

---

## 3. The `cuBLAS 12.2.1 → 12.2.4` Performance Cliff on Unlocked RTX 4090

Across **18 tested `cuBLAS` releases** from `11.11.3` (CUDA 11.8) through
`13.11.0` (CUDA 13.5 era) — each verified via `/proc/self/maps`,
`cublasGetProperty`, and PyTorch Profiler SASS kernel names — we identified an
abrupt **~100 TFLOPS (−35% to −39%) dispatch cliff** between `cuBLAS 12.2.1`
(CUDA 12.2.0) and `cuBLAS 12.2.4` (CUDA 12.2 Update 1):

- **`cuBLAS 11.11.3` – `12.2.1`**: large `F.linear` (`8192³`) dispatches
  `cutlass_80_tensorop_bf16_s16816gemm_256x128`, reaching **279–299.7 TFLOPS**
  (BF16→FP32) and **273–279.5 TFLOPS** (FP16→FP32).
- **`cuBLAS 12.2.4` – `13.11.0` (all 15 newer releases)**: heuristic tables for
  consumer `sm_89` (`0x2684`) switch to `ampere_bf16_s1688gemm_bf16_64x128_sliced1x2`
  (sized for stock half-rate FP32-accumulate RTX 4090), capping unlocked cards at
  **185–191 TFLOPS** (BF16) and **174–179 TFLOPS** (FP16).
- **`TF32` is unaffected** (134–141 TFLOPS across all 18 versions), as are
  bandwidth-bound small batches (`M ≤ 128`, e.g., single-stream LLM decode or
  batch-1 real-time VLA control).

### Controlled 2×2 & End-to-End VLM/VLA Mitigation Benchmarks

| Workload (48 GB unlocked RTX 4090) | `cu130` Eager | `cu130` default `compile` | `cu130` + `compile (TRITON)` | `cu126` + `LD_PRELOAD` `cuBLAS 12.1.3` (Eager) | `cu126` + `12.1.3` + default `compile` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `BF16 F.linear 8192³` | 185.4–188.7 TF | — | ~257–279 TF | **299.69 TF (+58.8%)** | **~299 TF** |
| VLM/VLA 4096-tok Fwd+Bwd+SDPA step | 16.02 ms | 15.67 ms (+2.2%) | 11.64 ms (+37.6%) | **11.00 ms (+45.6%)** | **10.92 ms (+46.7%)** |
| Full Transformer layer (4096-tok Fwd+Bwd) | 38.59 ms (97 kernels) | — | 24.85 ms (+55.3%) | 27.86 ms (+38.5%) | **23.20 ms (+66.3%, 37 kernels)** |
| VLA medium batch `M=1024 (2048→8192)` | 142.2 µs (241.6 TF) | 143.1 µs | 234.5 µs (−39%!) | **119.0 µs (288.6 TF)** | 123.4 µs (278.5 TF) |
| FP8 `_scaled_mm 4096³` | 376.31 TF | 373.22 TF | **532.93 TF (+41.6%)** | 483.55 TF (+28.5%) | 477.36 TF |
| Cold startup / warmup | 0.3 s | 3.0 s | 42.8 s (single layer) | **0.3 s** | 5.4 s |

Operational takeaways:
1. On **CUDA 12.x** environments (`cu124`/`cu126`/`cu128`/`cu129`), `LD_PRELOAD`
   of `libcublas.so.12` + `libcublasLt.so.12` from `cuBLAS 12.1.3` restores full
   280–300 TFLOPS with **zero code changes, zero warmup, and full dynamic-shape
   compatibility** (including `vLLM` / `SGLang` and FP8). Combining it with
   default `torch.compile()` cuts both the compute wall (`-10.72 ms`) and the
   memory-bandwidth wall (`-4.68 ms` across RMSNorm/SwiGLU/residual fusion) for
   **+66.3%** full-layer speedup.
2. On **CUDA 13.x** environments where `libcublas.so.12` cannot be preloaded,
   `torch.compile(mode="max-autotune-no-cudagraphs")` with
   `max_autotune_gemm_backends = "ATEN,TRITON"` (never `"TRITON"` alone, which
   regresses non-square `M=1024` shapes by −39%) recovers most of the gap.

---

## 4. KVM / VFIO 4×48 GB RTX 4090 GPU Passthrough

Splitting an 8-GPU host into 4 host GPUs + 4 VFIO-passthrough guest GPUs (QEMU
`q35` + OVMF, 1 TiB `pcihole64`, `<maxphysaddr mode='passthrough'/>`) showed:

- **Initramfs ordering is critical**: host `bar64-early.sh` runs `gpu_unlock`
  (`bar1_64g=1`) and `gbr_layout` across all 8 GPUs **first**, then sets
  `driver_override=vfio-pci` only on the 4 guest BDFs.
- **Guest results (stock Ubuntu `nvidia-driver-595-open`)**: all 4 guest GPUs
  enumerate as `49,140 MiB` with `64 GiB BAR1` and **full Tensor unlock intact**
  (`cuBLAS 12.1.3`: BF16 **283.7 TFLOPS**, FP16 **275.2 TFLOPS**, FP8 **388.8 TFLOPS**).
- **Guest P2P boundary**: `nvidia-smi topo -p2p r` reports `CNS` inside the VM
  (unrecognized virtual chipset); inter-GPU transfers automatically fall back to
  host memory at **~21 GB/s** (host-side 4 remaining GPUs retain native P2P `OK`).
- **Linux 7.0 KVM + AMD guest stability notes**:
  - Add **`nousershstk clearcpuid=user_shstk`** to guest GRUB (verified empty
    `shstk` in `/proc/cpuinfo` and 0 segfaults) to prevent AMD Shadow Stack
    `error 44/46` crashes in `libc.so.6` under `host-passthrough`.
  - For headless Wayland desktop guests, use `<video><model type='bochs' vram='65536'/></video>`
    (pure KMS without an extra `/dev/dri/renderD*` node) plus a Mutter udev rule
    ignoring passthrough `10de:2684` GPUs (`TAG+="mutter-device-ignore"`).
