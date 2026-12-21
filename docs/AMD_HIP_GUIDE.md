# AMD RX 9070 XT (`gfx1201`) HIP Optimization & Operations Guide

## 1. Architecture Overview

Built on top of [`1inch/1miner`](https://github.com/1inch/1miner), this backend targets **AMD RDNA 4 (`gfx1201`)** directly via **ROCm HIP** (no OpenCL translation layer).

Key files:
- **HIP Kernel**: `kernels/hip/profanity_hip.hip`
- **Rust Driver**: `crates/miner-backend/src/hip/mod.rs`
- **Build Script**: `crates/miner-backend/build.rs`
- **CPU Verification**: `crates/miner-core/src/secp256k1.rs` (`address_for_offset_variant`)
- **Result Reporting**: `crates/miner-cli/src/report.rs` (prints `Variant: 0..5`)

---

## 2. Optimization Progression

### v1 (~817 MH/s, ~288 MB VRAM)
- SoA coalesced memory layout (`4×64-bit` planes for wave32).
- Single-kernel fusion: batch inversion back-substitution + secp256k1 stepping + Keccak-256.
- Branchless Fermat inversion and lane-complementing Keccak-f[1600] with 8-zero early exit.

### v2 (~1473–1491 MH/s, ~4.1 GB VRAM, +82%)
- **`C ± j·G` dual-step**: each batch inversion produces both `C + j·G` and `C - j·G`, halving inversion overhead.
- **Native 32-bit limb arithmetic**: 18-instruction `v_add_co_ci` / `v_sub_co_ci` modular add/sub chains replacing expensive `__int128` codegen.
- **32-bit Keccak**: `v_alignbit_b32` rotations, `v_xor3_b32` parities, specialized Round 0, pruned Round 22/23 computing only the 3 lanes required for early exit.

### v3 (~1935–1952 MH/s, ~2.1 GB VRAM, +32.5% over v2 / 2.39× over v1)
1. **secp256k1 6-way symmetry (`y` negation + GLV endomorphism)**:
   - For every base point $P = (x, y) = (s + k)G$, the kernel evaluates all 6 valid points:
     - Variant `0`: $(x, y) \rightarrow +(s + k)$
     - Variant `1`: $(x, p - y) \rightarrow -(s + k)$
     - Variant `2`: $(\beta x, y) \rightarrow +\lambda(s + k)$
     - Variant `3`: $(\beta x, p - y) \rightarrow -\lambda(s + k)$
     - Variant `4`: $(\beta^2 x, y) \rightarrow +\lambda^2(s + k)$
     - Variant `5`: $(\beta^2 x, p - y) \rightarrow -\lambda^2(s + k)$
   - Uses $\beta^2 x \equiv -(\beta x + x) \pmod p$, avoiding a second `fe32_mul`!
   - Amortized EC cost drops **~4.8×** (down to 0.75 `mul` + 0.17 `sqr` per candidate address).
   - Packs `gid` (18 bits), `stepIdx` (11 bits), and `variant` (3 bits) into the existing 32-bit `foundId`.
2. **Hybrid row-chain `fe32_mul` & `fe32_reduce` (`gfx1201`)**:
   - Profiling v2's `gfx1201` assembly revealed `2,754 v_add_co_u32` + `2,665 v_add_co_ci_u32_e64` alongside `2,634 v_mad_co_u64_u32` (~3 instructions per 32×32 multiply) caused by adding both `p[i+j]` and `carry` inside the inner loop.
   - Refactoring each row to compute `t[0..8] = a[i] * b` first and then accumulate into `p[i..i+8]` with a single native 9-limb `v_add_co_u32` / `v_add_co_ci_u32` carry chain cut `fe32_mul` runtime by **21.7%** (`10.143 ms → 7.946 ms`).
   - Karatsuba 256×256 (`7.949 ms`) tied hybrid schoolbook (`7.946 ms`), so the simpler, lower-register hybrid schoolbook was kept.
3. **Keccak-f[1600] unrolling & register tuning**:
   - Isolated pure-Keccak roofline benchmarks on `gfx1201` (no EC math):
     - Standard (no lane-comp), unroll 4: `1786.6 MH/s`
     - Lane-complemented, unroll 1: `1988.7 MH/s` (`2107.2 MH/s` with R0/R22/R23 pruning)
     - Lane-complemented, unroll 3: `2042.8 MH/s` (`2242.9 MH/s` with R0/R22/R23 pruning)
     - Lane-complemented, full unroll: `2175.2 MH/s` (in small standalone kernel)
   - Inside the full fused kernel, `#pragma unroll 3` was fastest (`1951.6 MH/s` vs `1888.2 MH/s` full unroll due to L1 I-cache pressure).
   - Compacting the 6-way loop eliminated all scratch spilling (`ScratchSize: 0 bytes/lane`).
4. **2-kernel split evaluation**:
   - Tested splitting EC point generation (`k_gen_xy`: `7.39 ms`, 7.3%) from pure 6-way Keccak (`k_keccak_6way`: `94.33 ms`, 92.7%).
   - Combined split throughput was `1970–1979 MH/s`, confirming the fused v3 kernel (`1935–1952 MH/s`) is already within ~1.4% of the split prototype with lower complexity and VRAM footprint.

---

## 3. Launch Parameter Sweep (v3)

| `-i` (half-width M) | `-I` (threads N) | `-w` (block) | Measured Speed |
| :--- | :--- | :--- | :--- |
| 256 | 65536 | 128 | 1901.8 MH/s |
| 256 | 131072 | 128 | 1929.7 MH/s |
| 512 | 65536 | 128 | 1920.2 MH/s |
| **512** | **131072** | **128** | **1936.5–1951.6 MH/s (best)** |
| 512 | 131072 | 64 | 1933.0 MH/s |
| 1022 | 65536 | 128 | 1915.4 MH/s |
| 1022 | 131072 | 128 | 1931.7 MH/s |

---

## 4. Build & Operations

### Build
```bash
HIP_ARCH=gfx1201 cargo build -p miner-cli --release --no-default-features --features hip
```

### Run in background (`tmux`)
```bash
tmux new-session -d -s 1miner "./scripts/mine_example.sh"
tmux attach -t 1miner    # Detach safely with Ctrl+B then D
```

### GPU Monitoring
```bash
rocm-smi --showuse --showtemp --showpower --showclocks
rocm-smi --showmeminfo vram --showpids
```

### Optional GPU Power / Profile Tuning (requires root)
By default, AMD GPUs may boot with the `BOOTUP DEFAULT` power profile below the maximum board power limit (e.g. ~296 W vs 340 W max on RX 9070 XT):
```bash
sudo rocm-smi --setprofile 4        # COMPUTE profile
sudo rocm-smi --setpoweroverdrive 340
```

---

## 5. Offline Private Key Synthesis (All 6 Variants)

For **v3** hits, always pass the logged `Variant` (`0..5`) to `scripts/synthesize_key.py` on an offline machine:

```bash
python3 scripts/synthesize_key.py <SEED_PRIVKEY_HEX> <OFFSET_HEX> <VARIANT>
```

Constants verified on secp256k1:
- `p     = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F`
- `n     = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141`
- `beta  = 0x7ae96a2b657c07106e64479eac3434e99cf0497512f58995c1396c28719501ee`
- `lambda= 0x5363ad4cc05c30e0a5261c028812645a122e22ea20816678df02967c1b23bd72`

Always format the resulting key as 64 lowercase hex digits (`:064x`) to preserve leading zeros, and verify the imported wallet address matches the logged `Address`.
