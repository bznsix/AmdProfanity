# AmdProfanity (1miner — Native AMD ROCm HIP Backend for RDNA 4)

A high-performance **native AMD ROCm HIP** backend fork of [`1inch/1miner`](https://github.com/1inch/1miner), heavily optimized for **AMD Radeon RX 9070 XT (`gfx1201` / RDNA 4)** Ethereum vanity address mining.

> **Security model**: The mining machine **only ever sees your uncompressed public key**. Your seed private key never touches the GPU or mining host. All reported hits are independently re-verified on CPU (including all 6 GLV/negation symmetry variants).

---

## Performance Benchmarks (AMD RX 9070 XT, ROCm 7.1.1)

| Version | Key Optimizations | Sustained Speed | VRAM | Speedup vs v1 |
| :--- | :--- | :--- | :--- | :--- |
| **v1** | Native HIP, SoA coalesced loads, fused batch inversion + Keccak, 64-bit field math, lane-complementing Keccak | ~817 MH/s | ~288 MB | 1.00× |
| **v2** | `C ± j·G` dual-step batch inversion, 32-bit native wave32 carry chains (`v_add/sub_co_ci`), 32-bit Keccak (`v_alignbit_b32` + `v_xor3_b32`), R0/R22/R23 pruning | ~1473–1491 MH/s | ~4.1 GB | 1.82× |
| **v3** | **6-way secp256k1 symmetry (`y` negation + GLV β, β² = −(β+1))**, **hybrid row-chain `fe32_mul` / `fe32_reduce` (+21.7% mul)**, Keccak `#pragma unroll 3`, compact zero-spill loop | **~1935–1952 MH/s** | **~2.1 GB** | **2.39×** |

Measured against an isolated pure-Keccak-256 GPU roofline (~2107–2243 MH/s with zero EC math), **v3 reaches ~90% of the hardware Keccak ceiling**.

---

## Quick Start

### 1. Build (ROCm / `hipcc` + Rust)

```bash
# Default target architecture is gfx1201 (RDNA 4); override with HIP_ARCH=<arch>
HIP_ARCH=gfx1201 cargo build -p miner-cli --release --no-default-features --features hip
```

### 2. Run

```bash
./target/release/1miner profanity \
  --backend hip \
  --skip 1 \
  --public-key "<YOUR_128_HEX_UNCOMPRESSED_PUBKEY_WITHOUT_04_PREFIX>" \
  --leading 0 \
  -i 512 -I 131072 -w 128
```

- `--skip 1`: skips an integrated GPU if device 0 is your discrete AMD GPU (adjust as needed).
- `-i 512`: half-width `M` (each thread evaluates `2*M = 1024` base EC points × 6 symmetry variants = `6144` addresses per round).
- `-I 131072`: number of threads `N`.
- `-w 128`: workgroup / block size.

See [`scripts/mine_example.sh`](scripts/mine_example.sh) for a template script with hit logging.

### 3. Expected Time to Find (`--leading 0` at ~1950 MH/s)

| Leading Zero Nibbles | Expected Average Time |
| :--- | :--- |
| 9 zeros | ~35 seconds |
| 10 zeros | ~9.4 minutes |
| 11 zeros | ~2.5 hours |
| 12 zeros | ~1.7 days |

---

## Offline Private Key Recovery (IMPORTANT: Run Offline!)

With v3's 6-way symmetry, every hit prints **both** `Offset` and `Variant` (`0..5`):

```text
Time:  2s  Score:  8  GPU0  Offset: 0x...  Variant: 4  Address: 0x00000000...
```

On an **air-gapped / trusted local machine**, synthesize the final private key with [`scripts/synthesize_key.py`](scripts/synthesize_key.py):

```bash
python3 scripts/synthesize_key.py <SEED_PRIVKEY_HEX> <OFFSET_HEX> <VARIANT_0_TO_5>
```

Or inline:

```python
seed_pk = 0xYOUR_64_HEX_SEED_PRIVATE_KEY
offset  = 0xOFFSET_FROM_LOG
variant = 0  # Variant from log (0..5); use 0 for legacy hits without Variant
n       = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
lam     = 0x5363ad4cc05c30e0a5261c028812645a122e22ea20816678df02967c1b23bd72
lam2    = (lam * lam) % n
mult    = [1, n - 1, lam, n - lam, lam2, n - lam2][variant]
print(f"{((seed_pk + offset) * mult) % n:064x}")
```

Always verify the imported wallet address matches the logged `Address` before transferring funds.

---

## Documentation & Key Files

- [`docs/AMD_HIP_GUIDE.md`](docs/AMD_HIP_GUIDE.md) — Detailed architecture, optimization log (v1 → v2 → v3), ISA analysis, parameter sweep, and ops guide.
- [`kernels/hip/profanity_hip.hip`](kernels/hip/profanity_hip.hip) — Native ROCm HIP kernel (6-way GLV + `C ± j·G` + hybrid `fe32_mul` + pruned Keccak).
- [`crates/miner-backend/src/hip/mod.rs`](crates/miner-backend/src/hip/mod.rs) — Rust HIP backend driver.
- [`crates/miner-backend/build.rs`](crates/miner-backend/build.rs) — `hipcc` static library build integration.
- [`crates/miner-core/src/secp256k1.rs`](crates/miner-core/src/secp256k1.rs) — CPU verification for all 6 variants (`address_for_offset_variant`).

## License

Based on [`1inch/1miner`](https://github.com/1inch/1miner). See [`LICENSE`](LICENSE).
