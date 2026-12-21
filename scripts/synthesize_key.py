#!/usr/bin/env python3
"""Offline private key synthesis for AmdProfanity (1miner HIP v3 6-way GLV).

RUN THIS ONLY ON AN OFFLINE / TRUSTED MACHINE.

Usage:
    python3 scripts/synthesize_key.py <SEED_PRIVKEY_HEX> <OFFSET_HEX> [VARIANT]

VARIANT is 0..5 as printed by 1miner HIP v3 (defaults to 0 for legacy hits).
"""

import sys

N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
LAMBDA = 0x5363ad4cc05c30e0a5261c028812645a122e22ea20816678df02967c1b23bd72
LAMBDA2 = (LAMBDA * LAMBDA) % N
MULTS = [1, N - 1, LAMBDA, N - LAMBDA, LAMBDA2, N - LAMBDA2]


def main() -> None:
    if len(sys.argv) < 3 or len(sys.argv) > 4:
        print(__doc__.strip(), file=sys.stderr)
        sys.exit(1)

    seed_pk = int(sys.argv[1], 16)
    offset = int(sys.argv[2], 16)
    variant = int(sys.argv[3]) if len(sys.argv) == 4 else 0

    if not (0 <= variant <= 5):
        print(f"Error: variant must be 0..5, got {variant}", file=sys.stderr)
        sys.exit(1)

    final_pk = ((seed_pk + offset) * MULTS[variant]) % N
    print(f"{final_pk:064x}")


if __name__ == "__main__":
    main()
