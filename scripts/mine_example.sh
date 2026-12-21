#!/usr/bin/env bash
set -euo pipefail

# Uncompressed secp256k1 public key WITHOUT the leading "04" prefix (128 hex chars).
# NEVER put a private key on the mining machine.
PUBKEY="${PUBKEY:-YOUR_128_HEX_UNCOMPRESSED_PUBLIC_KEY_WITHOUT_04_PREFIX}"
BIN="${BIN:-./target/release/1miner}"
LOG="${LOG:-./1miner_hits.log}"
SKIP="${SKIP:-1}"

if [[ "$PUBKEY" == "YOUR_128_HEX_UNCOMPRESSED_PUBLIC_KEY_WITHOUT_04_PREFIX" ]]; then
  echo "Usage: PUBKEY=<128-hex-pubkey> $0" >&2
  exit 1
fi

{
  echo "============================================================"
  echo "Started 1miner (HIP v3 6-way GLV + hybrid mul) at $(date -Iseconds)"
  echo "Target: leading zeros (--leading 0)"
  echo "============================================================"
} >> "$LOG"

"$BIN" profanity \
  --backend hip \
  --skip "$SKIP" \
  --public-key "$PUBKEY" \
  --leading 0 \
  -i 512 -I 131072 -w 128 \
  2>&1 | tee >(tr '\r' '\n' | grep --line-buffered -E 'Score:|Error:|Measured:' | while IFS= read -r line; do
      echo "[$(date '+%F %T')] $line" >> "$LOG"
  done)
