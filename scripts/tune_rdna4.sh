#!/usr/bin/env bash
set -euo pipefail

# Runtime-only AMD RDNA4 (gfx1201 / RX 9070 XT) OverDrive helper.
# Changes are written to sysfs and automatically reset to stock on reboot.
# Requires kernel parameter `amdgpu.ppfeaturemask=0xfff7ffff` (bit 0x4000 enables OD).
#
# Usage:
#   ./scripts/tune_rdna4.sh status              # Show current OD voltage/clock/power state
#   ./scripts/tune_rdna4.sh apply [MV] [WATTS]  # Default: -95 mV, 340 W (24/7 sweet spot)
#   ./scripts/tune_rdna4.sh max                 # -110 mV, 374 W (~2.10 GH/s, hotter)
#   ./scripts/tune_rdna4.sh reset               # Restore stock 0 mV / default power cap

CMD="${1:-status}"

find_card() {
  for dev in /sys/class/drm/card*/device; do
    local od="$dev/pp_od_clk_voltage"
    if [[ -f "$od" ]] && grep -q "OD_VDDGFX_OFFSET" "$od" 2>/dev/null; then
      echo "$dev"
      return 0
    fi
  done
  echo "error: no amdgpu device with OD_VDDGFX_OFFSET found." >&2
  echo "hint: add 'amdgpu.ppfeaturemask=0xfff7ffff' to GRUB_CMDLINE_LINUX_DEFAULT, run update-grub, and reboot." >&2
  exit 1
}

find_pcap() {
  local dev="$1"
  for f in "$dev"/hwmon/hwmon*/power1_cap; do
    if [[ -f "$f" ]]; then
      echo "$f"
      return 0
    fi
  done
  return 1
}

show_status() {
  local dev="$1"
  local od="$dev/pp_od_clk_voltage"
  local pcap
  pcap="$(find_pcap "$dev" || true)"
  echo "Device: $dev"
  cat "$od"
  if [[ -n "$pcap" ]]; then
    local cur def max min
    cur=$(<"$pcap")
    def=$(<"${pcap}_default")
    max=$(<"${pcap}_max")
    min=$(<"${pcap}_min")
    echo "power1_cap: $((cur / 1000000))W (default $((def / 1000000))W, range $((min / 1000000))–$((max / 1000000))W)"
  fi
}

apply_od() {
  local dev="$1"
  local mv="$2"
  local watts="$3"
  local od="$dev/pp_od_clk_voltage"
  local pcap
  pcap="$(find_pcap "$dev")" || { echo "error: power1_cap not found under $dev" >&2; exit 1; }

  if ! [[ "$mv" =~ ^-?[0-9]+$ ]] || (( mv > 0 || mv < -200 )); then
    echo "error: voltage offset must be an integer in [-200, 0] mV, got '$mv'" >&2
    exit 1
  fi
  if ! [[ "$watts" =~ ^[0-9]+$ ]]; then
    echo "error: power cap must be an integer in watts, got '$watts'" >&2
    exit 1
  fi

  local uw=$((watts * 1000000))
  local min max
  min=$(<"${pcap}_min")
  max=$(<"${pcap}_max")
  if (( uw < min || uw > max )); then
    echo "error: power cap ${watts}W outside hardware range [$((min / 1000000))W, $((max / 1000000))W]" >&2
    exit 1
  fi

  # Write via sudo bash -c so stdin stays free for sudo's password prompt.
  sudo bash -c "echo 'r' > '$od' && echo 'vo $mv' > '$od' && echo 'c' > '$od' && echo '$uw' > '$pcap'"
  show_status "$dev"
}

reset_od() {
  local dev="$1"
  local od="$dev/pp_od_clk_voltage"
  local pcap def
  pcap="$(find_pcap "$dev")" || { echo "error: power1_cap not found under $dev" >&2; exit 1; }
  def=$(<"${pcap}_default")
  sudo bash -c "echo 'r' > '$od' && echo 'c' > '$od' && echo '$def' > '$pcap'"
  show_status "$dev"
}

CARD="$(find_card)"
case "$CMD" in
  status)
    show_status "$CARD"
    ;;
  apply)
    apply_od "$CARD" "${2:--95}" "${3:-340}"
    ;;
  max)
    apply_od "$CARD" "-110" "374"
    ;;
  reset)
    reset_od "$CARD"
    ;;
  *)
    echo "Usage: $0 {status|apply [MV] [WATTS]|max|reset}" >&2
    exit 1
    ;;
esac
