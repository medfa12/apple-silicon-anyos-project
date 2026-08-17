#!/usr/bin/env bash
# Verify the repository-owned PVG-to-Vulkan source used by nested KVM.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/pvg_vulkan/preflight.sh

Validates the repository-owned PVG/Vulkan, AIR translator, and QEMU source
trees without fetching or modifying external source.

Environment:
  PVG_VULKAN_CARGO_CHECK=1  Also run the Linux Vulkan Rust check.
EOF
}

if [[ ${1:-} == '--help' ]]; then
    usage
    exit 0
fi
if [[ $# -ne 0 ]]; then
    usage >&2
    exit 2
fi

repo_root=$(cd "$(dirname "$0")/../.." && pwd)
pvg="$repo_root/vendor/pvg-vulkan"
translator="$repo_root/vendor/metal2vulkan"
qemu="$pvg/vendor/qemu"

require_file() {
    [[ -f $1 ]] || {
        echo "preflight: required source missing: $1" >&2
        exit 1
    }
}
require() {
    local needle=$1 file=$2
    grep -Fq -- "$needle" "$file" || {
        echo "preflight: expected seam missing: $needle ($file)" >&2
        exit 1
    }
}

require_file "$pvg/Cargo.toml"
require_file "$pvg/LICENSE"
require_file "$translator/Cargo.toml"
require_file "$translator/LICENSE"
require_file "$qemu/configure"
require_file "$qemu/LICENSE"
require_file "$qemu/dump/Kconfig"
require_file "$qemu/include/hw/firmware/smbios.h"
require_file "$qemu/ui/icons/qemu_16x16.png"
require_file "$qemu/subprojects/keycodemapdb/tools/keymap-gen"

require 'backend-vulkan' "$pvg/crates/pvg-vulkan/Cargo.toml"
require 'path = "../../../metal2vulkan"' "$pvg/crates/pvg-vulkan/Cargo.toml"
require 'MTL_FORMAT_RG16_UINT: u16 = 0x3f' "$pvg/crates/pvg-vulkan/src/contract/pixel_format.rs"
require 'TexelLayout::Rg16Uint => vk::Format::R16G16_UINT' "$pvg/crates/pvg-vulkan/src/backend/vulkan/translate/pixel.rs"
require 'draw_pipeline_descriptor_bytes' "$pvg/crates/pvg-vulkan/src/runtime/draw/mod.rs"
require 'PVG_VULKAN_TAHOE_ORACLE_CAPS_AB' "$pvg/crates/pvg-vulkan/src/runtime/drain/mod.rs"
require 'pvg-vulkan-mmio' "$qemu/hw/display/pvg-vulkan-mmio.c"
require 'vmapple' "$qemu/hw/vmapple/vmapple.c"

if grep -RIlE --exclude-dir=.git --exclude-dir=build --exclude-dir=target \
    'steel''brain|re''ims' "$pvg" "$translator" >/dev/null; then
    echo 'preflight: prohibited legacy source identity remains in vendored source' >&2
    exit 1
fi

if [[ ${PVG_VULKAN_CARGO_CHECK:-0} == 1 ]]; then
    (
        cd "$pvg"
        cargo check -p pvg-vulkan --no-default-features --features backend-vulkan,host-window
    )
fi

printf 'preflight: PASS repository-owned PVG/Vulkan source\n'
