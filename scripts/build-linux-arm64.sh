#!/usr/bin/env bash
# Build the repository-owned translator, device, and QEMU product.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=$(cd -- "$script_dir/.." && pwd)

export PVG_PROJECT_ROOT=$project_root
export PVG_VULKAN_WORKDIR=${PVG_VULKAN_WORKDIR:-$HOME/pvg-live-src}

exec bash "$project_root/scripts/pvg_vulkan/prepare_nested_kvm.sh"
