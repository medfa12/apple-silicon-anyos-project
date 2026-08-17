#!/usr/bin/env bash
# Launch the measured snapshot-only macOS 26 profile on ARM64 Linux/KVM.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=$(cd -- "$script_dir/.." && pwd)
artifact_root=${ANYOS_ARTIFACT_ROOT:-$HOME/anyos-artifacts}

export MACOS_DISK=${MACOS_DISK:-$artifact_root/disk.img}
export MACOS_AUX=${MACOS_AUX:-$artifact_root/aux.img}
export MACOS_AVPBOOTER=${MACOS_AVPBOOTER:-$artifact_root/AVPBooter.vmapple2.bin}
export MACOS_CONFIG=${MACOS_CONFIG:-$artifact_root/config.json}
export PVG_PROJECT_ROOT=${PVG_PROJECT_ROOT:-$project_root}
export PVG_VULKAN_CHECKOUT=${PVG_VULKAN_CHECKOUT:-$HOME/pvg-live-src/pvg-vulkan}
export PVG_RUN_ROOT=${PVG_RUN_ROOT:-$HOME/pvg-live-runs}
export PVG_KVM_CPU=${PVG_KVM_CPU:-host,pmu=off}
export MACOS_RAM=${MACOS_RAM:-6G}
export MACOS_CPUS=${MACOS_CPUS:-1}
export PVG_LAVAPIPE_THREADS=${PVG_LAVAPIPE_THREADS:-2}

exec bash "$project_root/scripts/pvg_vulkan/boot_nested_kvm_accepted.sh" "$@"
