#!/usr/bin/env bash
# Install the host packages used by the tested Ubuntu 24.04 ARM64 build.
set -euo pipefail

[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || {
    echo 'setup: requires Ubuntu/Linux on arm64' >&2
    exit 2
}

sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
    build-essential clang curl git libfdt-dev libglib2.0-dev \
    libpixman-1-dev libssl-dev libvulkan1 llvm mesa-vulkan-drivers \
    netcat-openbsd nettle-dev ninja-build passt pkg-config python3 \
    python3-venv qemu-system-data rsync rustup spirv-tools vulkan-tools \
    zlib1g-dev

sudo usermod -aG kvm "$(id -un)"
rustup default stable

sudo mkdir -p /dev/hugepages
if ! mountpoint -q /dev/hugepages; then
    sudo mount -t hugetlbfs none /dev/hugepages
fi
sudo chmod 1777 /dev/hugepages

printf '%s\n' \
    'setup: packages installed' \
    'setup: log out and back in if /dev/kvm is not yet writable'
