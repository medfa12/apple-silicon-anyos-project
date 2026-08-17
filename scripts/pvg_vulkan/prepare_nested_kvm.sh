#!/usr/bin/env bash
# Copy, check, and build the repository-owned PVG QEMU inside Linux/arm64.
set -euo pipefail

[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || {
    echo 'prepare-nested-kvm: requires Linux/aarch64' >&2
    exit 2
}
[[ -r /dev/kvm && -w /dev/kvm ]] || {
    echo 'prepare-nested-kvm: current user cannot access /dev/kvm' >&2
    exit 2
}
command -v cargo >/dev/null || {
    echo 'prepare-nested-kvm: cargo is unavailable (provision rustup stable)' >&2
    exit 2
}

# Ubuntu's versioned LLVM package can install only llvm-dis-N in /usr/bin,
# while metal2vulkan invokes the unversioned name. Prefer its canonical bin
# directory when the generic command is absent, and carry that PATH into QEMU.
if ! command -v llvm-dis >/dev/null; then
    for llvm_bin in /usr/lib/llvm-*/bin; do
        if [[ -x $llvm_bin/llvm-dis ]]; then
            export PATH="$llvm_bin:$PATH"
            break
        fi
    done
fi
command -v llvm-dis >/dev/null || {
    echo 'prepare-nested-kvm: llvm-dis is unavailable; metal2vulkan cannot translate AIR' >&2
    exit 2
}
command -v spirv-val >/dev/null || {
    echo 'prepare-nested-kvm: spirv-val is unavailable; install spirv-tools' >&2
    exit 2
}
pkg-config --exists nettle || {
    echo 'prepare-nested-kvm: nettle development files are unavailable; vmapple AES would be inert' >&2
    exit 2
}

repo=${PVG_PROJECT_ROOT:-/workspace}
workdir=${PVG_VULKAN_WORKDIR:-$HOME/pvg-live-src}
checkout=$workdir/pvg-vulkan
translator=$workdir/metal2vulkan

"$repo/scripts/pvg_vulkan/preflight.sh"
mkdir -p "$workdir"
rsync -a --delete --exclude=/target/ --exclude=/vendor/qemu/build/ \
    "$repo/vendor/pvg-vulkan/" "$checkout/"
rsync -a --delete --exclude=/target/ "$repo/vendor/metal2vulkan/" "$translator/"

cd "$checkout"
scripts/qemu-build/qemu-build.sh --target aarch64 --backend vulkan

qemu=$checkout/vendor/qemu/build/qemu-system-aarch64
"$qemu" -accel help | grep -qi kvm
"$qemu" -M help | grep -qi vmapple
# Do not use grep -q here: with pipefail it can close the pipe after the first
# match, make ldd exit on SIGPIPE, and turn a valid link into a false failure.
ldd "$qemu" | grep 'libnettle' >/dev/null || {
    echo 'prepare-nested-kvm: QEMU is not linked to nettle; reconfigure after installing nettle-dev' >&2
    exit 1
}
printf 'prepare-nested-kvm: PASS qemu=%s\n' "$qemu"
