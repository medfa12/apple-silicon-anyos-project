#!/usr/bin/env bash
#
# scripts/qemu-build/qemu-build.sh
#
# Configures and builds the repository-owned QEMU source into
# vendor/qemu/build/qemu-system-<arch>.
#
# Targets:
#   aarch64  — arm macOS guest rail for vm/boot-arm64.sh (macOS + HVF + Cocoa).
#              Use --backend metal for host Metal or --backend vulkan for
#              metal2vulkan through MoltenVK. Default target on Darwin.
#   x86_64   — x86 macOS guest rail for vm/boot-x86.sh. Use --backend vulkan
#              for metal2vulkan on the Linux host. Default target on Linux.
#
# The vmapple enablement is committed in the source tree, so this script does
# not clone or patch: future device work edits vendor/qemu directly. Tahoe's
# private HVF ISA mode remains an explicit, default-off local diagnostic because
# its entitlement requires a host whose SIP and AMFI policy already permits it.
#
# Product device pvg-vulkan-mmio links crates/pvg-vulkan (Cargo staticlib). Backend
# is selected at configure/build time via --backend metal|vulkan and baked into
# the binary — never a runtime env sniff inside the device.
# Metal is Apple-only; non-Apple hosts use the Vulkan backend.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
QEMU_SRC="$REPO_ROOT/vendor/qemu"
# Vulkan paths: public metal2vulkan crate + in-crate ash engine. On macOS this
# uses MoltenVK through the Vulkan loader; on Linux it uses the native ICD.
# Metal is for Darwin (or intentional host stubs on Linux). Default follows host OS.
if [ -z "${PVG_VULKAN_BACKEND:-}" ]; then
  case "$(uname -s)" in
    Darwin) PVG_VULKAN_BACKEND=metal ;;
    *)      PVG_VULKAN_BACKEND=vulkan ;;
  esac
fi
# Empty → auto: aarch64 on Darwin, x86_64 on Linux.
QEMU_TARGET="${QEMU_TARGET:-}"
# 0 (default) keeps QEMU's public HVF contract. 1 is a local Tahoe diagnostic
# on an explicitly prepared macOS host; this script never changes host policy.
PVG_HVF_PRIVATE_ISA="${PVG_HVF_PRIVATE_ISA:-0}"

echo "[qemu-build] qemu source: $QEMU_SRC"

# --- Ensure the source is present -----------------------------------------------
if [ ! -f "$QEMU_SRC/configure" ]; then
  echo "[qemu-build] ERROR: repository-owned QEMU source is missing" >&2
  exit 1
fi

cd "$QEMU_SRC"

while [ "$#" -gt 0 ]; do
  case "$1" in
    -h|--help)
      cat <<'EOF'
usage: scripts/qemu-build/qemu-build.sh [options]

Build vendor/qemu (pvg-vulkan-mmio + pvg-vulkan for the selected target/backend).

  --target aarch64|x86_64  softmmu target (default: aarch64 on Darwin, x86_64
                           on Linux). Env: QEMU_TARGET.
  --backend metal|vulkan   host GPU backend linked into pvg-vulkan-mmio.
                           Defaults by host OS. Baked at build time. Env: PVG_VULKAN_BACKEND.
                           On non-Apple hosts, metal = Rust host stubs (linkable;
                           encode Unsupported until filled in).
  --hvf-private-isa        opt into Tahoe's private HVF ISA mode on a prepared
                           macOS/aarch64 host. Default off. Env: PVG_HVF_PRIVATE_ISA=1.

Examples:
  scripts/qemu-build/qemu-build.sh
  scripts/qemu-build/qemu-build.sh --target aarch64 --backend metal
  scripts/qemu-build/qemu-build.sh --target aarch64 --backend vulkan
  scripts/qemu-build/qemu-build.sh --target aarch64 --backend vulkan --hvf-private-isa
  scripts/qemu-build/qemu-build.sh --target x86_64 --backend vulkan
EOF
      exit 0
      ;;
    --target)
      shift
      QEMU_TARGET="${1:-}"
      if [ -z "$QEMU_TARGET" ]; then
        echo "[qemu-build] ERROR: --target needs aarch64|x86_64" >&2
        exit 1
      fi
      shift
      ;;
    --target=*)
      QEMU_TARGET="${1#--target=}"
      shift
      ;;
    --backend)
      shift
      PVG_VULKAN_BACKEND="${1:-}"
      if [ -z "$PVG_VULKAN_BACKEND" ]; then
        echo "[qemu-build] ERROR: --backend needs metal|vulkan" >&2
        exit 1
      fi
      shift
      ;;
    --backend=*)
      PVG_VULKAN_BACKEND="${1#--backend=}"
      shift
      ;;
    --hvf-private-isa)
      PVG_HVF_PRIVATE_ISA=1
      shift
      ;;
    *)
      echo "[qemu-build] ERROR: unknown arg: $1" >&2
      exit 1
      ;;
  esac
done

# --- Resolve target -------------------------------------------------------------
if [ -z "$QEMU_TARGET" ]; then
  case "$(uname -s)" in
    Darwin) QEMU_TARGET=aarch64 ;;
    Linux)  QEMU_TARGET=x86_64 ;;
    *)
      echo "[qemu-build] ERROR: unknown host OS '$(uname -s)'; pass --target aarch64|x86_64" >&2
      exit 1
      ;;
  esac
fi

case "$QEMU_TARGET" in
  aarch64|x86_64) ;;
  *)
    echo "[qemu-build] ERROR: unknown target '$QEMU_TARGET' (aarch64 | x86_64)" >&2
    exit 1
    ;;
esac

case "$PVG_VULKAN_BACKEND" in
  metal|vulkan) ;;
  *)
    echo "[qemu-build] ERROR: unknown backend '$PVG_VULKAN_BACKEND' (metal | vulkan)" >&2
    exit 1
    ;;
esac

case "$PVG_HVF_PRIVATE_ISA" in
  0|1) ;;
  *)
    echo "[qemu-build] ERROR: PVG_HVF_PRIVATE_ISA must be 0 or 1" >&2
    exit 1
    ;;
esac

if [ "$PVG_HVF_PRIVATE_ISA" = 1 ] &&
   { [ "$(uname -s)" != Darwin ] || [ "$QEMU_TARGET" != aarch64 ]; }; then
  echo "[qemu-build] ERROR: --hvf-private-isa requires macOS with target aarch64" >&2
  exit 1
fi

# Three supported arms: Metal on Apple, Vulkan/MoltenVK on Apple, Vulkan/native
# on Linux. backend-metal off Apple has no Metal to call and is a compile_error!
# in crates/pvg-vulkan/src/lib.rs; catch it here so the message is about the build
# choice rather than a rustc error inside meson.
if [ "$PVG_VULKAN_BACKEND" = metal ] && [ "$(uname -s)" != Darwin ]; then
  echo "[qemu-build] ERROR: --backend metal requires macOS (no host-stub Metal arm)" >&2
  echo "[qemu-build]        use --backend vulkan on this host" >&2
  exit 1
fi

export PVG_VULKAN_BACKEND
echo "[qemu-build] target=$QEMU_TARGET"
echo "[qemu-build] PVG_VULKAN_BACKEND=$PVG_VULKAN_BACKEND (pvg-vulkan-mmio → pvg-vulkan)"
echo "[qemu-build] PVG_HVF_PRIVATE_ISA=$PVG_HVF_PRIVATE_ISA"

# aarch64 has two host accelerators: HVF/Cocoa on Darwin, KVM/headless on
# Linux. The device and Rust Vulkan core are shared between them.

# Prefer a known cargo if PATH is minimal (agent shells). Always needed: both
# targets link libpvg_vulkan.a (metal host stubs on non-Apple).
if ! command -v cargo >/dev/null 2>&1; then
  if [ -x "$HOME/.cargo/bin/cargo" ]; then
    export PATH="$HOME/.cargo/bin:$PATH"
  else
    for cargo_candidate in "$HOME"/.rustup/toolchains/*/bin/cargo; do
      if [ -x "$cargo_candidate" ]; then
        export PATH="$(dirname "$cargo_candidate"):$PATH"
        break
      fi
    done
    if ! command -v cargo >/dev/null 2>&1; then
      echo "[qemu-build] ERROR: cargo not found (needed to build pvg-vulkan)" >&2
      exit 1
    fi
  fi
fi

if [ "$QEMU_TARGET" = aarch64 ]; then
  # The vmapple enablement must be present in the checked-out source.
  grep -q '^CONFIG_VMAPPLE=y' configs/devices/aarch64-softmmu/default.mak \
    || { echo "[qemu-build] ERROR: source is missing vmapple enablement" >&2; exit 1; }
  # The portable entitlement must stay public. The default-off private build
  # selects a separate plist through Meson and never rewrites this file.
  if grep -q 'com.apple.private.hypervisor' accel/hvf/entitlements.plist; then
    echo "[qemu-build] ERROR: portable entitlement was replaced with a private one" >&2
    exit 1
  fi
fi

# --- Configure ------------------------------------------------------------------
# Target + backend choice are read at configure. If an existing build used a
# different stamp, force reconfigure.
#
# `PVG_VULKAN_COVERAGE` belongs in the stamp for the same reason the backend
# does: `hw/display/meson.build` reads it with `run_command` and turns it into a
# `--whole-archive` link argument, which is a configure-time decision. Without
# it here, a tree already configured without coverage skipped configure and
# linked no profile writer, so `scripts/runtime-dead` booted an instrumented
# staticlib whose counters nothing ever wrote out — and reported every function
# in the crate as never having run. The path and not just a flag, because a
# different clang major is a different archive.
STAMP_WANTED="${QEMU_TARGET}:${PVG_VULKAN_BACKEND}:pvg-vulkan-crates:cov=${PVG_VULKAN_COVERAGE:-off}:hvf-private-isa=${PVG_HVF_PRIVATE_ISA}"
if [ -f "build/build.ninja" ]; then
  prev=""
  if [ -f "build/qemu-build.stamp" ]; then
    prev="$(cat build/qemu-build.stamp)"
  elif [ -f "build/pvg-vulkan-backend.stamp" ]; then
    # Pre-x86 script only stamped the backend and always built aarch64.
    prev="aarch64:$(cat build/pvg-vulkan-backend.stamp)"
  fi
  if [ "$prev" != "$STAMP_WANTED" ]; then
    echo "[qemu-build] build stamp changed ($prev -> $STAMP_WANTED); reconfiguring ..."
    rm -rf build
  fi
fi

# The backend travels as a meson option and not only as an exported variable.
# Meson re-runs its build files whenever ninja finds them out of date, and that
# regeneration inherits ninja's environment rather than this script's — so a
# tree configured here for Vulkan silently became a Metal one the next time any
# meson.build changed, and the boot that followed died in twenty Rust errors
# from an Apple-only arm on a Linux host. An option is stored in the build
# directory and survives regeneration.
PVG_VULKAN_MESON_OPT="-Dpvg_vulkan_backend=$PVG_VULKAN_BACKEND"
HVF_PRIVATE_ISA_MESON_OPT="-Dhvf_private_isa=$( [ "$PVG_HVF_PRIVATE_ISA" = 1 ] && printf true || printf false )"
if [ ! -f "build/build.ninja" ]; then
  case "$QEMU_TARGET" in
    aarch64)
      if [ "$(uname -s)" = Darwin ]; then
        echo "[qemu-build] configuring (aarch64-softmmu, hvf, cocoa) ..."
        ACCEL_ARGS=(--enable-hvf --enable-cocoa)
      else
        echo "[qemu-build] configuring (aarch64-softmmu, kvm, headless) ..."
        ACCEL_ARGS=(--enable-kvm --disable-hvf --disable-cocoa)
      fi
      ./configure \
        --target-list=aarch64-softmmu \
        "${ACCEL_ARGS[@]}" \
        --disable-tcg \
        --disable-docs \
        --disable-bsd-user \
        --disable-linux-user \
        --disable-tools \
        --disable-install-blobs \
        --disable-gnutls \
        "$HVF_PRIVATE_ISA_MESON_OPT" \
        "$PVG_VULKAN_MESON_OPT"
      ;;
    x86_64)
      echo "[qemu-build] configuring (x86_64-softmmu, no hvf/cocoa) ..."
      ./configure \
        --target-list=x86_64-softmmu \
        --disable-hvf \
        --disable-cocoa \
        --disable-tcg \
        --disable-docs \
        --disable-bsd-user \
        --disable-linux-user \
        --disable-tools \
        --disable-install-blobs \
        --disable-gnutls \
        "$HVF_PRIVATE_ISA_MESON_OPT" \
        "$PVG_VULKAN_MESON_OPT"
      ;;
  esac
else
  echo "[qemu-build] already configured; skipping configure."
fi
printf '%s\n' "$STAMP_WANTED" > build/qemu-build.stamp
# Keep the legacy stamp so older tooling that only checks PVG_VULKAN_BACKEND still works.
printf '%s\n' "$PVG_VULKAN_BACKEND" > build/pvg-vulkan-backend.stamp

# --- Build ----------------------------------------------------------------------
QEMU_BIN="$QEMU_SRC/build/qemu-system-${QEMU_TARGET}"
echo "[qemu-build] building qemu-system-${QEMU_TARGET} (links pvg-vulkan / $PVG_VULKAN_BACKEND) ..."
ninja -C build "qemu-system-${QEMU_TARGET}"

# --- Verify (target-specific) ---------------------------------------------------
case "$QEMU_TARGET" in
  aarch64)
    if [ "$(uname -s)" = Darwin ]; then
      # QEMU's build signs with the selected public or private entitlement.
      echo "[qemu-build] verifying HVF signature ..."
      codesign -v "$QEMU_BIN"
      if [ "$PVG_HVF_PRIVATE_ISA" = 1 ]; then
        ENTITLEMENT_KEY=com.apple.private.hypervisor
      else
        ENTITLEMENT_KEY=com.apple.security.hypervisor
      fi
      if ! codesign -d --entitlements :- "$QEMU_BIN" 2>/dev/null | tr -d '\0' | \
           grep -q "$ENTITLEMENT_KEY"; then
        echo "[qemu-build] ERROR: qemu-system-aarch64 lacks $ENTITLEMENT_KEY" >&2
        exit 1
      fi
    elif [ ! -r /dev/kvm ] || [ ! -w /dev/kvm ]; then
      echo "[qemu-build] ERROR: current user cannot access /dev/kvm" >&2
      exit 1
    elif ! "$QEMU_BIN" -accel help 2>/dev/null | grep -qi kvm; then
      echo "[qemu-build] ERROR: Linux aarch64 binary does not expose KVM" >&2
      exit 1
    fi

    echo
    echo "[qemu-build] Success: $QEMU_BIN"
    "$QEMU_BIN" --version | head -1
    echo "[qemu-build] vmapple present:"
    "$QEMU_BIN" -M help | grep -i vmapple || { echo "  ERROR: vmapple not listed" >&2; exit 1; }
    echo "[qemu-build] backend=$PVG_VULKAN_BACKEND (gfx-device: apple-gfx-mmio | pvg-vulkan-mmio)"
    ;;
  x86_64)
    echo
    echo "[qemu-build] Success: $QEMU_BIN"
    "$QEMU_BIN" --version | head -1
    # SysBus devices are not always listed in plain `-device help`; probe type.
    if "$QEMU_BIN" -device pvg-vulkan-mmio,help >/dev/null 2>&1; then
      echo "[qemu-build] pvg-vulkan-mmio device: present (pvg-vulkan / $PVG_VULKAN_BACKEND linked)"
    else
      echo "[qemu-build] WARNING: pvg-vulkan-mmio type not registered" >&2
    fi
    if "$QEMU_BIN" -device pvg-vulkan-pci,help >/dev/null 2>&1; then
      echo "[qemu-build] pvg-vulkan-pci device: present (x86 Tahoe PCI thin shim)"
    else
      echo "[qemu-build] WARNING: pvg-vulkan-pci type not registered" >&2
    fi
    if "$QEMU_BIN" -accel help 2>/dev/null | grep -qi kvm; then
      echo "[qemu-build] kvm accel: available"
    else
      echo "[qemu-build] kvm accel: not listed (TCG-only; install/enable KVM if you need it)"
    fi
    echo "[qemu-build] backend=$PVG_VULKAN_BACKEND (pvg-vulkan staticlib linked)"
    echo "[qemu-build] for vm/boot-x86.sh: QEMU_BIN=$QEMU_BIN vm/boot-x86.sh ..."
    ;;
esac
