#!/usr/bin/env bash
# Snapshot-only macOS boot through the pinned PVG Vulkan QEMU build.
set -euo pipefail

die() { echo "boot-pvg-kvm: $*" >&2; exit 2; }
[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || die 'requires Linux/aarch64'
[[ -r /dev/kvm && -w /dev/kvm ]] || die 'current user cannot access /dev/kvm'

if ! command -v llvm-dis >/dev/null; then
    for llvm_bin in /usr/lib/llvm-*/bin; do
        if [[ -x $llvm_bin/llvm-dis ]]; then
            export PATH="$llvm_bin:$PATH"
            break
        fi
    done
fi
command -v llvm-dis >/dev/null || die 'llvm-dis is unavailable; metal2vulkan cannot translate AIR'
command -v spirv-val >/dev/null || die 'spirv-val is unavailable; install spirv-tools'

checkout=${PVG_VULKAN_CHECKOUT:-$HOME/pvg-live-src/pvg-vulkan}
qemu=${PVG_QEMU_BIN:-$checkout/vendor/qemu/build/qemu-system-aarch64}
disk=${MACOS_DISK:-/macos-guest/disk.img}
aux=${MACOS_AUX:-/macos-aux/aux25f84.img}
avpbooter=${MACOS_AVPBOOTER:-/apple-vz-resources/AVPBooter.vmapple2.bin}
config=${MACOS_CONFIG:-/macos-guest/config.json}

[[ -x $qemu ]] || die "QEMU missing: $qemu (run prepare_nested_kvm.sh)"
[[ -f $disk ]] || die "disk missing: $disk"
[[ -f $aux ]] || die "AUX missing: $aux"
[[ -f $avpbooter ]] || die "AVPBooter missing: $avpbooter"
[[ -f $config ]] || die "guest config missing: $config"
[[ ! -w $disk ]] || die "refusing writable base disk: $disk"
[[ ! -w $aux ]] || die "refusing writable base AUX: $aux"
if pgrep -u "$(id -u)" -f 'qemu-system-aarch64.*pvg-macos26-snapshot' >/dev/null; then
    die 'a PVG macOS QEMU is already running'
fi

ecid=${MACOS_ECID:-$(python3 - "$config" <<'PY'
import base64, json, plistlib, sys
encoded = json.load(open(sys.argv[1], encoding="utf-8"))["ecid"]
print(plistlib.loads(base64.b64decode(encoded))["ECID"])
PY
)}
[[ $ecid =~ ^[0-9]+$ ]] || die "invalid ECID: $ecid"

run_root=${PVG_RUN_ROOT:-$HOME/pvg-live-runs}
stamp=$(date +%Y%m%d-%H%M%S)
run_dir=$run_root/$stamp
mkdir -p "$run_dir"
monitor=$run_dir/monitor.sock
qmp=$run_dir/qmp.sock
pidfile=$run_dir/qemu.pid

case ${PVG_TASK_OWNER_CENSUS:-0} in
    0) unset PVG_TASK_OWNER_ARM_FILE ;;
    1)
        export PVG_TASK_OWNER_ARM_FILE="$run_dir/task-owner.armed"
        rm -f "$PVG_TASK_OWNER_ARM_FILE"
        ;;
    *) die 'PVG_TASK_OWNER_CENSUS must be exactly 0 or 1' ;;
esac
task_owner_channels=${PVG_TASK_OWNER_CHANNELS:-3}
if [[ ! $task_owner_channels =~ ^([1-9]|[12][0-9]|3[01])(,([1-9]|[12][0-9]|3[01]))*$ ]]; then
    die 'PVG_TASK_OWNER_CHANNELS must be comma-separated child channels 1 through 31'
fi
export PVG_TASK_OWNER_CHANNELS=$task_owner_channels

case ${PVG_M2V_FAILURE_REPRO:-0} in
    0) unset PVG_VULKAN_M2V_REPRO_DIR ;;
    1)
        export PVG_VULKAN_M2V_REPRO_DIR="$run_dir/m2v-repros"
        mkdir -p "$PVG_VULKAN_M2V_REPRO_DIR"
        ;;
    *) die 'PVG_M2V_FAILURE_REPRO must be exactly 0 or 1' ;;
esac

stat -c 'disk_before size=%s mtime=%Y inode=%i' "$disk" > "$run_dir/base-stat.txt"
stat -c 'aux_before size=%s mtime=%Y inode=%i' "$aux" >> "$run_dir/base-stat.txt"
stat -Lc '%s:%Y:%i' "$disk" > "$run_dir/disk-before.id"
stat -Lc '%s:%Y:%i' "$aux" > "$run_dir/aux-before.id"

export VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/lvp_icd.json}
[[ -f $VK_ICD_FILENAMES ]] || die "lavapipe ICD missing: $VK_ICD_FILENAMES"

macos_ram=${MACOS_RAM:-8G}
ram_args=(-m "$macos_ram")
macos_cpus=${MACOS_CPUS:-1}
[[ $macos_cpus =~ ^[1-8]$ ]] || die 'MACOS_CPUS must be an integer from 1 through 8'
kvm_cpu=${PVG_KVM_CPU:-host}
[[ -n $kvm_cpu ]] || die 'PVG_KVM_CPU must not be empty'
hugepage_ram=${PVG_HUGEPAGE_RAM:-1}
hugepage_resize=${PVG_HUGEPAGE_RESIZE:-0}
hugepage_pages=0
case $hugepage_ram in
    0) ;;
    1)
        hugepage_path=${PVG_HUGEPAGE_PATH:-/dev/hugepages}
        # Provisioning applies this on a freshly created VM. Existing Lima
        # instances do not replay changed provisioning blocks, so repair only
        # the mount's access mode when hugetlbfs is present but still root-only.
        if [[ -d $hugepage_path && ! -w $hugepage_path ]] && command -v sudo >/dev/null; then
            sudo chmod 1777 "$hugepage_path"
        fi
        [[ -d $hugepage_path && -w $hugepage_path ]] ||
            die "hugetlbfs path is unavailable or unwritable: $hugepage_path"
        case $hugepage_resize in
            0) ;;
            1)
                case $macos_ram in
                    *[Gg])
                        [[ ${macos_ram%[Gg]} =~ ^[1-9][0-9]*$ ]] ||
                            die 'PVG_HUGEPAGE_RESIZE requires integer MACOS_RAM in G or M'
                        ram_kib=$(( ${macos_ram%[Gg]} * 1024 * 1024 ))
                        ;;
                    *[Mm])
                        [[ ${macos_ram%[Mm]} =~ ^[1-9][0-9]*$ ]] ||
                            die 'PVG_HUGEPAGE_RESIZE requires integer MACOS_RAM in G or M'
                        ram_kib=$(( ${macos_ram%[Mm]} * 1024 ))
                        ;;
                    *) die 'PVG_HUGEPAGE_RESIZE requires integer MACOS_RAM in G or M' ;;
                esac
                hugepage_kib=$(awk '/Hugepagesize:/{print $2; exit}' /proc/meminfo)
                [[ $hugepage_kib =~ ^[1-9][0-9]*$ ]] ||
                    die 'could not read Hugepagesize from /proc/meminfo'
                hugepage_pages=$(( (ram_kib + hugepage_kib - 1) / hugepage_kib ))
                command -v sudo >/dev/null ||
                    die 'PVG_HUGEPAGE_RESIZE requires sudo'
                sudo sysctl -w "vm.nr_hugepages=$hugepage_pages" >/dev/null
                hugepage_total=$(awk '/HugePages_Total:/{print $2; exit}' /proc/meminfo)
                hugepage_free=$(awk '/HugePages_Free:/{print $2; exit}' /proc/meminfo)
                [[ $hugepage_total == "$hugepage_pages" && $hugepage_free == "$hugepage_pages" ]] ||
                    die "could not establish an unused exact hugepage pool: need=$hugepage_pages total=$hugepage_total free=$hugepage_free"
                ;;
            *) die 'PVG_HUGEPAGE_RESIZE must be exactly 0 or 1' ;;
        esac
        if ((hugepage_pages == 0)); then
            hugepage_pages=$(awk '/HugePages_Total:/{print $2; exit}' /proc/meminfo)
        fi
        ram_args+=(-mem-path "$hugepage_path" -mem-prealloc)
        ;;
    *) die 'PVG_HUGEPAGE_RAM must be exactly 0 or 1' ;;
esac
if [[ $hugepage_ram == 0 && $hugepage_resize != 0 ]]; then
    die 'PVG_HUGEPAGE_RESIZE=1 requires PVG_HUGEPAGE_RAM=1'
fi

default_device_args=()
case ${PVG_NODEFAULTS:-0} in
    0) ;;
    1) default_device_args=(-nodefaults) ;;
    *) die 'PVG_NODEFAULTS must be exactly 0 or 1' ;;
esac

input_device_args=()
case ${PVG_USB_INPUT:-0} in
    0) ;;
    1)
        input_device_args=(
            -device qemu-xhci,id=pvg-input-xhci
            -device usb-kbd,bus=pvg-input-xhci.0
            -device usb-tablet,bus=pvg-input-xhci.0
        )
        ;;
    *) die 'PVG_USB_INPUT must be exactly 0 or 1' ;;
esac

network_args=()
case ${PVG_USERNET:-0} in
    0) network_args=(-nic none) ;;
    1)
        command -v passt >/dev/null ||
            die 'PVG_USERNET=1 requires passt (install the passt package)'
        network_args=(
            -netdev passt,id=pvg-usernet
            -device virtio-net-pci,netdev=pvg-usernet,romfile=
        )
        ;;
    *) die 'PVG_USERNET must be exactly 0 or 1' ;;
esac

trace_arg=()
if [[ ${PVG_MMIO_TRACE:-0} == 1 ]]; then
    trace_arg=(-trace "enable=pvg_vulkan_mmio_*,file=$run_dir/pvg-mmio.trace")
fi

case ${PVG_APFS_UNENC_PATCH:-0} in
    0) unset VMAPPLE_APFS_UNENC_PATCH ;;
    1) export VMAPPLE_APFS_UNENC_PATCH=1 ;;
    *) die 'PVG_APFS_UNENC_PATCH must be exactly 0 or 1' ;;
esac

case ${PVG_TAHOE_PROTOCOL_ECHO:-0} in
    0) unset PVG_VULKAN_TAHOE_PROTOCOL_ECHO ;;
    1) export PVG_VULKAN_TAHOE_PROTOCOL_ECHO=1 ;;
    *) die 'PVG_TAHOE_PROTOCOL_ECHO must be exactly 0 or 1' ;;
esac

case ${PVG_TAHOE_EAGER_DEVICE:-0} in
    0) unset PVG_VULKAN_TAHOE_EAGER_DEVICE ;;
    1) export PVG_VULKAN_TAHOE_EAGER_DEVICE=1 ;;
    *) die 'PVG_TAHOE_EAGER_DEVICE must be exactly 0 or 1' ;;
esac

case ${PVG_DISPLAY_COMPAT_PROFILE:-0} in
    0) unset PVG_VULKAN_DISPLAY_COMPAT_PROFILE ;;
    1) export PVG_VULKAN_DISPLAY_COMPAT_PROFILE=1 ;;
    *) die 'PVG_DISPLAY_COMPAT_PROFILE must be exactly 0 or 1' ;;
esac

case ${PVG_TAHOE_ORACLE_CAPS_AB:-0} in
    0) unset PVG_VULKAN_TAHOE_ORACLE_CAPS_AB ;;
    1) export PVG_VULKAN_TAHOE_ORACLE_CAPS_AB=1 ;;
    *) die 'PVG_TAHOE_ORACLE_CAPS_AB must be exactly 0 or 1' ;;
esac

case ${PVG_TAHOE_NATIVE_CAPS_AB:-0} in
    0) unset PVG_VULKAN_TAHOE_NATIVE_CAPS_AB ;;
    1) export PVG_VULKAN_TAHOE_NATIVE_CAPS_AB=1 ;;
    *) die 'PVG_TAHOE_NATIVE_CAPS_AB must be exactly 0 or 1' ;;
esac

case ${PVG_TAHOE_LEGACY_VBL_AB:-0} in
    0) unset PVG_VULKAN_TAHOE_LEGACY_VBL_AB ;;
    1) export PVG_VULKAN_TAHOE_LEGACY_VBL_AB=1 ;;
    *) die 'PVG_TAHOE_LEGACY_VBL_AB must be exactly 0 or 1' ;;
esac

case ${PVG_TAHOE_MAPPER_XREG_CENSUS:-0} in
    0) unset PVG_VULKAN_TAHOE_MAPPER_XREG_CENSUS ;;
    1) export PVG_VULKAN_TAHOE_MAPPER_XREG_CENSUS=1 ;;
    *) die 'PVG_TAHOE_MAPPER_XREG_CENSUS must be exactly 0 or 1' ;;
esac

case ${PVG_TAHOE_MAPPER_XREG_REMAP:-0} in
    0) unset PVG_VULKAN_TAHOE_MAPPER_XREG_REMAP ;;
    1) export PVG_VULKAN_TAHOE_MAPPER_XREG_REMAP=1 ;;
    *) die 'PVG_TAHOE_MAPPER_XREG_REMAP must be exactly 0 or 1' ;;
esac

case ${PVG_TAHOE_MAPPER_LAYOUT:-0} in
    0) unset PVG_VULKAN_TAHOE_MAPPER_LAYOUT ;;
    1) export PVG_VULKAN_TAHOE_MAPPER_LAYOUT=1 ;;
    *) die 'PVG_TAHOE_MAPPER_LAYOUT must be exactly 0 or 1' ;;
esac

case ${PVG_TAHOE_TYPE9_CENSUS:-0} in
    0) unset PVG_VULKAN_TAHOE_TYPE9_CENSUS ;;
    1) export PVG_VULKAN_TAHOE_TYPE9_CENSUS=1 ;;
    *) die 'PVG_TAHOE_TYPE9_CENSUS must be exactly 0 or 1' ;;
esac

case ${PVG_DRAW_LOG:-0} in
    0) unset PVG_VULKAN_DRAW_LOG ;;
    1) export PVG_VULKAN_DRAW_LOG=1 ;;
    *) die 'PVG_DRAW_LOG must be exactly 0 or 1' ;;
esac

case ${PVG_GUEST_IMPORT:-auto} in
    auto) unset PVG_VULKAN_GUEST_IMPORT ;;
    on|off) export PVG_VULKAN_GUEST_IMPORT=$PVG_GUEST_IMPORT ;;
    *) die 'PVG_GUEST_IMPORT must be auto, on, or off' ;;
esac

case ${PVG_BLIT_FEEDBACK_TRACE:-0} in
    0) unset PVG_VULKAN_BLIT_FEEDBACK_TRACE ;;
    1) export PVG_VULKAN_BLIT_FEEDBACK_TRACE=1 ;;
    *) die 'PVG_BLIT_FEEDBACK_TRACE must be exactly 0 or 1' ;;
esac

if [[ -n ${PVG_GVA_STORE_CENSUS:-} ]]; then
    [[ $PVG_GVA_STORE_CENSUS =~ ^[1-9][0-9]*x[1-9][0-9]*$ ]] ||
        die 'PVG_GVA_STORE_CENSUS must be WIDTHxHEIGHT with positive integers'
    export PVG_VULKAN_GVA_STORE_CENSUS=$PVG_GVA_STORE_CENSUS
else
    unset PVG_VULKAN_GVA_STORE_CENSUS
fi

if [[ -n ${PVG_PLACEMENT_CENSUS_TASK:-} ]]; then
    [[ $PVG_PLACEMENT_CENSUS_TASK =~ ^[0-9]+$ ]] ||
        die 'PVG_PLACEMENT_CENSUS_TASK must be a nonnegative integer'
    export PVG_VULKAN_PLACEMENT_CENSUS_TASK=$PVG_PLACEMENT_CENSUS_TASK
else
    unset PVG_VULKAN_PLACEMENT_CENSUS_TASK
fi

if [[ -n ${PVG_MRT_STATE_CENSUS:-} ]]; then
    [[ $PVG_MRT_STATE_CENSUS =~ ^[1-9][0-9]*x[1-9][0-9]*$ ]] ||
        die 'PVG_MRT_STATE_CENSUS must be WIDTHxHEIGHT with positive integers'
    export PVG_VULKAN_MRT_STATE_CENSUS=$PVG_MRT_STATE_CENSUS
else
    unset PVG_VULKAN_MRT_STATE_CENSUS
fi

if [[ -n ${PVG_LAVAPIPE_THREADS:-} ]]; then
    [[ $PVG_LAVAPIPE_THREADS =~ ^[1-9][0-9]*$ ]] ||
        die 'PVG_LAVAPIPE_THREADS must be a positive integer'
    export LP_NUM_THREADS=$PVG_LAVAPIPE_THREADS
else
    unset LP_NUM_THREADS
fi

# A selected draw capture is private run evidence, never a repository input.
# The runtime receives the run-local destination so a boot cannot overwrite a
# prior fixture or leave guest material in a shared scratch name.
[[ ${PVG_DRAW_TIMELINE:-0} =~ ^[01]$ ]] ||
    die 'PVG_DRAW_TIMELINE must be 0 or 1'
if [[ ${PVG_DRAW_TIMELINE:-0} == 1 ]]; then
    PVG_DRAW_CAPTURE_ARMED=1
fi
if [[ -n ${PVG_DRAW_CAPTURE:-} || ${PVG_DRAW_TIMELINE:-0} == 1 ]]; then
    if [[ -n ${PVG_DRAW_CAPTURE:-} ]]; then
        export PVG_VULKAN_DRAW_CAPTURE=$PVG_DRAW_CAPTURE
    else
        unset PVG_VULKAN_DRAW_CAPTURE
    fi
    export PVG_VULKAN_DRAW_CAPTURE_DIR="$run_dir/exact-draws"
    mkdir -p "$PVG_VULKAN_DRAW_CAPTURE_DIR"
    [[ ${PVG_DRAW_CAPTURE_ARMED:-0} =~ ^[01]$ ]] ||
        die 'PVG_DRAW_CAPTURE_ARMED must be 0 or 1'
    if [[ ${PVG_DRAW_CAPTURE_ARMED:-0} == 1 ]]; then
        export PVG_VULKAN_DRAW_CAPTURE_ARM_FILE="$PVG_VULKAN_DRAW_CAPTURE_DIR/.armed"
        rm -f "$PVG_VULKAN_DRAW_CAPTURE_ARM_FILE"
    else
        unset PVG_VULKAN_DRAW_CAPTURE_ARM_FILE
    fi
    if [[ -n ${PVG_DRAW_CAPTURE_TARGET_MIN:-} ]]; then
        [[ $PVG_DRAW_CAPTURE_TARGET_MIN =~ ^[1-9][0-9]*x[1-9][0-9]*$ ]] ||
            die 'PVG_DRAW_CAPTURE_TARGET_MIN must be WIDTHxHEIGHT with positive integers'
        export PVG_VULKAN_DRAW_CAPTURE_TARGET_MIN=$PVG_DRAW_CAPTURE_TARGET_MIN
    else
        unset PVG_VULKAN_DRAW_CAPTURE_TARGET_MIN
    fi
    if [[ -n ${PVG_DRAW_CAPTURE_SCISSOR_MIN:-} ]]; then
        [[ $PVG_DRAW_CAPTURE_SCISSOR_MIN =~ ^[1-9][0-9]*x[1-9][0-9]*$ ]] ||
            die 'PVG_DRAW_CAPTURE_SCISSOR_MIN must be WIDTHxHEIGHT with positive integers'
        export PVG_VULKAN_DRAW_CAPTURE_SCISSOR_MIN=$PVG_DRAW_CAPTURE_SCISSOR_MIN
    else
        unset PVG_VULKAN_DRAW_CAPTURE_SCISSOR_MIN
    fi
    if [[ -n ${PVG_DRAW_CAPTURE_ROI:-} ]]; then
        [[ $PVG_DRAW_CAPTURE_ROI =~ ^[0-9]+,[0-9]+,[1-9][0-9]*,[1-9][0-9]*$ ]] ||
            die 'PVG_DRAW_CAPTURE_ROI must be X,Y,WIDTH,HEIGHT with positive extents'
        export PVG_VULKAN_DRAW_CAPTURE_ROI=$PVG_DRAW_CAPTURE_ROI
    else
        unset PVG_VULKAN_DRAW_CAPTURE_ROI
    fi
    if [[ -n ${PVG_DRAW_CAPTURE_FRAGMENT_AIR_BYTES:-} ]]; then
        [[ $PVG_DRAW_CAPTURE_FRAGMENT_AIR_BYTES =~ ^[1-9][0-9]*$ ]] ||
            die 'PVG_DRAW_CAPTURE_FRAGMENT_AIR_BYTES must be a positive integer'
        export PVG_VULKAN_DRAW_CAPTURE_FRAGMENT_AIR_BYTES=$PVG_DRAW_CAPTURE_FRAGMENT_AIR_BYTES
    else
        unset PVG_VULKAN_DRAW_CAPTURE_FRAGMENT_AIR_BYTES
    fi
    if [[ -n ${PVG_DRAW_CAPTURE_SAMPLE:-} ]]; then
        export PVG_VULKAN_DRAW_CAPTURE_SAMPLE=$PVG_DRAW_CAPTURE_SAMPLE
    else
        unset PVG_VULKAN_DRAW_CAPTURE_SAMPLE
    fi
    [[ ${PVG_DRAW_CAPTURE_SAMPLE_NONZERO:-0} =~ ^[01]$ ]] ||
        die 'PVG_DRAW_CAPTURE_SAMPLE_NONZERO must be 0 or 1'
    export PVG_VULKAN_DRAW_CAPTURE_SAMPLE_NONZERO=${PVG_DRAW_CAPTURE_SAMPLE_NONZERO:-0}
    if [[ -n ${PVG_DRAW_CAPTURE_VERTICES:-} ]]; then
        [[ $PVG_DRAW_CAPTURE_VERTICES =~ ^[0-9]+$ ]] ||
            die 'PVG_DRAW_CAPTURE_VERTICES must be a non-negative integer'
        export PVG_VULKAN_DRAW_CAPTURE_VERTICES=$PVG_DRAW_CAPTURE_VERTICES
    else
        unset PVG_VULKAN_DRAW_CAPTURE_VERTICES
    fi
    if [[ -n ${PVG_DRAW_CAPTURE_SEED_RGBA:-} ]]; then
        [[ $PVG_DRAW_CAPTURE_SEED_RGBA =~ ^[0-9]+,[0-9]+,[0-9]+,[0-9]+$ ]] ||
            die 'PVG_DRAW_CAPTURE_SEED_RGBA must be R,G,B,A decimal bytes'
        export PVG_VULKAN_DRAW_CAPTURE_SEED_RGBA=$PVG_DRAW_CAPTURE_SEED_RGBA
    else
        unset PVG_VULKAN_DRAW_CAPTURE_SEED_RGBA
    fi
    for capture_count in ATTRIBUTES IMAGES; do
        capture_name=PVG_DRAW_CAPTURE_$capture_count
        runtime_name=PVG_VULKAN_DRAW_CAPTURE_$capture_count
        capture_value=${!capture_name:-}
        if [[ -n $capture_value ]]; then
            [[ $capture_value =~ ^[0-9]+$ ]] ||
                die "$capture_name must be a non-negative integer"
            export "$runtime_name=$capture_value"
        else
            unset "$runtime_name"
        fi
    done
    [[ ${PVG_DRAW_CAPTURE_RESIDENT_SEED:-1} =~ ^[01]$ ]] ||
        die 'PVG_DRAW_CAPTURE_RESIDENT_SEED must be 0 or 1'
    export PVG_VULKAN_DRAW_CAPTURE_RESIDENT_SEED=${PVG_DRAW_CAPTURE_RESIDENT_SEED:-1}
    [[ ${PVG_DRAW_CAPTURE_SKIP:-0} =~ ^[0-9]+$ ]] ||
        die 'PVG_DRAW_CAPTURE_SKIP must be a non-negative integer'
    export PVG_VULKAN_DRAW_CAPTURE_SKIP=${PVG_DRAW_CAPTURE_SKIP:-0}
    [[ ${PVG_DRAW_CAPTURE_MAX:-4} =~ ^[0-9]+$ ]] ||
        die 'PVG_DRAW_CAPTURE_MAX must be a non-negative integer'
    export PVG_VULKAN_DRAW_CAPTURE_MAX=${PVG_DRAW_CAPTURE_MAX:-4}
else
    unset PVG_VULKAN_DRAW_CAPTURE PVG_VULKAN_DRAW_CAPTURE_DIR
    unset PVG_VULKAN_DRAW_CAPTURE_ARM_FILE
    unset PVG_VULKAN_DRAW_CAPTURE_TARGET_MIN
    unset PVG_VULKAN_DRAW_CAPTURE_SCISSOR_MIN
    unset PVG_VULKAN_DRAW_CAPTURE_ROI
    unset PVG_VULKAN_DRAW_CAPTURE_FRAGMENT_AIR_BYTES
    unset PVG_VULKAN_DRAW_CAPTURE_SAMPLE PVG_VULKAN_DRAW_CAPTURE_SAMPLE_NONZERO
    unset PVG_VULKAN_DRAW_CAPTURE_VERTICES
    unset PVG_VULKAN_DRAW_CAPTURE_SEED_RGBA PVG_VULKAN_DRAW_CAPTURE_ATTRIBUTES
    unset PVG_VULKAN_DRAW_CAPTURE_IMAGES PVG_VULKAN_DRAW_CAPTURE_RESIDENT_SEED
    unset PVG_VULKAN_DRAW_CAPTURE_SKIP
    unset PVG_VULKAN_DRAW_CAPTURE_MAX
fi

# A selected compute capture is the pre-dispatch analogue of the draw fixture.
# Geometry selectors stay stable when the guest allocates different object ids
# across boots, and every captured request remains inside its owning run.
if [[ -n ${PVG_COMPUTE_CAPTURE:-} ]]; then
    [[ $PVG_COMPUTE_CAPTURE =~ ^([0-9]+|tile|spv-bytes:[0-9]+|storage:[0-9]+x[0-9]+)$ ]] ||
        die 'PVG_COMPUTE_CAPTURE must be PIPE, tile, spv-bytes:BYTES, or storage:WIDTHxHEIGHT'
    [[ ${PVG_COMPUTE_CAPTURE_MAX:-1} =~ ^[1-9][0-9]*$ ]] ||
        die 'PVG_COMPUTE_CAPTURE_MAX must be a positive integer'
    [[ ${PVG_COMPUTE_CAPTURE_ARMED:-0} =~ ^[01]$ ]] ||
        die 'PVG_COMPUTE_CAPTURE_ARMED must be 0 or 1'
    export PVG_VULKAN_COMPUTE_CAPTURE_PIPE=$PVG_COMPUTE_CAPTURE
    export PVG_VULKAN_COMPUTE_CAPTURE_MAX=${PVG_COMPUTE_CAPTURE_MAX:-1}
    export PVG_VULKAN_COMPUTE_CAPTURE_DIR="$run_dir/exact-compute"
    mkdir -p "$PVG_VULKAN_COMPUTE_CAPTURE_DIR"
    if [[ ${PVG_COMPUTE_CAPTURE_ARMED:-0} == 1 ]]; then
        export PVG_VULKAN_COMPUTE_CAPTURE_ARM_FILE="$PVG_VULKAN_COMPUTE_CAPTURE_DIR/.armed"
    else
        unset PVG_VULKAN_COMPUTE_CAPTURE_ARM_FILE
    fi
else
    unset PVG_VULKAN_COMPUTE_CAPTURE_PIPE PVG_VULKAN_COMPUTE_CAPTURE_MAX
    unset PVG_VULKAN_COMPUTE_CAPTURE_DIR PVG_VULKAN_COMPUTE_CAPTURE_ARM_FILE
fi

# Optional full backing capture for one sampled compute texture class. The
# ordinary exact fixture keeps only tight texels; this retains other planes and
# allocation tail bytes needed to resolve a format/layout question offline.
if [[ -n ${PVG_COMPUTE_SOURCE_CAPTURE:-} ]]; then
    [[ $PVG_COMPUTE_SOURCE_CAPTURE =~ ^[0-9]+x[0-9]+@0x[0-9a-fA-F]+$ ]] ||
        die 'PVG_COMPUTE_SOURCE_CAPTURE must be WIDTHxHEIGHT@0xFORMAT'
    [[ ${PVG_COMPUTE_SOURCE_CAPTURE_MAX:-8} =~ ^[1-9][0-9]*$ ]] ||
        die 'PVG_COMPUTE_SOURCE_CAPTURE_MAX must be a positive integer'
    export PVG_VULKAN_COMPUTE_SOURCE_CAPTURE=$PVG_COMPUTE_SOURCE_CAPTURE
    export PVG_VULKAN_COMPUTE_SOURCE_CAPTURE_MAX=${PVG_COMPUTE_SOURCE_CAPTURE_MAX:-8}
    export PVG_VULKAN_COMPUTE_SOURCE_CAPTURE_DIR="$run_dir/source-mappings"
    mkdir -p "$PVG_VULKAN_COMPUTE_SOURCE_CAPTURE_DIR"
else
    unset PVG_VULKAN_COMPUTE_SOURCE_CAPTURE PVG_VULKAN_COMPUTE_SOURCE_CAPTURE_MAX
    unset PVG_VULKAN_COMPUTE_SOURCE_CAPTURE_DIR
fi

# PVG currently writes its structured diagnostics to fixed /tmp names. Make
# those names point into this run before QEMU starts so evidence cannot mix
# across boots and the first-content watcher follows the authoritative stream.
for pvg_log_name in pvg-vulkan-fail.log pvg-vulkan-draw.log; do
    pvg_log_path=/tmp/$pvg_log_name
    if [[ -L $pvg_log_path ]]; then
        rm -f "$pvg_log_path"
    elif [[ -e $pvg_log_path ]]; then
        mv "$pvg_log_path" "$run_dir/preexisting-$pvg_log_name"
    fi
    : > "$run_dir/$pvg_log_name"
    ln -s "$run_dir/$pvg_log_name" "$pvg_log_path"
done
cleanup_pvg_log_links() {
    for pvg_log_name in pvg-vulkan-fail.log pvg-vulkan-draw.log; do
        pvg_log_path=/tmp/$pvg_log_name
        if [[ -L $pvg_log_path && $(readlink -f "$pvg_log_path") == "$run_dir/$pvg_log_name" ]]; then
            rm -f "$pvg_log_path"
        fi
    done
}
trap cleanup_pvg_log_links EXIT

"$qemu" \
    -name pvg-macos26-snapshot \
    -L "${PVG_QEMU_DATA_DIR:-/usr/share/qemu}" \
    -accel kvm -cpu "$kvm_cpu" -smp "$macos_cpus" "${ram_args[@]}" \
    "${default_device_args[@]}" \
    "${input_device_args[@]}" \
    -M "vmapple,uuid=$ecid,gfx-device=pvg-vulkan-mmio" \
    -bios "$avpbooter" \
    -drive "file=$aux,if=pflash,format=raw" \
    -drive "file=$disk,if=pflash,format=raw" \
    -drive "file=$aux,if=none,id=aux,format=raw" \
    -drive "file=$disk,if=none,id=root,format=raw" \
    -device vmapple-virtio-blk-pci,variant=aux,drive=aux \
    -device vmapple-virtio-blk-pci,variant=root,drive=root \
    "${network_args[@]}" -snapshot \
    -display vnc=127.0.0.1:0 \
    -serial "file:$run_dir/serial.log" \
    -monitor "unix:$monitor,server=on,wait=off" \
    -qmp "unix:$qmp,server=on,wait=off" \
    "${trace_arg[@]}" \
    -pidfile "$pidfile" -daemonize -D "$run_dir/qemu.log"
trap - EXIT

pid=$(cat "$pidfile")
printf 'run_dir=%s\npid=%s\necid=%s\nmacos_ram=%s\nmacos_cpus=%s\nkvm_cpu=%s\nhugepage_ram=%s\nhugepage_resize=%s\nhugepage_pages=%s\nnodefaults=%s\nusb_input=%s\nusernet=%s\napfs_unenc_patch=%s\ntahoe_protocol_echo=%s\ntahoe_eager_device=%s\ndisplay_compat_profile=%s\ntahoe_oracle_caps_ab=%s\ntahoe_native_caps_ab=%s\ntahoe_legacy_vbl_ab=%s\ntahoe_mapper_xreg_census=%s\ntahoe_mapper_xreg_remap=%s\ntahoe_mapper_layout=%s\ntahoe_type9_census=%s\ndraw_log=%s\nguest_import=%s\nblit_feedback_trace=%s\ngva_store_census=%s\nplacement_census_task=%s\ntask_owner_census=%s\ntask_owner_arm_file=%s\ntask_owner_channels=%s\nmrt_state_census=%s\nlavapipe_threads=%s\nm2v_failure_repro=%s\ndraw_capture=%s\ndraw_timeline=%s\ndraw_capture_armed=%s\ndraw_capture_target_min=%s\ndraw_capture_scissor_min=%s\ndraw_capture_roi=%s\ndraw_capture_fragment_air_bytes=%s\ndraw_capture_sample=%s\ndraw_capture_sample_nonzero=%s\ndraw_capture_vertices=%s\ndraw_capture_seed_rgba=%s\ndraw_capture_attributes=%s\ndraw_capture_images=%s\ndraw_capture_resident_seed=%s\ndraw_capture_skip=%s\ndraw_capture_max=%s\ncompute_capture=%s\ncompute_capture_max=%s\ncompute_capture_armed=%s\ncompute_source_capture=%s\ncompute_source_capture_max=%s\n' \
    "$run_dir" "$pid" "$ecid" "$macos_ram" "$macos_cpus" "$kvm_cpu" "$hugepage_ram" \
    "$hugepage_resize" "$hugepage_pages" \
    "${PVG_NODEFAULTS:-0}" \
    "${PVG_USB_INPUT:-0}" \
    "${PVG_USERNET:-0}" \
    "${PVG_APFS_UNENC_PATCH:-0}" \
    "${PVG_TAHOE_PROTOCOL_ECHO:-0}" "${PVG_TAHOE_EAGER_DEVICE:-0}" \
    "${PVG_DISPLAY_COMPAT_PROFILE:-0}" \
    "${PVG_TAHOE_ORACLE_CAPS_AB:-0}" \
    "${PVG_TAHOE_NATIVE_CAPS_AB:-0}" \
    "${PVG_TAHOE_LEGACY_VBL_AB:-0}" \
    "${PVG_TAHOE_MAPPER_XREG_CENSUS:-0}" \
    "${PVG_TAHOE_MAPPER_XREG_REMAP:-0}" \
    "${PVG_TAHOE_MAPPER_LAYOUT:-0}" \
    "${PVG_TAHOE_TYPE9_CENSUS:-0}" \
    "${PVG_DRAW_LOG:-0}" \
    "${PVG_GUEST_IMPORT:-auto}" \
    "${PVG_BLIT_FEEDBACK_TRACE:-0}" \
    "${PVG_GVA_STORE_CENSUS:-}" \
    "${PVG_PLACEMENT_CENSUS_TASK:-}" \
    "${PVG_TASK_OWNER_CENSUS:-0}" \
    "${PVG_TASK_OWNER_ARM_FILE:-}" \
    "$PVG_TASK_OWNER_CHANNELS" \
    "${PVG_MRT_STATE_CENSUS:-}" \
    "${PVG_LAVAPIPE_THREADS:-}" \
    "${PVG_M2V_FAILURE_REPRO:-0}" \
    "${PVG_DRAW_CAPTURE:-}" \
    "${PVG_DRAW_TIMELINE:-0}" \
    "${PVG_DRAW_CAPTURE_ARMED:-0}" \
    "${PVG_DRAW_CAPTURE_TARGET_MIN:-}" \
    "${PVG_DRAW_CAPTURE_SCISSOR_MIN:-}" \
    "${PVG_DRAW_CAPTURE_ROI:-}" \
    "${PVG_DRAW_CAPTURE_FRAGMENT_AIR_BYTES:-}" \
    "${PVG_DRAW_CAPTURE_SAMPLE:-}" \
    "${PVG_DRAW_CAPTURE_SAMPLE_NONZERO:-0}" \
    "${PVG_DRAW_CAPTURE_VERTICES:-}" \
    "${PVG_DRAW_CAPTURE_SEED_RGBA:-}" \
    "${PVG_DRAW_CAPTURE_ATTRIBUTES:-}" \
    "${PVG_DRAW_CAPTURE_IMAGES:-}" \
    "${PVG_DRAW_CAPTURE_RESIDENT_SEED:-1}" \
    "${PVG_DRAW_CAPTURE_SKIP:-0}" \
    "${PVG_DRAW_CAPTURE_MAX:-}" \
    "${PVG_COMPUTE_CAPTURE:-}" \
    "${PVG_COMPUTE_CAPTURE_MAX:-}" \
    "${PVG_COMPUTE_CAPTURE_ARMED:-0}" \
    "${PVG_COMPUTE_SOURCE_CAPTURE:-}" \
    "${PVG_COMPUTE_SOURCE_CAPTURE_MAX:-}" | tee "$run_dir/run.txt"
printf 'boot-pvg-kvm: started snapshot-only pid=%s run_dir=%s\n' "$pid" "$run_dir"
