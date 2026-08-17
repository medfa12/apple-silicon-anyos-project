#!/usr/bin/env bash
# Cleanly stop one PVG snapshot run and prove its read-only bases are unchanged.
set -euo pipefail

run_dir=${1:?usage: stop_nested_kvm.sh /path/to/run-dir}
monitor=$run_dir/monitor.sock
pidfile=$run_dir/qemu.pid
disk=${MACOS_DISK:-/macos-guest/disk.img}
aux=${MACOS_AUX:-/macos-aux/aux25f84.img}

[[ -S $monitor ]] || { echo "stop-pvg-kvm: monitor missing: $monitor" >&2; exit 2; }
[[ -f $pidfile ]] || { echo "stop-pvg-kvm: pidfile missing: $pidfile" >&2; exit 2; }
pid=$(<"$pidfile")
[[ $pid =~ ^[0-9]+$ ]] || { echo "stop-pvg-kvm: invalid PID: $pid" >&2; exit 2; }

verify_base() {
    local label=$1 path=$2 identity_file=$3
    local expected actual
    [[ -f $identity_file ]] || {
        echo "stop-pvg-kvm: missing $label identity: $identity_file" >&2
        exit 2
    }
    expected=$(<"$identity_file")
    actual=$(stat -Lc '%s:%Y:%i' "$path")
    [[ $actual == "$expected" ]] || {
        echo "stop-pvg-kvm: $label base changed: expected=$expected actual=$actual" >&2
        exit 1
    }
}

verify_base disk "$disk" "$run_dir/disk-before.id"
verify_base AUX "$aux" "$run_dir/aux-before.id"

timeout 3 sh -c 'printf "quit\n" | nc -U "$1" >/dev/null' sh "$monitor" || true
for _ in $(seq 1 40); do
    if ! kill -0 "$pid" 2>/dev/null; then
        break
    fi
    sleep 0.5
done
if kill -0 "$pid" 2>/dev/null; then
    echo "stop-pvg-kvm: QEMU pid $pid did not exit after HMP quit" >&2
    exit 1
fi

verify_base disk "$disk" "$run_dir/disk-before.id"
verify_base AUX "$aux" "$run_dir/aux-before.id"
stat -c 'disk_final size=%s mtime=%Y inode=%i' "$disk" >> "$run_dir/base-stat.txt"
stat -c 'aux_final size=%s mtime=%Y inode=%i' "$aux" >> "$run_dir/base-stat.txt"
for pvg_log_name in pvg-vulkan-fail.log pvg-vulkan-draw.log; do
    pvg_log_path=/tmp/$pvg_log_name
    if [[ -L $pvg_log_path && $(readlink -f "$pvg_log_path") == "$run_dir/$pvg_log_name" ]]; then
        rm -f "$pvg_log_path"
    fi
done
printf 'stop-pvg-kvm: clean exit pid=%s; base identities unchanged\n' "$pid"
