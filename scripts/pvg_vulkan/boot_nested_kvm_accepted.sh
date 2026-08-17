#!/usr/bin/env bash
# Reproduce the accepted local Tahoe render rail without restating every gate.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

export PVG_HUGEPAGE_RAM=1
export PVG_HUGEPAGE_RESIZE=${PVG_HUGEPAGE_RESIZE:-1}
export PVG_NODEFAULTS=1
export PVG_USB_INPUT=1
export MACOS_RAM=${MACOS_RAM:-6G}
export MACOS_CPUS=${MACOS_CPUS:-4}
export PVG_APFS_UNENC_PATCH=1
export PVG_TAHOE_PROTOCOL_ECHO=1
export PVG_TAHOE_EAGER_DEVICE=1
export PVG_DISPLAY_COMPAT_PROFILE=${PVG_DISPLAY_COMPAT_PROFILE:-0}
export PVG_TAHOE_ORACLE_CAPS_AB=${PVG_TAHOE_ORACLE_CAPS_AB:-0}
export PVG_TAHOE_NATIVE_CAPS_AB=${PVG_TAHOE_NATIVE_CAPS_AB:-1}
export PVG_TAHOE_LEGACY_VBL_AB=1
export PVG_TAHOE_MAPPER_XREG_CENSUS=1
export PVG_TAHOE_MAPPER_XREG_REMAP=1
export PVG_TAHOE_MAPPER_LAYOUT=1
export PVG_TAHOE_TYPE9_CENSUS=1
# The accepted rail is a throughput run. Verbose per-draw logging is an
# explicitly requested diagnostic, not the default contract.
export PVG_DRAW_LOG=${PVG_DRAW_LOG:-0}

# pvg-live exposes ten Linux CPUs and 14 GiB RAM. Four serve the nested macOS
# vCPUs and the device drain itself needs a runnable host thread. Two raster
# workers plus a 6 GiB nested guest and an exactly matched hugepage pool leave
# about 2.7 GiB ordinary-memory headroom through a 20-minute activated trace.
# Callers can still A/B another value explicitly.
export PVG_LAVAPIPE_THREADS=${PVG_LAVAPIPE_THREADS:-2}

# Diagnostic/correctness A/B for the guest-RAM host-pointer import. `auto`
# keeps the measured device capability; `off` selects the byte-identical CPU
# gather fallback without pretending an unavailable import exists.
export PVG_GUEST_IMPORT=${PVG_GUEST_IMPORT:-off}

# Failure-reproduction bundles are large and are not part of the accepted
# rendering contract. A caller may opt in for a specifically scoped capture.
export PVG_M2V_FAILURE_REPRO=${PVG_M2V_FAILURE_REPRO:-0}
# Optional exact post-draw witnesses: PIPE[@WIDTHxHEIGHT][,...], with
# `*@WIDTHxHEIGHT` selecting a geometry and `air:BYTES@WIDTHxHEIGHT` selecting
# one shader family across boot-local pipeline numbers.
# First black/content outputs are saved under /tmp; accepted runs stay off.
export PVG_VULKAN_RENDER_POSTDRAW=${PVG_VULKAN_RENDER_POSTDRAW:-}

# Optional self-contained offline fixture. `PVG_DRAW_CAPTURE` uses the same
# selector grammar; the sample geometry narrows a broad compositor shape to the
# draw consuming the recovered backdrop. The nonzero gate skips an earlier
# generation of that same shape before its producer has populated it.
export PVG_DRAW_CAPTURE=${PVG_DRAW_CAPTURE:-}
# Metadata-only activation timeline. This creates no fixture and performs no
# readback; the ordinary capture arming marker starts the census at the chosen
# transition boundary.
export PVG_DRAW_TIMELINE=${PVG_DRAW_TIMELINE:-0}
export PVG_DRAW_CAPTURE_ARMED=${PVG_DRAW_CAPTURE_ARMED:-0}
export PVG_DRAW_CAPTURE_TARGET_MIN=${PVG_DRAW_CAPTURE_TARGET_MIN:-}
export PVG_DRAW_CAPTURE_SCISSOR_MIN=${PVG_DRAW_CAPTURE_SCISSOR_MIN:-}
export PVG_DRAW_CAPTURE_ROI=${PVG_DRAW_CAPTURE_ROI:-}
export PVG_DRAW_CAPTURE_FRAGMENT_AIR_BYTES=${PVG_DRAW_CAPTURE_FRAGMENT_AIR_BYTES:-}
export PVG_DRAW_CAPTURE_SAMPLE=${PVG_DRAW_CAPTURE_SAMPLE:-}
export PVG_DRAW_CAPTURE_SAMPLE_NONZERO=${PVG_DRAW_CAPTURE_SAMPLE_NONZERO:-0}
export PVG_DRAW_CAPTURE_VERTICES=${PVG_DRAW_CAPTURE_VERTICES:-}
export PVG_DRAW_CAPTURE_SEED_RGBA=${PVG_DRAW_CAPTURE_SEED_RGBA:-}
export PVG_DRAW_CAPTURE_ATTRIBUTES=${PVG_DRAW_CAPTURE_ATTRIBUTES:-}
export PVG_DRAW_CAPTURE_IMAGES=${PVG_DRAW_CAPTURE_IMAGES:-}
export PVG_DRAW_CAPTURE_RESIDENT_SEED=${PVG_DRAW_CAPTURE_RESIDENT_SEED:-1}
export PVG_DRAW_CAPTURE_SKIP=${PVG_DRAW_CAPTURE_SKIP:-0}
export PVG_DRAW_CAPTURE_MAX=${PVG_DRAW_CAPTURE_MAX:-4}
export PVG_GVA_STORE_CENSUS=${PVG_GVA_STORE_CENSUS:-}
# Optional read-only publication-owner census. The lower launcher creates an
# unarmed marker inside the run; touch it immediately before the transition
# being studied, then remove it when the desired task has appeared. Channel 3
# preserves the established task-definition census. A continuation experiment
# may explicitly select `2,3` to include SetObjAndPlace publications.
export PVG_TASK_OWNER_CENSUS=${PVG_TASK_OWNER_CENSUS:-0}
export PVG_TASK_OWNER_CHANNELS=${PVG_TASK_OWNER_CHANNELS:-3}
# Optional read-only placement-list fingerprint for one exact task. The lower
# launcher validates and forwards it; empty keeps the probe off.
export PVG_PLACEMENT_CENSUS_TASK=${PVG_PLACEMENT_CENSUS_TASK:-}
# Optional metadata-only target-state census. Unlike post-draw capture this
# performs no image readback or fence wait, so it can observe a dependency bug
# whose diagnostic readback otherwise repairs it.
export PVG_MRT_STATE_CENSUS=${PVG_MRT_STATE_CENSUS:-}

# Optional paired pre/post-dispatch compute fixture: a boot-local pipeline id,
# the stable `storage:WIDTHxHEIGHT` / `spv-bytes:BYTES` selectors, or `tile` for
# tile-stage work only.  Set `PVG_COMPUTE_CAPTURE_ARMED=1` to defer capture
# until the run-local `.armed` marker is created after the desired transition.
export PVG_COMPUTE_CAPTURE=${PVG_COMPUTE_CAPTURE:-}
export PVG_COMPUTE_CAPTURE_MAX=${PVG_COMPUTE_CAPTURE_MAX:-1}
export PVG_COMPUTE_CAPTURE_ARMED=${PVG_COMPUTE_CAPTURE_ARMED:-0}
export PVG_COMPUTE_SOURCE_CAPTURE=${PVG_COMPUTE_SOURCE_CAPTURE:-}
export PVG_COMPUTE_SOURCE_CAPTURE_MAX=${PVG_COMPUTE_SOURCE_CAPTURE_MAX:-8}

exec "$script_dir/boot_nested_kvm.sh" "$@"
