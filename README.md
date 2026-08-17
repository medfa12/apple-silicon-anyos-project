# macOS 26 virtual machine on non-Apple ARM

This is an end-to-end QEMU virtual-machine stack for running macOS 26 on an ARM
Linux host. It covers the hard parts below the desktop—firmware handoff, ARM
CPU behavior, signed pointers, interrupts, timers, storage, and Apple-specific
devices—as well as the paravirtual GPU and Vulkan renderer that make the guest
visible.

The guest is unchanged: there is no replacement macOS graphics driver and no
custom kext to install. The project adapts QEMU and KVM to the assumptions made
by macOS, then runs the built-in macOS paravirtual graphics driver and translates
its Metal work to Vulkan.

The current source has rendered the macOS 26 Welcome and Language screens on a
non-Apple ARM machine, including the lake wallpaper, translucent material,
animated greeting, globe, localized text, list, and controls. The remaining
goal is a later Aqua screen or the completed desktop.

> **Tested host:** Google Cloud Axion bare metal,
> `c4a-highmem-96-metal`, Ubuntu 24.04 arm64. Other ARM64 KVM machines have not
> been validated. This is research software, not a general macOS VM product.

No Apple software is included. You must provide your own licensed macOS image,
firmware, and VM identity files.

## What the project had to solve

The screenshot is the easiest result to recognize, but it is the end of a much
longer boot chain. Before macOS could draw anything, the VM had to make Tahoe's
kernel and services run correctly on a generic ARM KVM host.

On the CPU and machine side, this repository adds or repairs:

- the AVPBooter-to-XNU firmware and memory handoff;
- Apple vendor hypercalls that generic Linux KVM does not normally implement;
- exact compatibility handling for privileged instructions and debug state
  expected by XNU but unavailable on the tested host;
- pointer-authentication key sharing when secondary CPUs start, so signed
  kernel pointers remain valid across vCPUs;
- interrupt-controller accesses that KVM cannot decode from Tahoe's instruction
  form, including safe live access while other vCPUs are running;
- host timer-frequency adaptation and the Axion PMU setting required to enter
  KVM successfully;
- the vmapple storage, NVRAM, AES, PCI, UART, RTC, and other devices needed to
  reach macOS userland.

On the display side, it adds the complete guest-GPU command path: resources,
queues, Metal shader translation, Vulkan execution, completion signaling, and
presentation to the QEMU display.

Neither half substitutes for the other. A perfect renderer is useless if XNU
cannot survive CPU bring-up, and a booting kernel does not produce a usable GUI
without the missing graphics host.

## What this adds beyond upstream `vmapple`

QEMU's upstream `vmapple` machine is the starting blueprint for a virtual Apple
Silicon computer. It describes the basic memory map, CPUs, timers, interrupt
controller, storage, firmware handoff, and the place where a graphics device
attaches. It is necessary, but it is not a turnkey macOS 26 VM on generic ARM
Linux.

The machine and KVM changes in this repository bridge CPU and platform
differences that upstream `vmapple` does not handle. Those changes are what let
Tahoe pass early firmware, XNU, device matching, and userland. Multi-vCPU
bring-up is validated on the local nested-KVM development rail; the Axion
bare-metal profile currently uses one guest CPU because its secondaries stayed
powered off in the measured runs.

On an Apple host, QEMU's usual `apple-gfx` path asks Apple's private
`ParavirtualizedGraphics.framework` to perform the graphics work. That
framework is not present on Linux or Windows, so compiling or booting
`vmapple` alone cannot give a macOS guest accelerated graphics on non-Apple
hardware.

For graphics, this repository supplies the other missing host side:

1. a QEMU device that speaks to macOS's existing `AppleParavirtGPU` driver;
2. resource and command decoding for the guest's graphics queues;
3. a translator from Metal AIR programs to SPIR-V;
4. a Vulkan renderer, including render, compute, tile, depth/stencil, texture,
   synchronization, and presentation paths;
5. completion stamps and display interrupts so macOS knows work finished;
6. a QEMU display surface available over VNC.

It does **not** emulate an Apple AGX GPU. It translates the paravirtual command
stream to a host graphics API. On the tested machine Vulkan runs through Mesa's
CPU renderer, lavapipe/llvmpipe. That makes the result portable and faithful,
but it is not hardware acceleration.

## The full stack in plain language

```text
Apple AVPBooter and the user's VM identity
        |
QEMU vmapple machine + this project's CPU/KVM and device work
        |
Linux KVM on a non-Apple ARM CPU
        |
macOS kernel, drivers, launchd, and WindowServer
        |
macOS applications
        |
AppleParavirtGPU.kext (already included in macOS)
        |
virtual device queues exposed by QEMU
        |
this project's decoder and resource manager
        |
Metal AIR -> SPIR-V translation
        |
Vulkan -> Mesa lavapipe/llvmpipe -> CPU
        |
QEMU display surface -> VNC window
```

The main pieces built from this repository are:

- `vendor/pvg-vulkan/vendor/qemu`: the full QEMU tree, including the vmapple
  machine, ARM/KVM compatibility work, devices, and display integration;
- `vendor/pvg-vulkan`: the paravirtual GPU device and command renderer;
- `vendor/metal2vulkan`: the AIR-to-SPIR-V translator;
- `scripts/pvg_vulkan`: source checks and snapshot-safe launch/stop scripts.

The final executable is:

```text
$HOME/pvg-live-src/pvg-vulkan/vendor/qemu/build/qemu-system-aarch64
```

## What you must supply

The repository deliberately excludes all Apple-proprietary inputs:

| Input | What it is | How to obtain it |
|---|---|---|
| `AVPBooter.vmapple2.bin` | Apple's arm64 VM booter | Copy it from `/System/Library/Frameworks/Virtualization.framework/Versions/A/Resources/` on an Apple Silicon Mac you control. |
| `disk.img` | Installed arm64 macOS system disk | Create a macOS VM from a UniversalMac IPSW you are licensed to use, using Apple's Virtualization framework or a tool such as `macosvm`. |
| `aux.img` | AUX/NVRAM state paired with that VM | Keep the AUX/NVRAM file produced with the same VM. Do not mix it with another disk. |
| `config.json` | VM identity containing the ECID | Keep the configuration produced with the VM. You may instead pass the numeric ECID as `MACOS_ECID`. |

The proven run used an already-installed macOS 26 guest whose owner had
disabled SIP and AMFI. Those are owner-controlled guest security settings; this
repository does not change them for you. Do not publish or redistribute any of
the four inputs above.

Put the files on the Linux host:

```bash
mkdir -p "$HOME/anyos-artifacts"
cp /your/path/AVPBooter.vmapple2.bin "$HOME/anyos-artifacts/"
cp /your/path/disk.img "$HOME/anyos-artifacts/"
cp /your/path/aux.img "$HOME/anyos-artifacts/"
cp /your/path/config.json "$HOME/anyos-artifacts/"
chmod 0444 "$HOME/anyos-artifacts/"{AVPBooter.vmapple2.bin,disk.img,aux.img,config.json}
```

Read-only bases are mandatory. The launcher also uses QEMU's `-snapshot`, so a
failed experiment cannot modify the golden disk or AUX image.

## Host requirements

- ARM64 Linux with working KVM (`/dev/kvm` readable and writable);
- Ubuntu 24.04 for the tested package set;
- at least 6 GiB of free 2 MiB hugepages for the guest;
- enough ordinary RAM and storage to build QEMU and Rust dependencies;
- Vulkan loader plus Mesa lavapipe;
- Rust stable, LLVM, SPIR-V Tools, Ninja, a C compiler, and QEMU build
  dependencies.

The tested Axion host has 96 CPU cores, but the fastest measured setup used one
macOS vCPU and two llvmpipe threads. A request for 48 renderer threads was
capped at 32 actual workers and was slower; extra guest CPUs remained powered
off on this host. More CPU cores do not become GPU execution units.

## Build

Clone the repository on the ARM64 Linux host:

```bash
git clone https://github.com/medfa12/apple-silicon-anyos-project.git
cd apple-silicon-anyos-project
```

Install the tested Ubuntu packages:

```bash
bash scripts/setup-ubuntu-arm64.sh
```

If the script adds you to the `kvm` group, log out and back in once. Confirm
that KVM and Vulkan are available:

```bash
test -r /dev/kvm && test -w /dev/kvm && echo "KVM ready"
vulkaninfo --summary
```

Build the translator, device, and QEMU:

```bash
bash scripts/build-linux-arm64.sh
```

The build script first checks that every repository-owned source seam is
present, copies a clean source tree to `$HOME/pvg-live-src`, then builds QEMU
with the Vulkan backend. It does not download Apple software. The public build
disables QEMU's GnuTLS feature because this release deliberately omits QEMU's
bundled TLS private-key test fixtures; the proven display is loopback-only VNC
and does not use QEMU TLS.

## Run

The convenience wrapper uses the only profile validated on Axion:

```bash
bash scripts/run-linux-arm64.sh
```

Its defaults are:

- artifacts in `$HOME/anyos-artifacts`;
- 6 GiB guest RAM backed by an exact hugepage pool;
- one macOS vCPU;
- two lavapipe threads;
- `-cpu host,pmu=off`, required by the tested Axion KVM host;
- no guest network;
- QEMU VNC bound to `127.0.0.1:5900`;
- snapshot-only disk and AUX access.

The command prints a run directory such as:

```text
$HOME/pvg-live-runs/20260817-165226
```

On a Linux desktop, open the live guest locally:

```bash
xtigervncviewer 127.0.0.1:5900
```

For a headless host, use a secured desktop on that host and run the VNC viewer
inside it. Do not expose port 5900 to the public Internet.

The first 1440×1080 surface appeared at about 52 seconds in the final Axion
run. The wallpaper appeared around 233 seconds and the complete Language panel
around 320 seconds. A black window during early boot is normal; logs alone do
not count as a rendered result.

### Stop safely

Use the exact run directory printed by the launcher:

```bash
MACOS_DISK="$HOME/anyos-artifacts/disk.img" \
MACOS_AUX="$HOME/anyos-artifacts/aux.img" \
bash scripts/pvg_vulkan/stop_nested_kvm.sh \
  "$HOME/pvg-live-runs/YYYYMMDD-HHMMSS"
```

The stop script asks QEMU to exit, then verifies that the disk and AUX size,
modification time, and inode are unchanged.

## Useful overrides

Defaults are intentionally conservative. Set overrides on the run command:

```bash
MACOS_ECID=123456789 \
MACOS_CPUS=1 \
PVG_LAVAPIPE_THREADS=2 \
MACOS_RAM=6G \
bash scripts/run-linux-arm64.sh
```

Important paths can also be changed:

```bash
ANYOS_ARTIFACT_ROOT=/data/macos-vm \
PVG_RUN_ROOT=/data/pvg-runs \
bash scripts/run-linux-arm64.sh
```

## Expected status and limits

What is live-proven on non-Apple ARM:

- AVPBooter hands off to XNU under Linux KVM;
- macOS reaches kernel, driver matching, userland, and Setup Assistant;
- the virtual CPU, timer, interrupt, storage, NVRAM, and AES paths are sufficient
  for the tested guest to run;
- secondary vCPUs can start with valid pointer-authentication state on the
  validated local nested-KVM rail;
- the built-in paravirtual GPU driver attaches;
- real guest render and compute work reaches Vulkan;
- wallpaper, blur, translucent material, greeting, globe, text, list, and
  controls render in the QEMU display;
- the Welcome and Language Setup Assistant screens are interactive;
- direct VNC display works from the Linux host.

What is not yet claimed:

- a completed Aqua desktop on non-Apple ARM;
- useful real-time performance;
- support for ARM hosts other than Google Axion C4A bare metal;
- support for arbitrary macOS releases or mismatched disk/AUX/firmware sets;
- AGX hardware emulation or passthrough;
- Windows ARM/WHPX support in this release.

## Troubleshooting

`/dev/kvm` is not writable:

```bash
sudo usermod -aG kvm "$USER"
```

Then log out and back in. Do not run the complete VM as root merely to bypass
group membership.

`KVM_RUN` returns `EINVAL` immediately on Axion:

Use the wrapper's `host,pmu=off` CPU setting. The tested host rejected its PMU
shape before firmware executed.

Hugepage allocation fails:

Stop other large VMs, confirm `/dev/hugepages` is mounted, and check:

```bash
grep -E 'HugePages|Hugepagesize' /proc/meminfo
```

The launcher requests exactly the number of hugepages needed for `MACOS_RAM`.

The display remains black:

- wait through the early boot window;
- confirm the `serial.log` in the run directory reached the end of iBootStage2;
- check `pvg-vulkan-fail.log` for `present_content` lines;
- keep one guest vCPU and two renderer threads on Axion;
- verify that disk, AUX, AVPBooter, and ECID came from the same VM.

## Repository layout

```text
README.md                       this complete public guide
scripts/setup-ubuntu-arm64.sh   tested Ubuntu dependencies and host setup
scripts/build-linux-arm64.sh    clean source check and QEMU/Vulkan build
scripts/run-linux-arm64.sh      measured snapshot-only Axion profile
scripts/pvg_vulkan/             lower-level build, launch, and safe-stop tools
vendor/pvg-vulkan/              device model plus repository-owned QEMU source
vendor/metal2vulkan/            Metal AIR to SPIR-V translator
```

Private research notes, captures, Apple-derived binaries, guest images, and
machine credentials are intentionally absent from the public repository.

## License and independence

Each source component retains its own license. The QEMU tree is distributed
under QEMU's GPL terms; the paravirtual graphics device is LGPL-3.0-or-later;
the translator retains the license in `vendor/metal2vulkan/LICENSE`. See the
license files beside each component.

This is an independent clean-room interoperability project. It is not
affiliated with, sponsored by, or endorsed by Apple or the QEMU project. macOS,
Metal, Apple Silicon, and related names are trademarks of their respective
owners.
