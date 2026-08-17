/*
 * QEMU thin shim for the product paravirtualized GPU MMIO device.
 *
 * Sibling of apple-gfx-mmio: same sysbus layout on the vmapple machine
 * (mmio 0 / irq 0 = gfx window, mmio 1 / irq 1 = IOSurface mapper). The guest
 * binds Apple's own AppleParavirtGPU.kext; this host device is selected with
 * -M vmapple,gfx-device=pvg-vulkan-mmio.
 *
 * Deliberately no more than apple-gfx's wrapper around
 * ParavirtualizedGraphics.framework:
 *   - SysBus registration + MemoryRegionOps
 *   - HostOps callbacks (GPA/KVA R/W, xreg, clock, schedule drain)
 *   - ordered drain worker + action-only BH (IRQ / scanout / cursor)
 *   - GraphicHwOps console surface (mode + update_full); pixels from Rust
 *
 * Protocol, FIFO, decode, mapper capture, and GPU work all live in Rust.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include "qemu/osdep.h"
#include "qemu/log.h"
#include "qemu/memalign.h"
#include "qemu/module.h"
#include "qemu/timer.h"
#include "qemu/main-loop.h"
#include "qemu/aio.h"
#include "qemu/thread.h"
#include "qapi/error.h"
#include "qemu-main.h"
#include "hw/core/cpu.h"
#include "hw/core/sysbus.h"
#include "hw/core/irq.h"
#include "qom/object.h"
#include "system/address-spaces.h"
#include "system/hw_accel.h"
#include "system/memory.h"
#include "system/runstate.h"
#include "ui/console.h"
#include "ui/surface.h"
#include "trace.h"
#include "pvg_vulkan_qemu_abi.h"
#include "pvg-vulkan-dirty.h"
#include "pvg-vulkan-shim.h"

/*
 * Guest X-regs and mach_vm page aliasing are Darwin product paths (arm guest
 * under HVF). TARGET_* macros are poisoned in common softmmu objects, so these
 * paths are gated on CONFIG_DARWIN only. On Linux/x86 the callbacks fail closed;
 * protocol/decode still runs through the Rust staticlib (Metal host stubs).
 */
#if defined(CONFIG_DARWIN)
#include <dispatch/dispatch.h>
#include "target/arm/cpu.h"
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif

#define TYPE_PVG_VULKAN_MMIO "pvg-vulkan-mmio"
OBJECT_DECLARE_SIMPLE_TYPE(PVGVGPUMMIOState, PVG_VULKAN_MMIO)

/*
 * Window sizes match the live PVG Vulkan contract / apple-gfx-mmio:
 * gfx = 16 KiB, iosfc = 64 KiB. The gfx size is the shared
 * PVG_VULKAN_GFX_MMIO_SIZE — Rust bounds its register store against the same
 * number and a private copy here is a window the guest can address past it.
 * The iosfc size stays local; Rust keeps no per-offset state for that rail, so
 * mirroring it would create a source of truth nothing checks.
 */
#define PVG_VULKAN_MMIO_IOSFC_MMIO_SIZE 0x10000

/* Rust device/window action poll cadence (250 Hz, non-blocking). */
#define PVG_VULKAN_MMIO_WINDOW_POLL_MS 4

/*
 * One packed mach_vm_remap view handed out by map_pages, and the length it was
 * allocated at. The length is recorded because unmap_pages cannot trust the
 * caller's: a run whose first page is entered at an offset asks to release
 * fewer bytes than the view spans, and mach_vm_deallocate takes the allocation.
 */
typedef struct PVGVGPUMMIOPageView {
    void *ptr;
    size_t len;
} PVGVGPUMMIOPageView;

struct PVGVGPUMMIOState {
    SysBusDevice parent_obj;

    MemoryRegion iomem_gfx;
    MemoryRegion iomem_iosfc;
    qemu_irq irq_gfx;
    qemu_irq irq_iosfc;

    /* Display (apple-gfx console role only). */
    QemuConsole *con;
    DisplaySurface *surface;
    /*
     * Guest frame-ready (archive apple-pv-gpu present-boundary policy +
     * apple-gfx new_frame_ready). Set when CmdDisplaySwap / early front paint
     * has written a finished frame into `surface`. gfx_update only pushes the
     * console when this is set — never host fixed-rate re-pull of live guest
     * pages (that dual-mid A/B thrash / dock-band mid-composite).
     */
    bool new_frame_ready;
    /* Device poll stays on QEMU's background emulation loop. */
    QEMUTimer *poll_timer;

    /*
     * Ordered Rust FIFO/render drain owner. The QEMU main-loop BH applies only
     * completed HostActions; it must never translate shaders, wait for Vulkan,
     * or read a full render target while holding the BQL. Keeping that work on
     * the main loop starves unrelated vCPU MMIO under a continuously
     * compositing guest.
     */
    QemuThread drain_thread;
    QemuMutex drain_mutex;
    QemuCond drain_cond;
    QEMUBH *action_bh;
    bool drain_pending;
    bool drain_stopping;
    bool drain_started;

    /* Filled at realize; address passed into Rust create. */
    PVGVgpuHostOps host_ops;
    /* Hypervisor dirty-bitmap adapter: the only witness for a write to a
     * surface's guest pages that no device operation made. */
    PVGVgpuDirty *dirty;
    /* Opaque handle from pvg_vulkan_qemu_device_create; 0 when unrealized. */
    uint64_t rust_handle;
    /*
     * Read-only, opt-in task-owner census.  C remembers the root-page PFN so
     * a selected child-channel doorbell can snapshot that channel's exact
     * [head, tail] publication while current_cpu still names the submitting
     * guest thread.
     * Rust remains the sole protocol owner; these fields never affect drain.
     */
    uint32_t task_owner_root_page;
    uint64_t task_owner_seq;
    /*
     * Live packed mach_vm_remap views, so unmap_pages can tell one of ours
     * from a direct RAMBlock HVA — the two are indistinguishable as bare
     * pointers, and mach_vm_deallocate on the latter would unmap guest RAM
     * out from under the VM. Entries are removed as they are released; a
     * non-empty array at teardown is a leak, and pvg_vulkan_mmio_free_page_views
     * says so.
     */
    GArray *page_views;
};

#if defined(CONFIG_DARWIN)
/*
 * winit/AppKit owns the initial process thread. QEMU's Darwin main wrapper
 * already moves its emulation loop to a background thread when qemu_main is
 * non-NULL; device realize runs before that handoff and creates the event loop
 * on the same initial thread.
 */
static PVGVGPUMMIOState *pvg_vulkan_mmio_window_owner;

static int pvg_vulkan_mmio_window_main_loop(void)
{
    PVGVGPUMMIOState *s = pvg_vulkan_mmio_window_owner;
    int rc;

    if (!s || s->rust_handle == 0) {
        qemu_log_mask(LOG_GUEST_ERROR,
                      "%s: host window main loop has no live owner\n",
                      TYPE_PVG_VULKAN_MMIO);
        dispatch_main();
        g_assert_not_reached();
    }

    rc = pvg_vulkan_qemu_window_run_main(s->rust_handle);
    if (rc != PVG_VULKAN_QEMU_OK) {
        qemu_log_mask(LOG_GUEST_ERROR,
                      "%s: host window main loop failed rc=%d\n",
                      TYPE_PVG_VULKAN_MMIO, rc);
    }

    /*
     * The background QEMU loop owns shutdown and calls exit(). Keep the initial
     * thread available to libdispatch after the winit loop has closed.
     */
    dispatch_main();
    g_assert_not_reached();
}
#endif

/* ---------- HostOps (only host services; apple-gfx equivalents) ---------- */

#if !defined(CONFIG_DARWIN)
/* Linux arm64 vmapple provides this; other targets fail closed. */
extern uint64_t vmapple_current_cpu_reg(int index)
    __attribute__((weak));
extern uint64_t vmapple_current_cpu_tpidr_el1(void)
    __attribute__((weak));
extern uint64_t vmapple_current_cpu_ttbr0_el1(void)
    __attribute__((weak));
#endif

/*
 * Guest X-register read for the iosfc mapper directed handoff
 * (x19 mapper device, x21 request type, x22 MappingInternal*). Must be
 * invoked on the MMIO path of the publishing vCPU — Rust calls this from
 * iosfc producer write (sync path). No first_cpu fallback: same deadlock
 * class as read_kva if used from the BH.
 */
static int pvg_vulkan_mmio_read_xreg(void *ctx, uint32_t index, uint64_t *out)
{
#if defined(CONFIG_DARWIN)
    CPUState *cs = current_cpu;
    ARMCPU *cpu;

    if (!out || index >= 32) {
        return -1;
    }
    if (!cs) {
        return -1;
    }
    cpu_synchronize_state(cs);
    cpu = ARM_CPU(cs);
    *out = cpu->env.xregs[index];
    return 0;
#else
    /*
     * The Linux arm64 vmapple machine owns the target/arm CPU state.  Keep the
     * display shim target-neutral (it is also linked into the x86 product) and
     * use the machine's weak accessor when that object is present.
     */
    (void)ctx;
    if (!out || index >= 32 || !vmapple_current_cpu_reg) {
        return -1;
    }
    *out = vmapple_current_cpu_reg((int)index);
    return 0;
#endif
}

/*
 * Contiguous host-VA view of guest 16 KiB pages — the ParavirtualizedGraphics
 * mapMemory model (mach_vm_remap of guest RAM into the framework's working
 * VA). The view aliases guest RAM: Metal render targets created on it write
 * guest memory directly, so there is exactly ONE copy of surface content.
 *
 * A host-contiguous page run returns its direct RAMBlock HVA, which is guest
 * RAM itself and outlives every view. A fragmented list gets one packed
 * mach_vm_remap view, which the caller owns and must release through
 * unmap_pages.
 *
 * The view used to be retained for the whole device lifetime instead, because
 * Rust cached VK_EXT_external_memory_host imports over it and could re-read the
 * pages at any later point. Nothing imports guest pages now, so the retention
 * bought nothing and every fragmented map leaked a VA reservation until
 * teardown. `map_pages_stable` is 0 accordingly.
 *
 * Non-Darwin hosts accept only a host-contiguous RAMBlock run.  QEMU's
 * RAMBlock HVA is already a stable alias of guest RAM, so Linux needs no
 * mach_vm equivalent for that common case.  Fragmented lists still fail
 * closed; inventing a packed copy would break write-through semantics.
 */
static int pvg_vulkan_mmio_map_pages(void *ctx, const uint64_t *gpas,
                                  size_t count, void **out_ptr)
{
#if defined(CONFIG_DARWIN)
    PVGVGPUMMIOState *s = ctx;
    mach_vm_address_t view = 0;
    PVGVGPUMMIOPageView view_entry;
    kern_return_t kr;
    size_t view_len;
#else
    (void)ctx;
#endif
    uint8_t **hvas = NULL;
    size_t i;

    if (!gpas || count == 0 || !out_ptr ||
        count > SIZE_MAX / PVG_VULKAN_GUEST_PAGE_SIZE_ARM64E) {
        return -1;
    }
#if defined(CONFIG_DARWIN)
    if (!s) {
        return -1;
    }
    view_len = count * PVG_VULKAN_GUEST_PAGE_SIZE_ARM64E;
#endif
    hvas = g_new(uint8_t *, count);

    rcu_read_lock();
    for (i = 0; i < count; i++) {
        hwaddr xlat, plen = PVG_VULKAN_GUEST_PAGE_SIZE_ARM64E;
        MemoryRegion *mr;
        uint8_t *hva;

        mr = address_space_translate(&address_space_memory, gpas[i],
                                     &xlat, &plen, true,
                                     MEMTXATTRS_UNSPECIFIED);
        if (!mr || !memory_region_is_ram(mr) ||
            plen < PVG_VULKAN_GUEST_PAGE_SIZE_ARM64E) {
            goto fail;
        }
        hva = (uint8_t *)memory_region_get_ram_ptr(mr) + xlat;
        if (((uintptr_t)hva & (PVG_VULKAN_GUEST_PAGE_SIZE_ARM64E - 1)) != 0) {
            goto fail;
        }
        hvas[i] = hva;
    }
    rcu_read_unlock();

    for (i = 1; i < count; i++) {
        if (hvas[i] != hvas[0] + i * PVG_VULKAN_GUEST_PAGE_SIZE_ARM64E) {
            break;
        }
    }
    if (i == count) {
        *out_ptr = hvas[0];
        g_free(hvas);
        return 0;
    }

#if defined(CONFIG_DARWIN)
    kr = mach_vm_allocate(mach_task_self(), &view, view_len,
                          VM_FLAGS_ANYWHERE);
    if (kr != KERN_SUCCESS) {
        g_free(hvas);
        return -1;
    }
    for (i = 0; i < count; i++) {
        mach_vm_address_t dst = view + i * PVG_VULKAN_GUEST_PAGE_SIZE_ARM64E;
        vm_prot_t cur_prot, max_prot;

        kr = mach_vm_remap(mach_task_self(), &dst, PVG_VULKAN_GUEST_PAGE_SIZE_ARM64E, 0,
                           VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
                           mach_task_self(),
                           (mach_vm_address_t)(uintptr_t)hvas[i], FALSE,
                           &cur_prot, &max_prot, VM_INHERIT_NONE);
        if (kr != KERN_SUCCESS) {
            mach_vm_deallocate(mach_task_self(), view, view_len);
            g_free(hvas);
            return -1;
        }
    }

    *out_ptr = (void *)(uintptr_t)view;
    view_entry.ptr = *out_ptr;
    view_entry.len = view_len;
    g_array_append_val(s->page_views, view_entry);
    g_free(hvas);
    return 0;
#else
    g_free(hvas);
    return -1;
#endif

fail:
    rcu_read_unlock();
    g_free(hvas);
    return -1;
}

/*
 * Release a view map_pages handed out. A pointer that is not in `page_views` is
 * a direct RAMBlock HVA — guest RAM itself — and must be left alone; there is
 * nothing to free and deallocating it would unmap the guest's own memory.
 *
 * `len` is deliberately ignored in favour of the recorded allocation length.
 * The caller passes the span it asked for, and a run entered at a page offset
 * asks for fewer bytes than the view covers.
 */
static void pvg_vulkan_mmio_unmap_pages(void *ctx, void *ptr, size_t len)
{
#if defined(CONFIG_DARWIN)
    PVGVGPUMMIOState *s = ctx;
    size_t i;

    (void)len;
    if (!s || !ptr || !s->page_views) {
        return;
    }
    for (i = 0; i < s->page_views->len; i++) {
        PVGVGPUMMIOPageView *view =
            &g_array_index(s->page_views, PVGVGPUMMIOPageView, i);
        if (view->ptr == ptr) {
            mach_vm_deallocate(mach_task_self(),
                               (mach_vm_address_t)(uintptr_t)ptr, view->len);
            g_array_remove_index_fast(s->page_views, i);
            return;
        }
    }
#else
    (void)ctx;
    (void)ptr;
    (void)len;
#endif
}

/*
 * Teardown backstop. Every view should already have been released by
 * unmap_pages, so anything still here is a caller that mapped and never freed —
 * reclaim it, but say so rather than reclaiming quietly, because the silent
 * version of this function is what hid the leak that made it necessary.
 */
static void pvg_vulkan_mmio_free_page_views(PVGVGPUMMIOState *s)
{
#if defined(CONFIG_DARWIN)
    size_t i;

    if (!s->page_views) {
        return;
    }
    if (s->page_views->len != 0) {
        qemu_log_mask(LOG_UNIMP,
                      "%s: %u guest page view(s) still mapped at teardown\n",
                      TYPE_PVG_VULKAN_MMIO, s->page_views->len);
    }
    for (i = 0; i < s->page_views->len; i++) {
        PVGVGPUMMIOPageView *view =
            &g_array_index(s->page_views, PVGVGPUMMIOPageView, i);
        mach_vm_deallocate(mach_task_self(),
                           (mach_vm_address_t)(uintptr_t)view->ptr,
                           view->len);
    }
    g_array_set_size(s->page_views, 0);
#else
    (void)s;
#endif
}

/*
 * Guest-write tracking. A surface's storage is plain guest RAM: the guest CPU
 * stores into it with no device operation, so nothing the Rust device counts
 * can witness such a store and every host-side copy of those pages is stale
 * from that instant. These three forward to the shared dirty-bitmap adapter.
 */
static uint64_t pvg_vulkan_mmio_track_guest_writes(void *ctx, const uint64_t *gpas,
                                                   size_t count, size_t page_size)
{
    PVGVGPUMMIOState *s = ctx;

    return pvg_vulkan_dirty_track(s->dirty, gpas, count, page_size);
}

static void pvg_vulkan_mmio_untrack_guest_writes(void *ctx, uint64_t token)
{
    PVGVGPUMMIOState *s = ctx;

    pvg_vulkan_dirty_untrack(s->dirty, token);
}

static uint64_t pvg_vulkan_mmio_guest_write_gen(void *ctx, uint64_t token)
{
    PVGVGPUMMIOState *s = ctx;

    return pvg_vulkan_dirty_gen(s->dirty, token);
}

static int64_t pvg_vulkan_mmio_guest_written_pages(void *ctx, uint64_t token,
                                         uint64_t since_gen, uint64_t *out,
                                         size_t max)
{
    PVGVGPUMMIOState *s = ctx;

    return pvg_vulkan_dirty_written_since(s->dirty, token, since_gen, out, max);
}

static void pvg_vulkan_mmio_action_bh(void *opaque);
static void pvg_vulkan_mmio_deliver_actions(PVGVGPUMMIOState *s);
static void pvg_vulkan_mmio_apply_action(PVGVGPUMMIOState *s, const PVGVgpuHostAction *a);

static void pvg_vulkan_mmio_schedule_bh(void *ctx)
{
    PVGVGPUMMIOState *s = ctx;

    qemu_mutex_lock(&s->drain_mutex);
    s->drain_pending = true;
    qemu_cond_signal(&s->drain_cond);
    qemu_mutex_unlock(&s->drain_mutex);
}

/*
 * Prompt HostAction delivery while the drain worker is still active. The BH is
 * intentionally action-only, so scheduling it from any thread cannot put
 * shader translation or a Vulkan readback back under the BQL.
 */
static void pvg_vulkan_mmio_notify_actions(void *ctx)
{
    PVGVGPUMMIOState *s = ctx;

    if (s->action_bh) {
        qemu_bh_schedule(s->action_bh);
    }
}

/*
 * Pop HostActions produced by a prior drain (sync MMIO or BH). Archive paints
 * scanout inside stamp flush; product enqueues ScanoutUpdate — deliver here so
 * logo pixels hit the console without waiting on an idle main loop.
 */
static void pvg_vulkan_mmio_deliver_actions(PVGVGPUMMIOState *s)
{
    PVGVgpuHostAction action;
    int rc;

    if (s->rust_handle == 0) {
        return;
    }
    while ((rc = pvg_vulkan_qemu_device_pop_action(s->rust_handle, &action)) ==
           PVG_VULKAN_QEMU_OK) {
        pvg_vulkan_mmio_apply_action(s, &action);
    }
}

/* ---------- Console surface (apple-gfx set_mode / gfx_update) ---------- */

/*
 * Mode change: new DisplaySurface + attach to console.
 * Matches apple-gfx.m set_mode (create + set_surface → cocoa switchSurface).
 * Called only with a finished present's sizeInPixels (CmdDisplaySwap or the
 * first same-geom early paint) — never on a bare size hint without content.
 */
static void pvg_vulkan_mmio_set_mode(PVGVGPUMMIOState *s, uint32_t width,
                                  uint32_t height)
{
    if (width == 0 || height == 0 ||
        width > PVG_VULKAN_MAX_SCANOUT_DIM || height > PVG_VULKAN_MAX_SCANOUT_DIM) {
        return;
    }
    if (s->surface &&
        surface_width(s->surface) == width &&
        surface_height(s->surface) == height) {
        return;
    }

    s->surface = qemu_create_displaysurface(width, height);
    if (s->con) {
        /* apple-gfx: set_surface alone; cocoa switchSurface resizes the window. */
        qemu_console_set_surface(s->con, s->surface);
    }
    trace_pvg_vulkan_mmio_mode_change(width, height);
}

/*
 * Paint a named guest mapping into the QEMU surface, at the geometry the caller
 * was handed:
 *   - that geometry is the guest-presented surface size (PG modeChangeHandler's
 *     sizeInPixels from the named IOSurface — not a host size heuristic), so
 *     set_mode(w,h) is exact, like apple-gfx.m set_mode;
 *   - the copy fills that surface; do not invent or clamp dimensions in C.
 *
 * Returns whether the surface now holds a frame worth showing. Unlike the PCI
 * shim's twin this does not push the console itself — see the newFrame note at
 * the tail, which is a measurement of this pathway and not of that one.
 */
static bool pvg_vulkan_mmio_paint_scanout(PVGVGPUMMIOState *s,
                                          uint32_t mapping_id, uint32_t width,
                                          uint32_t height, uint32_t generation)
{
    uint8_t *dst;
    uint32_t stride;
    int rc;

    /* Zero size is not a present; skip (framework would not mode-change to 0). */
    if (width == 0 || height == 0) {
        return false;
    }
    /*
     * One surface path. There used to be two: pvg_vulkan_mmio_set_gpu_mode
     * allocated an alignment-negotiated buffer, attached it as the
     * DisplaySurface backing, and handed it to Rust for a resident-to-buffer
     * GPU copy so no framebuffer bytes crossed the CPU. Its alignment came
     * from VK_EXT_external_memory_host, which is no longer requested, and the
     * buffers had to be retained until teardown because the engine cached
     * their imports. Both the retention and the import are gone.
     */
    pvg_vulkan_mmio_set_mode(s, width, height);
    if (!s->surface) {
        return false;
    }

    dst = surface_data(s->surface);
    stride = surface_stride(s->surface);
    rc = pvg_vulkan_qemu_scanout_copy(s->rust_handle, mapping_id, dst, stride,
                               width, height, generation);
    if (rc != PVG_VULKAN_QEMU_OK && rc != PVG_VULKAN_QEMU_EMPTY) {
        qemu_log_mask(LOG_GUEST_ERROR,
                      "%s: scanout_copy failed mapping=%u %ux%u rc=%d\n",
                      TYPE_PVG_VULKAN_MMIO, mapping_id, width, height, rc);
        return false;
    }
    if (rc == PVG_VULKAN_QEMU_OK) {
        trace_pvg_vulkan_mmio_scanout(mapping_id, width, height);
    }
    /*
     * apple-gfx newFrame: write the finished frame into the host surface, then
     * mark frame-ready. Console push is gfx_update only (hostPresentCount /
     * pending_frames coalesce) — not update_full on every ScanoutUpdate.
     * Rapid dual-mid DisplaySwaps overwrite surface pixels with the latest
     * +0x188 retain; one vsync shows the latest finished present, not every
     * lagging double-buffer half (logo thrash under hover). An EMPTY copy is
     * ready too: the surface still holds the front it last painted.
     */
    return true;
}

static void pvg_vulkan_mmio_apply_scanout(PVGVGPUMMIOState *s,
                                       const PVGVgpuHostAction *a)
{
    uint32_t mapping_id = (uint32_t)a->a0;

    if (s->rust_handle == 0 || !s->con) {
        return;
    }
    /*
     * Console ownership, from Rust. This shim used to paint every present it was
     * handed while the PCI shim gated on the same question, so a pre-boundary
     * present naming an unlatched mapping stole the firmware console here and
     * was refused there — one rule, one pathway holding it.
     */
    if (!pvg_vulkan_shim_scanout_may_paint(s->rust_handle, mapping_id)) {
        return;
    }
    if (pvg_vulkan_mmio_paint_scanout(s, mapping_id, (uint32_t)a->a1,
                                      (uint32_t)a->a2, (uint32_t)a->a3)) {
        s->new_frame_ready = true;
    }
}

static void pvg_vulkan_mmio_apply_cursor(PVGVGPUMMIOState *s,
                                      const PVGVgpuHostAction *a)
{
    int x = (int)a->a0;
    int y = (int)a->a1;
    bool show = a->a2 != 0;

    if (!s->con) {
        return;
    }
    trace_pvg_vulkan_mmio_cursor(a->a0, a->a1, a->a2);
    qemu_console_set_mouse(s->con, x, y, show);
}

/*
 * Pull glyph pixels from Rust and install a QEMUCursor (apple-gfx
 * cursorGlyphHandler role — C only owns the console cursor object).
 */
static void pvg_vulkan_mmio_apply_cursor_glyph(PVGVGPUMMIOState *s)
{
    PVGVgpuCursorGlyphInfo info;
    QEMUCursor *c;
    g_autofree uint32_t *pixels = NULL;
    int rc;

    if (s->rust_handle == 0 || !s->con) {
        return;
    }
    rc = pvg_vulkan_qemu_cursor_glyph_info(s->rust_handle, &info);
    if (rc != PVG_VULKAN_QEMU_OK || info.width == 0 || info.height == 0 ||
        info.pixel_count == 0 ||
        info.pixel_count != info.width * info.height) {
        return;
    }
    pixels = g_new(uint32_t, info.pixel_count);
    rc = pvg_vulkan_qemu_cursor_glyph_copy(s->rust_handle, pixels, info.pixel_count);
    if (rc != PVG_VULKAN_QEMU_OK) {
        return;
    }
    c = cursor_alloc(info.width, info.height);
    if (!c) {
        return;
    }
    c->hot_x = info.hot_x;
    c->hot_y = info.hot_y;
    memcpy(c->data, pixels, (size_t)info.pixel_count * sizeof(uint32_t));
    qemu_console_set_cursor(s->con, c);
    cursor_unref(c);
}

static void pvg_vulkan_mmio_apply_action(PVGVGPUMMIOState *s,
                                      const PVGVgpuHostAction *a)
{
    switch (a->kind) {
    case PVG_VULKAN_HOST_ACTION_IRQ_GFX:
        trace_pvg_vulkan_mmio_irq_gfx();
        qemu_irq_pulse(s->irq_gfx);
        break;
    case PVG_VULKAN_HOST_ACTION_IRQ_IOSFC:
        trace_pvg_vulkan_mmio_irq_iosfc();
        qemu_irq_pulse(s->irq_iosfc);
        break;
    case PVG_VULKAN_HOST_ACTION_SCANOUT:
        pvg_vulkan_mmio_apply_scanout(s, a);
        break;
    case PVG_VULKAN_HOST_ACTION_CURSOR:
        pvg_vulkan_mmio_apply_cursor(s, a);
        break;
    case PVG_VULKAN_HOST_ACTION_CURSOR_GLYPH:
        pvg_vulkan_mmio_apply_cursor_glyph(s);
        break;
    case PVG_VULKAN_HOST_ACTION_INPUT_KEY:
        pvg_vulkan_shim_input_key(s->con, (uint32_t)a->a0, a->a1 != 0);
        break;
    case PVG_VULKAN_HOST_ACTION_INPUT_POINTER_MOVE:
        pvg_vulkan_shim_input_pointer_move(s->con, (uint32_t)a->a0,
                                           (uint32_t)a->a1,
                                           (uint32_t)a->a2,
                                           (uint32_t)a->a3);
        break;
    case PVG_VULKAN_HOST_ACTION_INPUT_POINTER_BUTTON:
        pvg_vulkan_shim_input_button(s->con, (uint32_t)a->a0, a->a1 != 0);
        break;
    case PVG_VULKAN_HOST_ACTION_WINDOW_CLOSED:
        qemu_system_shutdown_request(SHUTDOWN_CAUSE_HOST_UI);
        break;
    case PVG_VULKAN_HOST_ACTION_TRACE:
    case PVG_VULKAN_HOST_ACTION_NONE:
    default:
        break;
    }
}

static void pvg_vulkan_mmio_action_bh(void *opaque)
{
    PVGVGPUMMIOState *s = opaque;

    if (s->rust_handle == 0) {
        return;
    }
    pvg_vulkan_mmio_deliver_actions(s);
}

static void *pvg_vulkan_mmio_drain_thread(void *opaque)
{
    PVGVGPUMMIOState *s = opaque;

    for (;;) {
        int rc;

        qemu_mutex_lock(&s->drain_mutex);
        while (!s->drain_pending && !s->drain_stopping) {
            qemu_cond_wait(&s->drain_cond, &s->drain_mutex);
        }
        if (s->drain_stopping) {
            qemu_mutex_unlock(&s->drain_mutex);
            break;
        }
        s->drain_pending = false;
        qemu_mutex_unlock(&s->drain_mutex);

        rc = pvg_vulkan_qemu_device_drain(s->rust_handle);
        if (rc != PVG_VULKAN_QEMU_OK) {
            qemu_log_mask(LOG_GUEST_ERROR, "%s: worker drain failed rc=%d\n",
                          TYPE_PVG_VULKAN_MMIO, rc);
        }
        qemu_bh_schedule(s->action_bh);
    }
    return NULL;
}

static void pvg_vulkan_mmio_poll_tick(void *opaque)
{
    PVGVGPUMMIOState *s = opaque;

    if (s->rust_handle == 0) {
        return;
    }
    if (pvg_vulkan_qemu_device_poll(s->rust_handle) == PVG_VULKAN_QEMU_OK) {
        pvg_vulkan_mmio_deliver_actions(s);
    }
    timer_mod(s->poll_timer,
              qemu_clock_get_ms(QEMU_CLOCK_HOST) +
              PVG_VULKAN_MMIO_WINDOW_POLL_MS);
}

/*
 * Display refresh (GraphicHwOps.gfx_update).
 *
 * Archive apple-pv-gpu (host/archive/.../apple-pv-gpu.c fb_update_display):
 *   - Pre present-boundary: may re-pull latched front (logo/pill motion).
 *   - Post present-boundary: re-show last painted surface only — never re-read
 *     live guest pages on the Cocoa clock (dual-mid A/B / tile-through).
 *
 * Product tightens the post-boundary push to guest **frame-ready**:
 * CmdDisplaySwap (and early same-geom front paint) set `new_frame_ready` after
 * writing the finished frame into `surface`. Host only calls
 * qemu_console_update_full when that flag is set — not fixed-rate thrash of
 * every vsync with no new guest present (archive present-boundary = newFrame;
 * stamp completes before HostAction apply so guest waiters see stamp first).
 */
static bool pvg_vulkan_mmio_fb_update(void *opaque)
{
    PVGVGPUMMIOState *s = opaque;
    uint32_t mapping_id = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t generation = 0;
    uint32_t kind;

    if (!s->con) {
        return true;
    }

    /*
     * Re-drive ONLINE once the enable mask (+0x104 bit 2) is published, so
     * createDisplayAttributes consumes TimingElements. May deliver ScanoutUpdate
     * HostActions (guest present → frame ready).
     */
    if (s->rust_handle != 0 &&
        pvg_vulkan_qemu_device_poll(s->rust_handle) == PVG_VULKAN_QEMU_OK) {
        pvg_vulkan_mmio_deliver_actions(s);
    }

    /* Host-console ownership is Rust's call; this only paints what it names. */
    kind = pvg_vulkan_shim_console_feed(s->rust_handle, &mapping_id, &width,
                                        &height, &generation);

    if (kind == PVG_VULKAN_CONSOLE_FEED_EARLY) {
        /*
         * _EARLY ends at the first DisplaySwap, and Rust guarantees a paintable
         * mapping and geometry with it — so paint at the geometry it named
         * rather than at whatever the current surface happens to be. This shim
         * used to hold the opposite rule ("never resize from the refresh path"),
         * which is a decode rule living in C: `device_console_feed`'s own doc
         * records that both shims re-tested the geometry and that neither
         * should. An _EARLY whose size differed from the surface repainted
         * nothing here, forever, while the PCI shim resized and painted it.
         */
        if (pvg_vulkan_mmio_paint_scanout(s, mapping_id, width, height,
                                          generation)) {
            qemu_console_update_full(s->con);
            s->new_frame_ready = false;
        }
        return true;
    }
    if (kind == PVG_VULKAN_CONSOLE_FEED_FIRMWARE) {
        /*
         * The guest is still on its firmware console and there is no BAR1 GOP on
         * this pathway to copy from, so nothing is painted. Return rather than
         * fall through: the pending frame below is a product one, and pushing it
         * while Rust says the firmware console owns the screen is the
         * pre-boundary steal this feed exists to prevent.
         */
        return true;
    }

    /* Nothing painted this tick — re-push the last frame if one is pending.
     * _PRODUCT reaches here every tick: apply_scanout does that painting, and
     * this is the hostPresentCount re-show of a guest-finished frame. */
    if (s->new_frame_ready && s->surface) {
        qemu_console_update_full(s->con);
        s->new_frame_ready = false;
    }
    return true;
}

static const GraphicHwOps pvg_vulkan_mmio_fb_ops = {
    .gfx_update = pvg_vulkan_mmio_fb_update,
};

/* ---------- MMIO (forward only) ---------- */

/* Tahoe 25F84/xnu-12377.1.9 offsets, used only after structural validation. */
#define PVG_OWNER_CPU_ACTIVE_THREAD 0x8
#define PVG_OWNER_THREAD_TRO 0x3e8
#define PVG_OWNER_TRO_PROC 0x18
#define PVG_OWNER_TRO_TASK 0x28
#define PVG_OWNER_THREAD_UPCB 0xf8
#define PVG_OWNER_SAVED_FP 0xf0
#define PVG_OWNER_SAVED_LR 0xf8
#define PVG_OWNER_SAVED_SP 0x100
#define PVG_OWNER_SAVED_PC 0x108
#define PVG_OWNER_SAVED_CPSR 0x110
#define PVG_OWNER_STACK_MAX 12
#define PVG_OWNER_STACK_SCAN_BYTES 1024
#define PVG_OWNER_STACK_CANDIDATE_MAX 64
#define PVG_OWNER_USER_PAGE_SHIFT 14
#define PVG_OWNER_USER_PAGE_SIZE (1ULL << PVG_OWNER_USER_PAGE_SHIFT)
#define PVG_OWNER_USER_PTE_MASK 0x0000ffffffffc000ULL
#define PVG_OWNER_PROC_PID 0x60
#define PVG_OWNER_PROC_COMM 0x5cc
#define PVG_OWNER_CHILD_REGS 0x400
#define PVG_OWNER_CHILD_STRIDE 0x14
#define PVG_OWNER_CHILD_TAIL 0x00
#define PVG_OWNER_CHILD_HEAD 0x04
#define PVG_OWNER_CHILD_BASE_PFN 0x10
#define PVG_OWNER_ROOT_PAGE_WRITE 0x101c
#define PVG_OWNER_CHILD_DOORBELL 0x1020
#define PVG_OWNER_CHILD_REPLAY_DOORBELL 0x1028
#define PVG_OWNER_RESOURCE_CHANNEL 3
#define PVG_OWNER_MAX_CHANNELS 32
#define PVG_OWNER_PAGE_SHIFT 14
#define PVG_OWNER_MAX_RECORDS 32768

/*
 * Preserve the original resource-channel-only census unless a diagnostic run
 * explicitly selects more channels.  The comma-separated selector is parsed
 * without allocation on the already opt-in MMIO path.  Malformed selectors
 * fail closed instead of widening the observation surface.
 */
static bool pvg_vulkan_owner_channel_enabled(uint64_t channel)
{
    const char *spec = getenv("PVG_TASK_OWNER_CHANNELS");
    bool matched = false;

    if (channel == 0 || channel >= PVG_OWNER_MAX_CHANNELS) {
        return false;
    }
    if (!spec || !spec[0]) {
        return channel == PVG_OWNER_RESOURCE_CHANNEL;
    }
    while (*spec) {
        char *end = NULL;
        unsigned long selected;

        errno = 0;
        selected = strtoul(spec, &end, 10);
        if (errno || end == spec || selected == 0 ||
            selected >= PVG_OWNER_MAX_CHANNELS) {
            return false;
        }
        matched |= selected == channel;
        if (*end == '\0') {
            return matched;
        }
        if (*end != ',') {
            return false;
        }
        spec = end + 1;
    }
    return matched;
}

static uint64_t pvg_vulkan_owner_kptr(uint64_t value)
{
    return value ? ((value & 0x0000ffffffffffffULL) |
                    0xfffffe0000000000ULL) : 0;
}

static uint64_t pvg_vulkan_owner_uptr(uint64_t value)
{
    return value & 0x0000ffffffffffffULL;
}

static bool pvg_vulkan_owner_user_address(uint64_t value)
{
    return value >= 0x100000000ULL && value < 0x280000000000ULL;
}

static bool pvg_vulkan_owner_read_kva(PVGVGPUMMIOState *s, uint64_t kva,
                                      void *out, size_t len)
{
    return kva != 0 &&
           pvg_vulkan_shim_read_kva(s, kva, out, len) == 0;
}

static bool pvg_vulkan_owner_read_gpa(PVGVGPUMMIOState *s, uint64_t gpa,
                                      void *out, size_t len)
{
    return pvg_vulkan_shim_read_gpa(s, gpa, out, len) == 0;
}

static uint64_t pvg_vulkan_owner_tpidr_el1(void)
{
#if defined(CONFIG_DARWIN)
    CPUState *cs = current_cpu;

    if (!cs) {
        return 0;
    }
    cpu_synchronize_state(cs);
    return ARM_CPU(cs)->env.cp15.tpidr_el[1];
#else
    return vmapple_current_cpu_tpidr_el1 ?
           vmapple_current_cpu_tpidr_el1() : 0;
#endif
}

static uint64_t pvg_vulkan_owner_ttbr0_el1(void)
{
#if defined(CONFIG_DARWIN)
    CPUState *cs = current_cpu;

    if (!cs) {
        return 0;
    }
    cpu_synchronize_state(cs);
    return ARM_CPU(cs)->env.cp15.ttbr0_el[1];
#else
    return vmapple_current_cpu_ttbr0_el1 ?
           vmapple_current_cpu_ttbr0_el1() : 0;
#endif
}

static bool pvg_vulkan_owner_user_gpa(PVGVGPUMMIOState *s, uint64_t ttep,
                                      uint64_t va, uint64_t *gpa_out)
{
    static const unsigned shifts[] = { 36, 25, 14 };
    uint64_t table = ttep & PVG_OWNER_USER_PTE_MASK;
    size_t level;

    if (!table || !pvg_vulkan_owner_user_address(va)) {
        return false;
    }
    for (level = 0; level < G_N_ELEMENTS(shifts); level++) {
        unsigned shift = shifts[level];
        uint64_t pte = 0;
        uint64_t entry_gpa = table + ((va >> shift) & 0x7ff) * 8;

        if (!pvg_vulkan_owner_read_gpa(s, entry_gpa, &pte, sizeof(pte)) ||
            !(pte & 1)) {
            return false;
        }
        if ((pte & 3) == 1 && shift != PVG_OWNER_USER_PAGE_SHIFT) {
            uint64_t block_mask = (1ULL << shift) - 1;

            *gpa_out = ((pte & PVG_OWNER_USER_PTE_MASK) & ~block_mask) |
                       (va & block_mask);
            return true;
        }
        table = pte & PVG_OWNER_USER_PTE_MASK;
    }
    *gpa_out = table | (va & (PVG_OWNER_USER_PAGE_SIZE - 1));
    return true;
}

static bool pvg_vulkan_owner_read_user(PVGVGPUMMIOState *s, uint64_t ttep,
                                       uint64_t va, void *out, size_t len)
{
    uint8_t *bytes = out;

    while (len) {
        uint64_t gpa;
        size_t chunk = MIN(len, (size_t)(PVG_OWNER_USER_PAGE_SIZE -
                                         (va & (PVG_OWNER_USER_PAGE_SIZE - 1))));

        if (!pvg_vulkan_owner_user_gpa(s, ttep, va, &gpa) ||
            !pvg_vulkan_owner_read_gpa(s, gpa, bytes, chunk)) {
            return false;
        }
        bytes += chunk;
        va += chunk;
        len -= chunk;
    }
    return true;
}

static bool pvg_vulkan_owner_thread_valid(PVGVGPUMMIOState *s,
                                          uint64_t thread,
                                          uint64_t *tro_out)
{
    uint64_t tro_raw = 0, backref_raw = 0;
    uint64_t tro;

    thread = pvg_vulkan_owner_kptr(thread);
    if (!pvg_vulkan_owner_read_kva(s, thread + PVG_OWNER_THREAD_TRO,
                                   &tro_raw, sizeof(tro_raw))) {
        return false;
    }
    tro = pvg_vulkan_owner_kptr(tro_raw);
    if (!pvg_vulkan_owner_read_kva(s, tro, &backref_raw,
                                   sizeof(backref_raw)) ||
        pvg_vulkan_owner_kptr(backref_raw) != thread) {
        return false;
    }
    *tro_out = tro;
    return true;
}

static bool pvg_vulkan_owner_user_state(PVGVGPUMMIOState *s,
                                        uint64_t thread, uint64_t *upcb_out,
                                        uint64_t *pc_out, uint64_t *lr_out,
                                        uint64_t *sp_out, uint64_t *fp_out)
{
    uint64_t upcb_raw = 0, upcb;
    uint64_t pc = 0, lr = 0, sp = 0, fp = 0;
    uint32_t cpsr = 0;

    if (!pvg_vulkan_owner_read_kva(s, thread + PVG_OWNER_THREAD_UPCB,
                                   &upcb_raw, sizeof(upcb_raw))) {
        return false;
    }
    upcb = pvg_vulkan_owner_kptr(upcb_raw);
    if (!pvg_vulkan_owner_read_kva(s, upcb + PVG_OWNER_SAVED_PC,
                                   &pc, sizeof(pc)) ||
        !pvg_vulkan_owner_read_kva(s, upcb + PVG_OWNER_SAVED_LR,
                                   &lr, sizeof(lr)) ||
        !pvg_vulkan_owner_read_kva(s, upcb + PVG_OWNER_SAVED_SP,
                                   &sp, sizeof(sp)) ||
        !pvg_vulkan_owner_read_kva(s, upcb + PVG_OWNER_SAVED_FP,
                                   &fp, sizeof(fp)) ||
        !pvg_vulkan_owner_read_kva(s, upcb + PVG_OWNER_SAVED_CPSR,
                                   &cpsr, sizeof(cpsr))) {
        return false;
    }
    pc = pvg_vulkan_owner_uptr(pc);
    lr = pvg_vulkan_owner_uptr(lr);
    sp = pvg_vulkan_owner_uptr(sp);
    fp = pvg_vulkan_owner_uptr(fp);
    if (!pvg_vulkan_owner_user_address(pc) ||
        !pvg_vulkan_owner_user_address(sp) ||
        (cpsr & 0xf) != 0) {
        return false;
    }
    *upcb_out = upcb;
    *pc_out = pc;
    *lr_out = lr;
    *sp_out = sp;
    *fp_out = fp;
    return true;
}

static size_t pvg_vulkan_owner_user_frames(PVGVGPUMMIOState *s, uint64_t ttep,
                                           uint64_t fp, uint64_t *frames,
                                           size_t max)
{
    size_t count = 0;

    while (count < max) {
        struct {
            uint64_t next_fp;
            uint64_t return_pc;
        } pair = { 0 };
        uint64_t next_fp;

        fp = pvg_vulkan_owner_uptr(fp);
        if (!pvg_vulkan_owner_user_address(fp) || (fp & 7) != 0 ||
            !pvg_vulkan_owner_read_user(s, ttep, fp, &pair, sizeof(pair))) {
            break;
        }
        pair.return_pc = pvg_vulkan_owner_uptr(pair.return_pc);
        if (!pvg_vulkan_owner_user_address(pair.return_pc)) {
            break;
        }
        frames[count++] = pair.return_pc;
        next_fp = pvg_vulkan_owner_uptr(pair.next_fp);
        if (!pvg_vulkan_owner_user_address(next_fp) || next_fp <= fp ||
            next_fp - fp > 0x100000) {
            break;
        }
        fp = next_fp;
    }
    return count;
}

static size_t pvg_vulkan_owner_user_stack_candidates(
    PVGVGPUMMIOState *s, uint64_t ttep, uint64_t sp, uint16_t *offsets,
    uint64_t *candidates, size_t max)
{
    uint8_t stack[PVG_OWNER_STACK_SCAN_BYTES];
    size_t count = 0, offset;

    if (!pvg_vulkan_owner_read_user(s, ttep, sp, stack, sizeof(stack))) {
        return 0;
    }
    for (offset = 0; offset + sizeof(uint64_t) <= sizeof(stack) && count < max;
         offset += sizeof(uint64_t)) {
        uint64_t value;

        memcpy(&value, stack + offset, sizeof(value));
        value = pvg_vulkan_owner_uptr(value);
        if (!pvg_vulkan_owner_user_address(value) || (value & 3) != 0 ||
            (value >= sp - 0x1000000 && value < sp + 0x1000000)) {
            continue;
        }
        offsets[count] = offset;
        candidates[count] = value;
        count++;
    }
    return count;
}

/*
 * Snapshot the guest owner of a selected child-channel publication.  The arm
 * file makes the cost zero during ordinary boots and lets a live run begin the
 * census immediately before the transition of interest.  Each line carries
 * that child ring's exact head/tail counters, so packet ownership is matched by
 * the published byte interval rather than by wall-clock proximity or boot-local
 * task numbering.  Channel 3 remains the default; channel 2 is explicitly
 * selected only for the SetObjAndPlace continuation experiment.
 */
static void pvg_vulkan_mmio_note_task_owner(PVGVGPUMMIOState *s,
                                            hwaddr offset, uint64_t data,
                                            unsigned size)
{
    const char *arm_file = getenv("PVG_TASK_OWNER_ARM_FILE");
    CPUState *cs = current_cpu;
    uint64_t tpidr, ttbr0, thread_raw = 0, thread, tro = 0;
    uint64_t proc_raw = 0, task_raw = 0, proc, task;
    uint64_t upcb = 0, user_pc = 0, user_lr = 0, user_sp = 0, user_fp = 0;
    uint64_t user_frames[PVG_OWNER_STACK_MAX] = { 0 };
    uint64_t user_candidates[PVG_OWNER_STACK_CANDIDATE_MAX] = { 0 };
    uint16_t user_candidate_offsets[PVG_OWNER_STACK_CANDIDATE_MAX] = { 0 };
    uint64_t regs_gpa;
    uint32_t head = 0, tail = 0, base_pfn = 0, pid = 0;
    char comm[17] = { 0 };
    bool valid = false;
    bool user_valid = false;
    size_t i;
    size_t user_depth = 0;
    size_t user_candidate_count = 0;

    if (!arm_file || !arm_file[0] ||
        !g_file_test(arm_file, G_FILE_TEST_IS_REGULAR) ||
        size != 4 ||
        (offset != PVG_OWNER_CHILD_DOORBELL &&
         offset != PVG_OWNER_CHILD_REPLAY_DOORBELL) ||
        !pvg_vulkan_owner_channel_enabled(data) ||
        s->task_owner_seq >= PVG_OWNER_MAX_RECORDS) {
        return;
    }
    s->task_owner_seq++;
    tpidr = pvg_vulkan_owner_kptr(pvg_vulkan_owner_tpidr_el1());
    ttbr0 = pvg_vulkan_owner_ttbr0_el1();
    thread = tpidr;
    if (!pvg_vulkan_owner_thread_valid(s, thread, &tro)) {
        if (pvg_vulkan_owner_read_kva(s,
                                      tpidr + PVG_OWNER_CPU_ACTIVE_THREAD,
                                      &thread_raw, sizeof(thread_raw))) {
            thread = pvg_vulkan_owner_kptr(thread_raw);
        }
        if (!pvg_vulkan_owner_thread_valid(s, thread, &tro)) {
            thread = 0;
            tro = 0;
        }
    }
    if (tro &&
        pvg_vulkan_owner_read_kva(s, tro + PVG_OWNER_TRO_PROC,
                                  &proc_raw, sizeof(proc_raw)) &&
        pvg_vulkan_owner_read_kva(s, tro + PVG_OWNER_TRO_TASK,
                                  &task_raw, sizeof(task_raw))) {
        proc = pvg_vulkan_owner_kptr(proc_raw);
        task = pvg_vulkan_owner_kptr(task_raw);
        if (pvg_vulkan_owner_read_kva(s, proc + PVG_OWNER_PROC_PID,
                                      &pid, sizeof(pid)) &&
            pvg_vulkan_owner_read_kva(s, proc + PVG_OWNER_PROC_COMM,
                                      comm, sizeof(comm) - 1)) {
            for (i = 0; i < sizeof(comm) - 1 && comm[i]; i++) {
                if ((unsigned char)comm[i] < 0x20 ||
                    (unsigned char)comm[i] >= 0x7f) {
                    comm[i] = '?';
                }
            }
            valid = true;
        }
    } else {
        proc = 0;
        task = 0;
    }
    if (valid) {
        user_valid = pvg_vulkan_owner_user_state(
            s, thread, &upcb, &user_pc, &user_lr, &user_sp, &user_fp);
        if (user_valid) {
            user_depth = pvg_vulkan_owner_user_frames(
                s, ttbr0, user_fp, user_frames, G_N_ELEMENTS(user_frames));
            user_candidate_count = pvg_vulkan_owner_user_stack_candidates(
                s, ttbr0, user_sp, user_candidate_offsets, user_candidates,
                G_N_ELEMENTS(user_candidates));
        }
    }

    regs_gpa = ((uint64_t)s->task_owner_root_page <<
                PVG_OWNER_PAGE_SHIFT) + PVG_OWNER_CHILD_REGS +
               (data - 1) * PVG_OWNER_CHILD_STRIDE;
    if (!s->task_owner_root_page ||
        !pvg_vulkan_owner_read_gpa(s, regs_gpa + PVG_OWNER_CHILD_HEAD,
                                   &head, sizeof(head)) ||
        !pvg_vulkan_owner_read_gpa(s, regs_gpa + PVG_OWNER_CHILD_TAIL,
                                   &tail, sizeof(tail)) ||
        !pvg_vulkan_owner_read_gpa(s, regs_gpa + PVG_OWNER_CHILD_BASE_PFN,
                                   &base_pfn, sizeof(base_pfn))) {
        head = tail = base_pfn = 0;
        valid = false;
    }

    qemu_log("PVG_TASK_OWNER seq=%" PRIu64 " cpu=%d ch=%" PRIu64
             " head=%u tail=%u base_pfn=%#x valid=%u tpidr=%#" PRIx64
             " thread=%#" PRIx64 " task=%#" PRIx64 " proc=%#" PRIx64
             " pid=%u comm=%s user=%u ttbr0=%#" PRIx64 " upcb=%#" PRIx64
             " pc=%#" PRIx64 " lr=%#" PRIx64 " sp=%#" PRIx64
             " fp=%#" PRIx64 "\n",
             s->task_owner_seq, cs ? cs->cpu_index : -1, data,
             head, tail, base_pfn, valid ? 1 : 0, tpidr, thread,
             task, proc, pid, valid ? comm : "-", user_valid ? 1 : 0,
             ttbr0, upcb, user_pc, user_lr, user_sp, user_fp);
    if (user_valid) {
        char frame_text[PVG_OWNER_STACK_MAX * 20 + 1] = { 0 };
        size_t used = 0;

        for (i = 0; i < user_depth && used < sizeof(frame_text); i++) {
            used += g_snprintf(frame_text + used, sizeof(frame_text) - used,
                               "%s%#" PRIx64, i ? "," : "", user_frames[i]);
        }
        qemu_log("PVG_TASK_STACK seq=%" PRIu64 " depth=%zu frames=%s\n",
                 s->task_owner_seq, user_depth,
                 user_depth ? frame_text : "-");
        if (user_candidate_count) {
            char candidate_text[PVG_OWNER_STACK_CANDIDATE_MAX * 32 + 1] = { 0 };
            size_t candidate_used = 0;

            for (i = 0; i < user_candidate_count &&
                        candidate_used < sizeof(candidate_text); i++) {
                candidate_used += g_snprintf(
                    candidate_text + candidate_used,
                    sizeof(candidate_text) - candidate_used,
                    "%s+%#x:%#" PRIx64, i ? "," : "",
                    user_candidate_offsets[i], user_candidates[i]);
            }
            qemu_log("PVG_TASK_STACK_SCAN seq=%" PRIu64
                     " candidates=%zu words=%s\n",
                     s->task_owner_seq, user_candidate_count, candidate_text);
        }
    }
}

static uint64_t pvg_vulkan_mmio_gfx_read(void *opaque, hwaddr offset,
                                      unsigned size)
{
    PVGVGPUMMIOState *s = opaque;
    uint64_t val = 0;

    if (s->rust_handle == 0) {
        return 0;
    }
    if (pvg_vulkan_qemu_gfx_read(s->rust_handle, offset, size, &val) != PVG_VULKAN_QEMU_OK) {
        qemu_log_mask(LOG_GUEST_ERROR,
                      "%s: gfx read failed offset=0x%" HWADDR_PRIx " size=%u\n",
                      TYPE_PVG_VULKAN_MMIO, offset, size);
        return 0;
    }
    trace_pvg_vulkan_mmio_gfx_read(offset, val);
    return val;
}

static void pvg_vulkan_mmio_gfx_write(void *opaque, hwaddr offset, uint64_t data,
                                   unsigned size)
{
    PVGVGPUMMIOState *s = opaque;

    if (s->rust_handle == 0) {
        return;
    }
    trace_pvg_vulkan_mmio_gfx_write(offset, data);
    if (size == 4 && offset == PVG_OWNER_ROOT_PAGE_WRITE) {
        s->task_owner_root_page = data;
    }
    pvg_vulkan_mmio_note_task_owner(s, offset, data, size);
    /*
     * Before the register write, not after: this is the guest handing the
     * device work, so every guest store ordered before the handoff must be
     * observed before anything that work does can reuse a host-side copy of
     * those pages. Harvesting here is also the only place it can happen — the
     * accelerator's dirty-log sync needs the BQL, which a vCPU MMIO write
     * holds and the drain thread must never take.
     */
    pvg_vulkan_dirty_harvest(s->dirty);
    if (pvg_vulkan_qemu_gfx_write(s->rust_handle, offset, data, size) != PVG_VULKAN_QEMU_OK) {
        qemu_log_mask(LOG_GUEST_ERROR,
                      "%s: gfx write failed offset=0x%" HWADDR_PRIx
                      " data=0x%" PRIx64 " size=%u\n",
                      TYPE_PVG_VULKAN_MMIO, offset, data, size);
        return;
    }
    /* Drain may have enqueued scanout/IRQ under the doorbell MMIO path. */
    pvg_vulkan_mmio_deliver_actions(s);
}

static uint64_t pvg_vulkan_mmio_iosfc_read(void *opaque, hwaddr offset,
                                        unsigned size)
{
    PVGVGPUMMIOState *s = opaque;
    uint64_t val = 0;

    if (s->rust_handle == 0) {
        return 0;
    }
    if (pvg_vulkan_qemu_iosfc_read(s->rust_handle, offset, size, &val) !=
        PVG_VULKAN_QEMU_OK) {
        qemu_log_mask(LOG_GUEST_ERROR,
                      "%s: iosfc read failed offset=0x%" HWADDR_PRIx
                      " size=%u\n",
                      TYPE_PVG_VULKAN_MMIO, offset, size);
        return 0;
    }
    trace_pvg_vulkan_mmio_iosfc_read(offset, val);
    return val;
}

static void pvg_vulkan_mmio_iosfc_write(void *opaque, hwaddr offset, uint64_t data,
                                     unsigned size)
{
    PVGVGPUMMIOState *s = opaque;

    if (s->rust_handle == 0) {
        return;
    }
    trace_pvg_vulkan_mmio_iosfc_write(offset, data);
    /*
     * The same reason as the gfx path, and both are needed: this shim exposes
     * two guest-facing register windows, and either can be the write that hands
     * the device work. Harvesting on only one would leave the guest-write
     * witness a whole submission stale on whichever rail the guest happens to
     * use. Cheap when nothing has read a generation since the last harvest, so
     * covering both costs a predicate, not a sync.
     */
    pvg_vulkan_dirty_harvest(s->dirty);
    if (pvg_vulkan_qemu_iosfc_write(s->rust_handle, offset, data, size) !=
        PVG_VULKAN_QEMU_OK) {
        qemu_log_mask(LOG_GUEST_ERROR,
                      "%s: iosfc write failed offset=0x%" HWADDR_PRIx
                      " data=0x%" PRIx64 " size=%u\n",
                      TYPE_PVG_VULKAN_MMIO, offset, data, size);
        return;
    }
    pvg_vulkan_mmio_deliver_actions(s);
}

static const MemoryRegionOps pvg_vulkan_mmio_gfx_ops = {
    .read = pvg_vulkan_mmio_gfx_read,
    .write = pvg_vulkan_mmio_gfx_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = {
        .min_access_size = 4,
        .max_access_size = 8,
    },
    .impl = {
        .min_access_size = 4,
        .max_access_size = 8,
    },
};

static const MemoryRegionOps pvg_vulkan_mmio_iosfc_ops = {
    .read = pvg_vulkan_mmio_iosfc_read,
    .write = pvg_vulkan_mmio_iosfc_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = {
        .min_access_size = 4,
        .max_access_size = 8,
    },
    .impl = {
        .min_access_size = 4,
        .max_access_size = 8,
    },
};

/* ---------- Lifecycle ---------- */

static void pvg_vulkan_mmio_init(Object *obj)
{
    PVGVGPUMMIOState *s = PVG_VULKAN_MMIO(obj);
    SysBusDevice *sbd = SYS_BUS_DEVICE(obj);

    /*
     * Same sysbus layout as apple-gfx-mmio: mmio 0/irq 0 = gfx,
     * mmio 1/irq 1 = IOSurface mapper.
     */
    memory_region_init_io(&s->iomem_gfx, obj, &pvg_vulkan_mmio_gfx_ops, s,
                          TYPE_PVG_VULKAN_MMIO ".gfx",
                          PVG_VULKAN_GFX_MMIO_SIZE);
    memory_region_init_io(&s->iomem_iosfc, obj, &pvg_vulkan_mmio_iosfc_ops, s,
                          TYPE_PVG_VULKAN_MMIO ".iosfc",
                          PVG_VULKAN_MMIO_IOSFC_MMIO_SIZE);
    sysbus_init_mmio(sbd, &s->iomem_gfx);
    sysbus_init_mmio(sbd, &s->iomem_iosfc);
    sysbus_init_irq(sbd, &s->irq_gfx);
    sysbus_init_irq(sbd, &s->irq_iosfc);

    s->rust_handle = 0;
    s->con = NULL;
    s->surface = NULL;
    s->new_frame_ready = false;
    s->poll_timer = NULL;
    s->action_bh = NULL;
    s->drain_pending = false;
    s->drain_stopping = false;
    s->drain_started = false;
    s->page_views = g_array_new(false, false,
                                sizeof(PVGVGPUMMIOPageView));
    memset(&s->host_ops, 0, sizeof(s->host_ops));
}

static void pvg_vulkan_mmio_realize(DeviceState *dev, Error **errp)
{
    PVGVGPUMMIOState *s = PVG_VULKAN_MMIO(dev);
    PVGVgpuQemuCreateInfo info;
    PVGVgpuQemuDevice out = {
        .abi_version = 0,
        .struct_size = 0,
        .handle = 0,
    };
    char backend[32];
    int rc;

    if (pvg_vulkan_qemu_abi_version() != PVG_VULKAN_QEMU_ABI_VERSION) {
        error_setg(errp,
                   "%s: ABI version mismatch (header %u, staticlib %u)",
                   TYPE_PVG_VULKAN_MMIO, PVG_VULKAN_QEMU_ABI_VERSION,
                   pvg_vulkan_qemu_abi_version());
        return;
    }

    s->host_ops = (PVGVgpuHostOps){
        .abi_version = PVG_VULKAN_QEMU_ABI_VERSION,
        .struct_size = sizeof(PVGVgpuHostOps),
        .ctx = s,
        .read_gpa = pvg_vulkan_shim_read_gpa,
        .write_gpa = pvg_vulkan_shim_write_gpa,
        .mono_ns = pvg_vulkan_shim_mono_ns,
        .schedule_bh = pvg_vulkan_mmio_schedule_bh,
        .read_kva = pvg_vulkan_shim_read_kva,
        .read_xreg = pvg_vulkan_mmio_read_xreg,
        .map_pages = pvg_vulkan_mmio_map_pages,
        .unmap_pages = pvg_vulkan_mmio_unmap_pages,
        /*
         * Where guest RAM lives. The same implementation the PCI shim points
         * at: it reads the system address space and never builds a view, so the
         * mach_vm_remap lifetime this shim owns for map_pages does not apply
         * and there is nothing bus-specific left to hold.
         *
         * This is also why the import rail does not re-open the retention that
         * map_pages_stable below refuses. An import is over the RAMBlock these
         * spans name, never over a packed remap view, and a fragmented surface
         * is several offsets inside one span rather than a view somebody has to
         * keep alive until teardown.
         */
        .guest_ram_regions = pvg_vulkan_shim_guest_ram_regions,
        .is_ram_gpa = pvg_vulkan_shim_is_ram_gpa,
        .notify_actions = pvg_vulkan_mmio_notify_actions,
        /*
         * 0: a fragmented list gets a packed mach_vm_remap view whose lifetime
         * the caller owns and ends through unmap_pages. Only a pointer that
         * needs no release at all may claim 1, and this shim cannot promise
         * that without knowing the run was host-contiguous.
         * The GPU rail does not read this and must not: it imports the spans
         * guest_ram_regions names, which are RAMBlock mappings this shim never
         * built and never releases.
         */
#if defined(CONFIG_DARWIN)
        .map_pages_stable = 0,
#else
        /* Every successful non-Darwin map is a direct RAMBlock alias. */
        .map_pages_stable = 1,
#endif
        .track_guest_writes = pvg_vulkan_mmio_track_guest_writes,
        .untrack_guest_writes = pvg_vulkan_mmio_untrack_guest_writes,
        .guest_write_gen = pvg_vulkan_mmio_guest_write_gen,
        .guest_written_pages = pvg_vulkan_mmio_guest_written_pages,
    };
    s->dirty = pvg_vulkan_dirty_new();
    qemu_mutex_init(&s->drain_mutex);
    qemu_cond_init(&s->drain_cond);
    s->action_bh = aio_bh_new(qemu_get_aio_context(),
                              pvg_vulkan_mmio_action_bh, s);

    info = (PVGVgpuQemuCreateInfo){
        .abi_version = PVG_VULKAN_QEMU_ABI_VERSION,
        .struct_size = sizeof(PVGVgpuQemuCreateInfo),
        .host_ops = &s->host_ops,
        /* arm64e / vmapple guest: 16 KiB pages. */
        .guest_page_shift = PVG_VULKAN_GUEST_PAGE_SHIFT_ARM64E,
    };

    rc = pvg_vulkan_qemu_device_create(&info, &out);
    if (rc != PVG_VULKAN_QEMU_OK || out.handle == 0) {
        error_setg(errp, "%s: pvg_vulkan_qemu_device_create failed (rc=%d)",
                   TYPE_PVG_VULKAN_MMIO, rc);
        qemu_bh_delete(s->action_bh);
        s->action_bh = NULL;
        qemu_cond_destroy(&s->drain_cond);
        qemu_mutex_destroy(&s->drain_mutex);
        pvg_vulkan_dirty_free(s->dirty);
        s->dirty = NULL;
        return;
    }
    s->rust_handle = out.handle;
    qemu_thread_create(&s->drain_thread, "pvg-vulkan-mmio-drain",
                       pvg_vulkan_mmio_drain_thread, s,
                       QEMU_THREAD_JOINABLE);
    s->drain_started = true;

    /*
     * Console only at realize (apple-gfx / archive apple-pv-gpu). Surface size
     * comes from the first ScanoutUpdate (guest-presented geom via Rust), the
     * same role as PGDisplay modeChangeHandler → set_mode. Optional black
     * preferred-mode surface matches archive mode-list EFI boot dims so the
     * cocoa window is not zero-sized before the first present.
     */
    s->con = qemu_graphic_console_create(dev, 0, &pvg_vulkan_mmio_fb_ops, s);
    pvg_vulkan_mmio_set_mode(s, PVG_VULKAN_EFI_BOOT_WIDTH, PVG_VULKAN_EFI_BOOT_HEIGHT);
    if (s->surface) {
        memset(surface_data(s->surface), 0,
               (size_t)surface_stride(s->surface) * PVG_VULKAN_EFI_BOOT_HEIGHT);
        qemu_console_update_full(s->con);
    }
    /* Hidden software cursor until the guest sends a glyph/show. */
    qemu_console_set_cursor(s->con, cursor_builtin_hidden());
    qemu_console_set_mouse(s->con, 0, 0, false);

    /*
     * device_poll owns protocol progress (including display vblank), not just
     * the optional Rust host window.  Headless Linux publishes through QEMU's
     * console, so tying this timer to window_start leaves macOS permanently at
     * its bootstrap IRQ sequence and it never submits the first frame.
     */
    s->poll_timer = timer_new_ms(QEMU_CLOCK_HOST,
                                 pvg_vulkan_mmio_poll_tick, s);
    timer_mod(s->poll_timer, qemu_clock_get_ms(QEMU_CLOCK_HOST));

    rc = pvg_vulkan_qemu_window_start(s->rust_handle, PVG_VULKAN_EFI_BOOT_WIDTH,
                                      PVG_VULKAN_EFI_BOOT_HEIGHT);
    if (rc == PVG_VULKAN_QEMU_OK) {
#if defined(CONFIG_DARWIN)
        pvg_vulkan_mmio_window_owner = s;
        qemu_main = pvg_vulkan_mmio_window_main_loop;
#endif
    } else {
        qemu_log_mask(LOG_GUEST_ERROR,
                      "%s: host window unavailable rc=%d; using QEMU display\n",
                      TYPE_PVG_VULKAN_MMIO, rc);
    }

    backend[0] = '\0';
    pvg_vulkan_qemu_backend_name(backend, sizeof(backend));
    trace_pvg_vulkan_mmio_realize(s->rust_handle, backend);
}

static void pvg_vulkan_mmio_unrealize(DeviceState *dev)
{
    PVGVGPUMMIOState *s = PVG_VULKAN_MMIO(dev);

    if (s->poll_timer) {
        timer_del(s->poll_timer);
        timer_free(s->poll_timer);
        s->poll_timer = NULL;
    }
    if (s->drain_started) {
        qemu_mutex_lock(&s->drain_mutex);
        s->drain_stopping = true;
        qemu_cond_signal(&s->drain_cond);
        qemu_mutex_unlock(&s->drain_mutex);
        qemu_thread_join(&s->drain_thread);
        s->drain_started = false;
    }
    if (s->action_bh) {
        qemu_bh_delete(s->action_bh);
        s->action_bh = NULL;
    }
    if (s->rust_handle != 0) {
        pvg_vulkan_qemu_window_stop(s->rust_handle);
        pvg_vulkan_qemu_device_destroy(s->rust_handle);
        s->rust_handle = 0;
    }
#if defined(CONFIG_DARWIN)
    if (pvg_vulkan_mmio_window_owner == s) {
        pvg_vulkan_mmio_window_owner = NULL;
    }
#endif
    /* After the Rust device is destroyed: no tracked set may outlive the
     * token holder, and the free turns region logging back off. */
    pvg_vulkan_dirty_free(s->dirty);
    s->dirty = NULL;
    qemu_cond_destroy(&s->drain_cond);
    qemu_mutex_destroy(&s->drain_mutex);
    pvg_vulkan_mmio_free_page_views(s);
    g_clear_pointer(&s->page_views, g_array_unref);
    if (s->con) {
        qemu_console_set_surface(s->con, NULL);
    }
    s->surface = NULL;
}

static void pvg_vulkan_mmio_reset(DeviceState *dev)
{
    PVGVGPUMMIOState *s = PVG_VULKAN_MMIO(dev);

    if (s->rust_handle != 0) {
        pvg_vulkan_qemu_device_reset(s->rust_handle);
    }
    qemu_mutex_lock(&s->drain_mutex);
    s->drain_pending = false;
    qemu_mutex_unlock(&s->drain_mutex);
    pvg_vulkan_mmio_free_page_views(s);
    /* Edge-triggered completion IRQs; leave lines deasserted at reset. */
    qemu_set_irq(s->irq_gfx, 0);
    qemu_set_irq(s->irq_iosfc, 0);
    s->new_frame_ready = false;

    /* Restore EFI black surface. */
    pvg_vulkan_mmio_set_mode(s, PVG_VULKAN_EFI_BOOT_WIDTH, PVG_VULKAN_EFI_BOOT_HEIGHT);
    if (s->surface && s->con) {
        memset(surface_data(s->surface), 0,
               (size_t)surface_stride(s->surface) * PVG_VULKAN_EFI_BOOT_HEIGHT);
        qemu_console_set_cursor(s->con, cursor_builtin_hidden());
        qemu_console_set_mouse(s->con, 0, 0, false);
        s->new_frame_ready = true;
        qemu_console_update_full(s->con);
        s->new_frame_ready = false;
    }
}

static void pvg_vulkan_mmio_class_init(ObjectClass *klass, const void *data)
{
    DeviceClass *dc = DEVICE_CLASS(klass);

    dc->desc = "macOS Paravirtualized GPU (Rust host path)";
    dc->realize = pvg_vulkan_mmio_realize;
    dc->unrealize = pvg_vulkan_mmio_unrealize;
    device_class_set_legacy_reset(dc, pvg_vulkan_mmio_reset);
    /* Created by the vmapple machine (gfx-device property), never -device. */
    dc->user_creatable = false;
    dc->hotpluggable = false;
}

static const TypeInfo pvg_vulkan_mmio_types[] = {
    {
        .name = TYPE_PVG_VULKAN_MMIO,
        .parent = TYPE_SYS_BUS_DEVICE,
        .instance_size = sizeof(PVGVGPUMMIOState),
        .instance_init = pvg_vulkan_mmio_init,
        .class_init = pvg_vulkan_mmio_class_init,
    },
};

DEFINE_TYPES(pvg_vulkan_mmio_types)
