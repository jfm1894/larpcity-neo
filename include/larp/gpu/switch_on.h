// The C++ GPU layer's switch-on (SWITCH-ON.md parts a, b and j; Windows): every install()/fill_*() on master in
// the order they must run, the shader translator's table (shader_cache::TranslatorHooks) from larp_shader's own
// emit, and the runtime's table (hle::GpuHooks) from the C++ modules, in place of the Rust layer's
// (ffi::rust_gpu::install()). Compiled in, called only when the GPU layer chosen is the C++ one
// (switch_on_if_selected: LARP_GPU=cpp); the Rust layer stays the default and nothing here runs then. The two
// layers never both fill the tables of one process.
//
// Not here yet (host-21, SWITCH-ON.md part j): the GpuEntry (C++ device creation that makes the Host, and the
// rest), the window-input / every-report / present callbacks, regions::mapped_pages_from, the Host-bound entries
// of part b ("host-21's own wiring"), the steps still to land (host-17/18, f7, G2-G11, patches) and the front
// end's layer::cpp() branches (part c).
#pragma once

#include <array>

#include "larp/core/base.h"

namespace larp::hle {
struct GpuHooks;
}

namespace larp::gpu {

// Whether this process's GPU layer is the C++ one: LARP_GPU=cpp. Anything else, or unset: the Rust layer.
[[nodiscard]] bool cpp_gpu_selected() noexcept;

// Every install()/fill_*() on master in order (part a), then fill_translator_hooks() and the runtime's table
// (built once from hle::gpu_hooks(), which capture::install() and host::fill_window_hooks() wrote to, plus
// fill_runtime_hooks(), then hle::set_gpu_hooks). Once per process: later calls do nothing. Before the title's
// imports are bound.
void switch_on();
// switch_on() when cpp_gpu_selected(); false (and nothing filled) when not.
bool switch_on_if_selected();
// Whether switch_on() ran in this process.
[[nodiscard]] bool switched_on() noexcept;

// shader_cache::TranslatorHooks' every entry from larp_shader's emit (translate, translate_quad_masked, build,
// host_uses_wave32, differs_by_diagnostics, rules_for, live_quads_fell_back, quad_mask_ps, rect_list_gs,
// sites_listed); descriptor's view limits kept in emit (DescriptorHooks emit_set_view_heap_limit,
// emit_view_heap_limit, emit_set_view_title_limit, emit_view_title_limit) and PipelineHooks'
// descriptor_probe_view_limit. Each table read first, the other entries kept.
void fill_translator_hooks();

// The runtime's entries with a C++ counterpart on master, into a table being made: watch's (kernel_*,
// title_memory_*), capture_key, alt_enter, title_sleep, save_pipeline_cache, overlay_perf_toggle, holding_input,
// frame_current, mips_destination/landed/dropped, on_frame_thread, on_report, regions_reserved, hdr_display_info.
// Left null: passrec_key/passrec_on (passrec.rs is diagnostics only), wcdemand_on_demand/wcdemand_reserved (G5).
void fill_runtime_hooks(hle::GpuHooks& hooks);

namespace switch_on_detail {
// shader_cache.rs's build() as patched by upstream/0105 and 0106: BLAKE3 of the translator's sources (the C++
// library's own, shader::sources(), each as its length and bytes), the loop limit, the view heap's null slot and
// the end of the title's slots (after descriptor::host::probe_view_limit), the host's wave mode, whether the host
// is NVIDIA's, every switch a translation reads (name, '=', value when set, 0) and the clean-up passes. No
// package version (0106). Made once; what the TranslatorHooks entry answers.
[[nodiscard]] std::array<u8, 32> build_digest();
}  // namespace switch_on_detail

}  // namespace larp::gpu
