// The C++ GPU layer's switch-on, SWITCH-ON.md part j section 4 (gpu-mods-b sw2*; Windows): the hook entries whose
// code is on master but which no install()/fill_*() of the modules fills, each pointed at the function the Rust
// calls there. Called by gpu::switch_on() (switch_on_win.cpp), each in its place; nothing else calls them. Each
// table is read first and its other entries kept.
#pragma once

namespace larp::gpu {

// sw2a, items 24-26: what the modules ask of host.rs.
// CreateCalls::build_name (the exe's LARP_BUILD_NAME, trimmed; "dev" when empty); FrameHooks::host_tick
// (host::tick); host::fill_texsends_hooks() (LookupHooks::card_ready); the Host-bound entries: LookupHooks retire,
// retire_release, references, retired_waiting, trail, private_resident; ShadowHooks::retire; HeapfeedHooks,
// ResourceHooks, TexeventsHooks host_retire and descriptor::host HostHooks::retire; StageHooks host_retire_release,
// host_reap_now; TexeventsHooks host_finished, host_started, host_frame_thread, host_device, host_upload_buffer,
// host_name; StagingHooks host_finished, host_upload_buffer, host_name; AllocatorsHooks host_device, host_fail;
// BarriersHooks::host_fail; PoolheapHooks and OwnedslabHooks host_device, host_name; ResourceHooks host_device,
// host_device10, host_uav_buffer, host_note_texture; PipelineHooks host_device, host_mesh_shaders,
// host_depth_bounds, host_name, host_trail, host_private_resident, host_is_amd, host_nvidia_driver_version,
// host_is_nvidia_blackwell; HostHooks device, log_video_memory, card_mapped_buffer, upload_buffer, name; ListHooks
// host_uav_buffer, host_read_back_buffer; PagerHooks::host_adapter_memory; HudlessHooks::host_swap_format;
// PresentHooks host_upload_buffer, host_video_memory_groups, host_device; QueueHooks host, host_frame_thread,
// host_present, and with it resource_host_side, resource_host_copy (item 29: the textures host_present is given);
// WideHooks::frame_thread; AdapterCalls exit, frame.
void fill_switch_hooks();

// sw2b, items 27-28 (switch_shadow_hooks_win.cpp): what the modules ask of shadow.rs and regions.rs.
// descriptor::host HostHooks shadow_found, shadow_offset, shadow_gpu, shadow_buffer, shadow_host_shape,
// shadow_on_element, shadow_has_grids, shadow_view_extent, shadow_used_again; ListHooks shadow_left, shadow_offset,
// shadow_buffer, shadow_refresh, shadow_gpu_writes, regions_owned, regions_touches_owned, regions_touches_taken,
// regions_refused; ResourceHooks shadow_register, shadow_unregister; LookupHooks feed_fill, pool_hold,
// placed_textures; RegionsHooks::owned_copies; StageHooks regions_told, regions_graphics_heap; PoolheapHooks
// regions_pool_range_of, regions_pool_placements, regions_pool_ranges, regions_pool_pages.
void fill_switch_shadow_hooks();

// sw2c, item 29 (switch_module_hooks_win.cpp): what the modules ask of the other ported modules. FrameHooks
// reflex_submit_begin, slept; QueueHooks reflex_present_begin, reflex_present_end; PipelineHooks
// rt_is_positions_slot, overlay_show_at_top (make.rs's progress_panel), overlay_hide_top; ListHooks
// bufobj_destination, bufobj_in_one; DlssfgCalls card_times, zones_begin, zones_close, zones_not_sent,
// zones_landed, zones_mark; TablefillCalls::times; PresentHooks hostmem_card, cardmem_target;
// SharpenCalls::upscaler; ShowCalls native_output, capture_wanted, capture_listed, capture_read_back,
// capture_save_read_back; BatchCalls watch_kept, watch_ask_ahead, watch_ask_ahead_done, watch_wrote,
// watch_ask_once_end; PixHooks and PipelineHooks::pix_capturing (pix_module.h); PagerHooks::texevents_placed_in.
void fill_switch_module_hooks();

// h21d, items 22-23 (switch_create_hooks_win.cpp): CreateCalls adapter_found (emit's set_host_nvidia),
// pipeline_identity, set_windows_identity; neo::card CardCalls::host_adapter_luid.
void fill_switch_create_hooks();

}  // namespace larp::gpu
