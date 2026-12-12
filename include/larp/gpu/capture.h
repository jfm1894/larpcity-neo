// Presented frames written to PNG files, to see what reaches the screen (port of larp-gpu capture.rs at 06c7b857,
// lines 1-440 but its diagnostics): with `LARP_CAPTURE=<folder>`, every frame whose number is a power of two is
// saved as `frame-<n>.png` at half size; so are the frames `LARP_CAPTURE_FRAMES` lists, the frames asked for on
// demand (`key`, F7; or a file named `now` in the folder), and with `LARP_CAPTURE_WORLD` frames around the first
// one that ran 500 draws or more (`frame_drew`).
//
// Every call outside the module is a `CaptureCalls` entry (capture_win.cpp fills the real ones): the environment,
// larp_core::switch::on, queue::presented, the files, the compressor, the picture's thread, the log and the D3D12
// calls of read_back_of/save_read_back. The refdiff and the unit tests run on stand-ins.
//
// Known difference: the release compresses the picture with zlib-rs at level 3; the real compressor here writes the
// zlib stream with stored (uncompressed) deflate blocks (`zlib_stored`): the PNGs are valid and larger. The level-3
// encoder is a later step (gpu-mods-d-6).
//
// Not ported: what only the Rust's `diagnostics` feature builds (the operations' lines, the ring of lines before
// the world, the target dumps, cells, bytes, probes and levels).
//
// This header brings in windows.h, whose `interface` macro breaks gpu/shader_replace.h: a file that needs both
// includes that one first.
#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d12.h>

#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/log.h"

namespace larp::hle {
struct GpuHooks;
}

namespace larp::gpu::capture {

// Every call capture.rs makes outside itself. set_capture_calls fills null entries with the real ones.
struct CaptureCalls {
  // std::env::var_os (WTF-8; nullopt: unset). std::env::var is this when the value is UTF-8.
  std::optional<std::string> (*env)(std::string_view name) = nullptr;
  // larp_core::switch::on(name).
  bool (*switch_on)(std::string_view name) = nullptr;
  // queue::presented.
  u64 (*presented)() = nullptr;
  // std::fs::remove_file(path).is_ok().
  bool (*remove_file)(std::string_view path) = nullptr;
  // std::fs::write(path, bytes): nullopt, or the io::Error's Display.
  std::optional<std::string> (*write_file)(std::string_view path, std::span<const u8> bytes) = nullptr;
  // The zlib stream of `raw` (the release: zlib_rs::compress_slice at level 3; the real one here: zlib_stored).
  std::vector<u8> (*compress)(std::span<const u8> raw) = nullptr;
  // std::thread::Builder::new().name(name).spawn(work): nullopt (`work` runs on that thread), or the io::Error's
  // Display (`work` is dropped unrun).
  std::optional<std::string> (*spawn)(std::string_view name, std::function<void()> work) = nullptr;
  // The module's tracing lines (target larp_gpu::capture): Warn, Debug or Trace; the text is the message with its
  // fields after it (" key=value").
  void (*log)(Level level, std::string_view text) = nullptr;
  // ID3D12Resource::GetDesc.
  D3D12_RESOURCE_DESC (*get_desc)(ID3D12Resource* resource) = nullptr;
  // ID3D12Device::GetCopyableFootprints(desc, sub, 1, 0, &footprint, null, null, &total).
  void (*copyable_footprints)(ID3D12Device* device, const D3D12_RESOURCE_DESC& desc, u32 sub,
                              D3D12_PLACED_SUBRESOURCE_FOOTPRINT& footprint, u64& total) = nullptr;
  // ID3D12Device::CreateCommittedResource(heap, flags, desc, state, no clear value): its HRESULT; `out` is the
  // resource made (a reference the caller owns), or null.
  HRESULT (*create_committed)(ID3D12Device* device, const D3D12_HEAP_PROPERTIES& heap, D3D12_HEAP_FLAGS flags,
                              const D3D12_RESOURCE_DESC& desc, D3D12_RESOURCE_STATES state,
                              ID3D12Resource** out) = nullptr;
  // hostmem::committed(Pool::Diagnostics, heap, resource).
  void (*committed)(const D3D12_HEAP_PROPERTIES& heap, ID3D12Resource* resource) = nullptr;
  // ID3D12GraphicsCommandList::CopyTextureRegion(to, 0, 0, 0, from, no box).
  void (*copy_texture_region)(ID3D12GraphicsCommandList* list, const D3D12_TEXTURE_COPY_LOCATION& to,
                              const D3D12_TEXTURE_COPY_LOCATION& from) = nullptr;
  // ID3D12Resource::Map(0, no range, &data) and Unmap(0, no range).
  HRESULT (*map)(ID3D12Resource* resource, void** data) = nullptr;
  void (*unmap)(ID3D12Resource* resource) = nullptr;
};

[[nodiscard]] const CaptureCalls& capture_calls() noexcept;
// Replaces the table (null entries: the real ones). Save and put back.
void set_capture_calls(const CaptureCalls& calls) noexcept;
// The real entries (capture_win.cpp).
[[nodiscard]] CaptureCalls real_capture_calls();

// The folder frames go to, if capturing (`LARP_CAPTURE`, read once; WTF-8, as the Rust's PathBuf).
[[nodiscard]] const std::optional<std::string>& folder();
// The capture key was pressed: the frame three presents ahead is captured (warns and does nothing without a
// folder).
void key();
// Whether frame `n` is one `LARP_CAPTURE_FRAMES` lists, one asked for on demand, or (`LARP_CAPTURE_WORLD`) the
// 2nd, 6th, 30th or 80th after the world's first. At a new `n`, a file named `now` in the folder (removed here)
// asks for frame n + 2.
[[nodiscard]] bool listed(u64 n);
// At the present of `frame`: the draws run on the host so far (`QueueHooks::capture_frame_drew`).
void frame_drew(u64 frame, u64 drawn);
// Whether frame `n` is saved.
[[nodiscard]] bool wanted(u64 n);
// Saves 8-bit RGBA or BGRA rows (`pitch` bytes apart; rows[(height - 1) * pitch + width * 4) at least) as frame
// `n`, at half size; compressed and written on a thread of its own.
void save(u64 n, u32 width, u32 height, usize pitch, bool bgra, std::span<const u8> rows);

// A readback buffer and where in it the texture's rows land.
struct ReadBack {
  // A reference the caller owns (the Rust's ID3D12Resource, released when dropped).
  ID3D12Resource* buffer = nullptr;
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
};
// Records a copy of `texture` (in the copy-source state) into a readback buffer.
[[nodiscard]] std::optional<ReadBack> read_back(ID3D12Device* device, ID3D12GraphicsCommandList* list,
                                                ID3D12Resource* texture);
// Saves a frame read back by `read_back` (8-bit colour only).
void save_read_back(u64 frame, ID3D12Resource* buffer, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& footprint);

// A zlib (RFC 1950) stream of `raw` in stored deflate blocks of at most 65535 bytes: header 78 01, the blocks,
// Adler-32. The real compressor until the level-3 encoder (gpu-mods-d-6).
[[nodiscard]] std::vector<u8> zlib_stored(std::span<const u8> raw);

// Fills queue's QueueHooks::capture_frame_drew and the runtime's hle::GpuHooks::capture_key (each table read
// first, the other entries kept).
void install();
// The runtime's entry alone, into a table being made (as watch::fill_gpu_hooks).
void fill_gpu_hooks(hle::GpuHooks& hooks);

namespace detail {
// The PNG writer's pieces (capture.rs chunk, crc32).
[[nodiscard]] u32 crc32(std::span<const u8> bytes) noexcept;
void chunk(std::vector<u8>& png, const char (&kind)[5], std::span<const u8> data);
// save's `save_as`: `<name>.png`.
void save_as(std::string_view name, u32 width, u32 height, usize pitch, bool bgra, std::span<const u8> rows);
// read_back of subresource `sub`.
[[nodiscard]] std::optional<ReadBack> read_back_of(ID3D12Device* device, ID3D12GraphicsCommandList* list,
                                                   ID3D12Resource* texture, u32 sub);
// capture.rs's on_demand and world_on.
[[nodiscard]] bool on_demand(u64 frame);
[[nodiscard]] bool world_on();
// NOW (the frame asked for on demand) and WORLD (the world's first frame); u64 max for none.
[[nodiscard]] u64 now() noexcept;
[[nodiscard]] u64 world() noexcept;
// Starts afresh, for tests: the variables are read again, NOW/WORLD none, frame_drew's last count 0, listed's
// last frame none.
void forget_for_tests() noexcept;
}  // namespace detail

}  // namespace larp::gpu::capture
