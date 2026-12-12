// host.rs's Deferred, what a list does on the CPU when it is submitted (gpu-host-9b1; host.rs 4783-4808 Step,
// 4813-4895 Deferred, 4920-5018 its clear, Reuse/KEEP_BYTES and drop): the steps in recorded order, the upload
// buffers and objects the list's commands read, kept until it is reset, the ranges refreshed, the textures used, the
// writes and read backs done once it has run. HostList's methods on it (defer_copy, defer_refresh, defer_exact,
// defer_gpu_write, defer_read_back, wrote, defer_write, end_at_write, ends_at_write, note_open_use, take_open_uses,
// hold_copy, keep, first, hold, first_use, defer, defer_host, defer_host_read, deferred_empty) are declared in
// host_list.h and defined in host_defer.cpp.
//
// gpu-host-9b2 added copyback's fields (texture_backs, readbacks, readback_backs) and the list's card constants
// (CardConstants); the methods that fill them are host_backs.cpp's (host_backs.h).
//
// Differences from the Rust: Reuse keeps a vector's capacity by its bytes as the Rust; a hash map's or set's "capacity"
// is its bucket count times the element's size (std::unordered_* grow by buckets, not by slots). keep() AddRefs the
// object given in place of the Rust's cast to IUnknown (one interface per D3D12 object: the same pointer). Elements of
// every container go in their order, as the Rust drops them; the maps' and sets' order is unspecified in both.
#pragma once

#include <array>
#include <functional>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/copyback.h"
#include "larp/gpu/fillclose.h"
#include "larp/gpu/list.h"
#include "larp/gpu/queue.h"

struct ID3D12Resource;
struct IUnknown;

namespace larp::gpu::shadow {
struct Shadow;
}  // namespace larp::gpu::shadow
namespace larp::gpu::bufobj {
class Object;
}  // namespace larp::gpu::bufobj
namespace larp::gpu::resource {
class HostTexture;
}  // namespace larp::gpu::resource

namespace larp::gpu::host {

// What the Deferred calls outside host_defer.cpp: AddRef and Release of an object a list keeps. Unset: the real ones
// (host_defer_win.cpp). Upload and read-back buffers are released through ScratchCalls::release, as 9a's.
struct DeferCalls {
  void (*add_ref)(IUnknown* object) = nullptr;
  void (*release)(IUnknown* object) = nullptr;
};
[[nodiscard]] const DeferCalls& defer_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_defer_calls(const DeferCalls& calls) noexcept;
[[nodiscard]] DeferCalls real_defer_calls() noexcept;

// The most bytes of capacity one container of a list's keeps across its reset (KEEP_BYTES).
inline constexpr usize kKeepBytes = usize{256} << 10;

// One piece of submission-time work, in recorded order (host.rs's Step).
struct Step {
  enum class Kind : u8 {
    Copy,      // a copy into title memory: dst, src, len, from
    Fill,      // a copy of title memory into the list's upload memory: dst, src, len, from
    Refresh,   // a range (src = address, len) of `copy` brought up to date, with who asked
    Run,       // work that may write title memory
    Host,      // work that writes host memory only
    HostRead,  // work that writes host memory only, reading title memory (src, len)
    GpuWrite,  // shaders write a range (src = address, len) of `copy`
    Exact,     // exactly a range (src = address, len) of `copy` brought up to date, with who asked
  };
  Kind kind = Kind::Copy;
  usize dst = 0;
  usize src = 0;
  usize len = 0;
  list::StepFrom from = list::StepFrom::CopyRegion;
  u32 ask = 0;
  std::shared_ptr<shadow::Shadow> copy;
  std::move_only_function<void()> work;
};

// A read back: the host buffer the list copies the texels into (a reference held), the title memory they go to, the
// bytes of a row, the rows, the title's row pitch.
struct Back {
  ID3D12Resource* buffer = nullptr;
  usize dst = 0;
  std::array<usize, 3> rows{};
};

struct RefreshKey {
  usize copy = 0;
  usize address = 0;
  usize len = 0;
  bool operator==(const RefreshKey&) const = default;
};
struct RefreshKeyHash {
  usize operator()(const RefreshKey& k) const noexcept {
    return std::hash<usize>{}(k.copy) ^ (std::hash<usize>{}(k.address) * 31) ^ (std::hash<usize>{}(k.len) * 131);
  }
};

// A bottom-of-pipe write done once the list has run: address, what, bytes.
struct DeferredWrite {
  usize dst = 0;
  queue::Written what{};
  usize bytes = 0;
};

// host.rs's Deferred. Behind the list's deferred_mu. Objects are references it holds.
struct Deferred {
  std::vector<Step> copies;
  std::vector<ID3D12Resource*> uploads;
  // The bytes of `uploads` (counted in ALIVE[6], ALIVE[7] while they are held).
  u64 upload_bytes = 0;
  // Host objects the list's commands name, each once (kept_ids: by pointer; also first()'s ids).
  std::vector<IUnknown*> kept;
  std::unordered_set<usize> kept_ids;
  // Host copies whose card buffer is the layer's that the list reads or writes, each once, by pointer.
  std::unordered_map<usize, std::shared_ptr<shadow::Shadow>> copies_held;
  // What else the list's commands need alive until it has run.
  std::vector<std::shared_ptr<void>> held;
  // Buffer ranges refreshed since the last title copy (an exact one's len has bit 63 set).
  std::unordered_set<RefreshKey, RefreshKeyHash> refreshed;
  // Textures the list has used (first_use).
  std::unordered_set<usize> textures;
  std::vector<DeferredWrite> writes;
  std::vector<Back> backs;
  // For copyback: the textures the list moved into a write state, by resource, with their host copies.
  std::unordered_map<usize, std::shared_ptr<resource::HostTexture>> wrote;
  // For copyback: the copies into textures' readback buffers recorded behind the list's submission, counted once
  // it has run; the ranges of readback objects the list declared written, by copy; the copies of readback objects
  // recorded behind its submission, landed once it has run (gpu-host-9b2).
  std::vector<copyback::Back> texture_backs;
  std::vector<copyback::readbacks::Writes> readbacks;
  std::vector<copyback::readbacks::Back> readback_backs;
  // Whether the indirect-work budget is zeroed for this recording.
  bool budget_zeroed = false;
  // The bytes of the indirect scratch buffer the clamps of this recording wrote, from its start.
  u64 indirect_used = 0;
  // Buffer objects the list used while a write lock on them was open, each once.
  std::vector<std::shared_ptr<bufobj::Object>> open_uses;
  // Fills of table constant views done at the list's close instead of as steps (fillclose.h).
  fillclose::AtClose at_close;
  // The list ends at a bottom-of-pipe value write a queue may wait for.
  bool ends_at_write = false;

  Deferred() = default;
  Deferred(const Deferred&) = delete;
  Deferred& operator=(const Deferred&) = delete;
  // The Rust's Drop, then its fields in their order.
  ~Deferred();
  // Holds `buffer` (a reference handed over; `size` bytes of upload memory) until the list is reset.
  void hold_upload(ID3D12Resource* buffer, u64 size);
  // What dropping it and taking a new one did, keeping the containers' capacity up to kKeepBytes: the counts less,
  // then each field in its order (each container's elements in theirs).
  void clear();
  // Whether it holds nothing that works (HostList::untouched's check).
  [[nodiscard]] bool empty() const noexcept;
};

// A list's device-local buffer of constants filled by copies on the card (host.rs's HostList::card_constants field):
// the buffer (a reference held; null: not made), the bytes used since the reset, whether it is in the constants'
// read state (gpu-host-9b2, host_backs.cpp).
struct CardConstants {
  ID3D12Resource* buffer = nullptr;
  u64 used = 0;
  bool readable = false;
  CardConstants() = default;
  CardConstants(const CardConstants&) = delete;
  CardConstants& operator=(const CardConstants&) = delete;
  ~CardConstants();
};

}  // namespace larp::gpu::host
