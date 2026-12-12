// The title's occlusion queries on the host GPU (port of the recording half of larp-gpu query.rs at 06c7b857,
// lines 183-614 and 667-682; the release patches leave the file as it was). The title's occlusion queries run as
// host queries in segments: at every title Begin or End the host query open on the host list is ended, and if title
// queries are still open a new one is begun, so at most one host occlusion query is active at a time although the
// title nests them. Each segment's count is added to every title query that was open for it when the list has run
// (the list's deferred writes: from zero if begun on the list, then each segment's count added); a query the host
// cannot count gets the old answer (query.h's kOld, "visible").
//
// Each host list has its OnList (HostList::queries). Everything this asks outside the file (the list's OnList, the
// host query heaps and their read-back buffers, the list's BeginQuery/EndQuery/ResolveQueryData, its deferred
// writes, the title heaps' answers) is a `RecordCalls` entry; real_record_calls() (query_record_win.cpp) are the
// real ones. fill_query_hooks() sets list.rs's query_begin/query_end/query_hand_over/query_take_over and
// host_list_hold_answers, draw.rs's host_list_queries_open/query_drawn and HostListCalls'
// queries_has_work/query_outside/query_close/query_reset; nothing calls it until host-21's install. The counters
// (diagnostics only in the Rust: `count` is a no-op in release) and the report are not ported.
#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/query.h"
#include "larp/gpu/queue.h"

namespace larp::gpu::list {
struct HostList;
}

namespace larp::gpu::query {

using list::HostList;

// Host queries a chunk of a list's slots holds.
inline constexpr u32 kChunk = 512;
// The most title queries open on one host list at once; a Begin beyond is not counted (the old answer).
inline constexpr usize kOpenMost = 64;

// A chunk of host slots: an occlusion query heap and a read-back buffer of kChunk qwords mapped at `data` (each
// released with its last holder).
struct Chunk {
  std::shared_ptr<void> heap;
  std::shared_ptr<void> back;
  const u64* data = nullptr;
};

// A title query open on a host list.
struct Open {
  std::shared_ptr<Answers> answers;
  u32 index = 0;
  // The title's draws while it was open, and those that reached the host.
  u64 draws = 0;
  u64 recorded = 0;
  // The host slots of its segments on this list whose steps are not recorded yet.
  std::vector<u32> slots;
  // Begun on this list, its step from zero not recorded yet.
  bool fresh = true;
  u32 segments = 0;
  // It was begun in an earlier part of its title list (hand_over).
  bool cut = false;
  // A segment could not be had for it (no host slot).
  bool lost = false;
};

struct Queries {
  // Host query heaps and their mapped read-back buffers, kept over resets.
  std::vector<Chunk> chunks;
  // Slots taken since the reset, from the first chunk's first on.
  u32 used = 0;
  // The title queries open on the list.
  std::vector<Open> open;
  // The host slot of the segment open now.
  std::optional<u32> segment;
  // Answers the list's steps name, each once.
  std::vector<std::shared_ptr<Answers>> held;
};

// A host list's occlusion queries.
struct OnList {
  mutable std::mutex mu;
  mutable Queries state;
  // A title query is open on the list: its draws are told (drawn).
  mutable std::atomic<bool> open_now{false};
  // True once any segment or open query was recorded on the list since its last reset.
  mutable std::atomic<bool> touched{false};

  [[nodiscard]] bool open() const noexcept { return open_now.load(std::memory_order_relaxed); }
  [[nodiscard]] bool has_work() const noexcept { return open() || touched.load(std::memory_order_relaxed); }
  // The list's steps name `answers` (a resolve's): held until its reset.
  void hold(std::shared_ptr<Answers> answers) const;
};

struct RecordCalls {
  // The list's OnList (HostList::queries).
  const OnList& (*on_list)(const HostList* list) = nullptr;
  // A chunk of host slots (none: said once, the title's queries answer a million samples).
  std::optional<Chunk> (*make_chunk)() = nullptr;
  // The list's BeginQuery / EndQuery (occlusion) on `heap`'s slot, ResolveQueryData of `heap`'s slots 0..n into
  // `back` from byte 0.
  void (*begin_query)(const HostList* list, void* heap, u32 slot) = nullptr;
  void (*end_query)(const HostList* list, void* heap, u32 slot) = nullptr;
  void (*resolve)(const HostList* list, void* heap, u32 n, void* back) = nullptr;
  // HostList::defer_write.
  void (*defer_write)(const HostList* list, u8* dst, queue::Written what, usize bytes) = nullptr;
  // query.h's occlusion(heap, index).
  std::shared_ptr<Answers> (*occlusion)(This heap, u32 index) = nullptr;
};
void set_record_calls(const RecordCalls& calls) noexcept;
[[nodiscard]] const RecordCalls& record_calls() noexcept;
// The real ones (query_record_win.cpp).
[[nodiscard]] RecordCalls real_record_calls() noexcept;

// The title's BeginQuery(heap, kind, index) / EndQuery(heap, kind, index) on host list `list`.
void begin(const HostList* list, This heap, u32 kind, u32 index);
void end(const HostList* list, This heap, u32 kind, u32 index);
// A title draw on `list` (`ran`: recorded on the host), with title queries open there: they note it.
void drawn(const HostList* list, bool ran);
// Records `work`, a draw of the layer's own, into `list` outside the title's queries.
void outside(const HostList* list, const std::function<void()>& work);
// `list` is closed where its title list waits for a memory value: the open segment ends there, and the open
// queries go on in the next part (take_over).
[[nodiscard]] std::vector<Open> hand_over(const HostList* list);
// The queries `open` of the part before `list` go on in it.
void take_over(const HostList* list, std::vector<Open> open);
// Before `list` closes: its open segment ends, queries still open get the old answer, and the counts are resolved
// into the chunks' buffers.
void close(const HostList* list);
// `list` is reset: its slots are free, the answers it held let go.
void reset(const HostList* list);

// Sets the list, draw and host-list tables' query entries (each table read first, its other entries kept).
void fill_query_hooks() noexcept;

}  // namespace larp::gpu::query
