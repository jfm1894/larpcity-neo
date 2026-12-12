// What the ported modules ask of larp-gpu's pix module (pix/mod.rs,
// pix/wire.rs, pix/events.rs; pix.rs before the release): the title's PIX
// markers and events on command lists and queues, decoded, logged, and
// passed on to the host's lists and queues where a capture is attached.
//
// The module itself (the wire formats of the markers, the switches
// LARP_PIX and LARP_PIX_MARKERS, the capture libraries) is pix_module.h:
// the types below are what queue.h and list.h share with it, and PixHooks
// its functions, which the C++ layer's switch-on sets. With none set no
// marker is decoded: the marker methods do nothing.
#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "larp/core/base.h"

namespace larp::gpu::pix {

// The kind of a decoded marker (pix/wire.rs's EventKind).
enum class EventKind : u8 { EndEvent, BeginEvent, SetMarker };

// The colour inside a PIX3 blob.
struct MarkerColor {
  enum class Kind : u8 { None, Indexed, Argb } kind = Kind::None;
  u64 value = 0;  // the index, or the ARGB value
  friend constexpr bool operator==(const MarkerColor&, const MarkerColor&) = default;
};

// A decoded marker or event.
struct DecodedMarker {
  EventKind kind = EventKind::EndEvent;
  std::string name;
  MarkerColor color;
  u64 timestamp = 0;
  // An end of event, which carries nothing.
  [[nodiscard]] static DecodedMarker end_event() { return {}; }
  friend bool operator==(const DecodedMarker&, const DecodedMarker&) = default;
};

// The most open BeginEvent scopes kept per title list: a title whose
// markers do not balance cannot grow the list of them without end
// (MAX_LIST_EVENT_DEPTH).
inline constexpr usize kMaxListEventDepth = 1024;

// What became of a queue's BeginEvent on its host queue (pix/events.rs's
// QueueEventStack::begin).
enum class BeginOutcome : u8 {
  // Put on the host queue and on the stack of open scopes.
  Pushed,
  // Not put on the host queue, the stack being full (or the owner having an
  // overflow scope open already); counted for the owner, so that the
  // matching EndEvent is taken in.
  Overflowed,
  // Neither: too many owners overflow on this host queue already.
  Dropped,
};
// Whether the stack now holds something of the owner's that an EndEvent or
// the owner's end must look at.
[[nodiscard]] constexpr bool is_tracked(BeginOutcome o) noexcept { return o != BeginOutcome::Dropped; }

struct PixHooks {
  // pix::capturing: PIX's GPU capture library was loaded.
  bool (*capturing)() = nullptr;
  // pix::enabled: markers are looked at (a capture attached, LARP_PIX_MARKERS
  // on, or trace lines in a diagnostics build).
  bool (*enabled)() = nullptr;
  // pix::forward_enabled: decoded markers go on to the host's lists and queues.
  bool (*forward_enabled)() = nullptr;
  // pix::decode_marker_ptr: a SetMarker or BeginEvent payload `(metadata,
  // data, size)` decoded, where markers are enabled.
  std::optional<DecodedMarker> (*decode_marker_ptr)(EventKind default_kind, u32 metadata, const void* data,
                                                    u32 size) = nullptr;
  // pix::decode_gpu_marker_ptr: the console's InsertGpuMarker(opcode, data, size).
  std::optional<DecodedMarker> (*decode_gpu_marker_ptr)(u8 opcode, const void* data, u32 size) = nullptr;
  // pix::log_marker(source, marker): "list" or "queue".
  void (*log_marker)(std::string_view source, const DecodedMarker& marker) = nullptr;
  // pix::log_timing_marker(source, opcode): the console's InsertTimingMarker.
  void (*log_timing_marker)(std::string_view source, u8 opcode) = nullptr;
};
void set_pix_hooks(const PixHooks& hooks) noexcept;
[[nodiscard]] PixHooks pix_hooks() noexcept;

// The module's functions, through the hooks: false and none with none set.
[[nodiscard]] bool capturing();
[[nodiscard]] bool enabled();
[[nodiscard]] bool forward_enabled();
[[nodiscard]] std::optional<DecodedMarker> decode_marker_ptr(EventKind default_kind, u32 metadata, const void* data,
                                                             u32 size);
[[nodiscard]] std::optional<DecodedMarker> decode_gpu_marker_ptr(u8 opcode, const void* data, u32 size);
void log_marker(std::string_view source, const DecodedMarker& marker);
void log_timing_marker(std::string_view source, u8 opcode);

}  // namespace larp::gpu::pix
