// Port of larp-gpu pieces.rs (rel-src 06c7b857), the release's code (the
// diagnostics counts, `ours`, `arena_asked`, the askers and the report are
// not ported: without diagnostics every count is dropped, so `header`,
// `copies_waited`, `rects_gone` and `sent` do nothing).
//
// Pieces: a buffer object the title makes over memory in the arena gets an
// address in a reserved range instead (its "piece"), a place in a buffer on
// the card, its bytes sent up at its making and at each fill of its system
// copy; the layer reads a piece's address in its system copy and refuses
// its own writes there. Large buffers of 256 MiB (on 256-byte units, a tail
// left) hold pieces up to 128 MiB; a larger one gets a buffer of its own.
// Released space rests until the submissions started at its release have
// run.
//
// What pieces.rs asks of other modules (host.rs, sparse.rs, shadow.rs,
// descriptor::stage, pager.rs) goes through `PiecesCalls`; `install()`
// (pieces-2) sets the real ones. Resources, reserved buffers and their spans
// are opaque `HostRef`s here.
#pragma once

#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::shadow {
struct Shadow;
}

namespace larp::gpu::pieces {

using HostRef = std::shared_ptr<void>;
using ShadowRef = std::shared_ptr<shadow::Shadow>;

// A large buffer's bytes, and a slot of the address range.
inline constexpr u64 kLarge = u64{256} << 20;
// A large buffer's bytes no piece takes.
inline constexpr u64 kTail = u64{1} << 20;
// A piece's bytes are on this.
inline constexpr u64 kUnit = 256;
inline constexpr u32 kUnits = static_cast<u32>((kLarge - kTail) / kUnit);
// The most bytes of a piece in a large buffer.
inline constexpr u64 kOwn = kLarge / 2;
// A reserved buffer's chunk.
inline constexpr u64 kChunk = u64{4} << 20;
// An upload buffer's bytes, and the most bytes cut from it (more: a buffer of their own).
inline constexpr u64 kUpload = u64{32} << 20;
inline constexpr u64 kOwnUpload = u64{8} << 20;
// The most upload bytes that wait for a submission before a making waits.
inline constexpr u64 kMost = u64{256} << 20;
// The arena's bytes one entry of the index by system copy stands for.
inline constexpr usize kReach = usize{1} << 16;

// pieces::Reader and pieces::Refused.
enum class Reader : u8 { Fill = 0, Constants = 1, Rects = 2, Header = 3, PackedIndices = 4, Map = 5 };
enum class Refused : u8 { PostBuild = 0, ListWrite = 1, TitleCopy = 2 };

// host.rs's CopyUp of class CopyClass::Pieces (3): `len` bytes of upload buffer `from` at `offset` to `to` at `at`.
inline constexpr u8 kCopyClassPieces = 3;
struct CopyUp {
  u8 copy_class = kCopyClassPieces;
  HostRef to;
  HostRef from;
  u64 offset = 0;
  u64 at = 0;
  u64 len = 0;
};

// A buffer of pieces: a large one (its free units, first unit -> units, apart) or one of its own; a large buffer
// that is a reserved one has its `sparse`.
struct Buffer {
  HostRef resource;
  u32 slots = 0;
  std::optional<std::map<u32, u32>> free;
  HostRef sparse;
};

// What a settle took out of the state, let go off the lock (host::reap_now): a reserved buffer's span, or a buffer.
struct SettledDrop {
  bool is_buffer = false;
  HostRef span;
  Buffer buffer;
};

struct PiecesCalls {
  // host::submissions(): (started, finished). Unset: (0, 0).
  std::pair<u64, u64> (*submissions)() = nullptr;
  // host::host().is_some(). Unset: no host (nothing is made).
  bool (*host_present)() = nullptr;
  // sparse::Sparse::new(size, CHUNK, COMMON, Class::Geometry) (null: none), sparse::whole(Class::Geometry),
  // Sparse::span(offset, len) (null: none), Sparse::resource(). Unset: no reserved buffers.
  HostRef (*sparse_new)(u64 size) = nullptr;
  void (*sparse_whole)() = nullptr;
  HostRef (*sparse_span)(const HostRef& sparse, u64 offset, u64 len) = nullptr;
  HostRef (*sparse_resource)(const HostRef& sparse) = nullptr;
  // host::note_buffer(what, resource, size).
  void (*note_buffer)(const char* what, const HostRef& resource, u64 size) = nullptr;
  // Host::uav_buffer(Pool::Geometry, size) (null: none).
  HostRef (*uav_buffer)(u64 size) = nullptr;
  // Host::upload_buffer(Pool::Upload, size): the buffer and its mapping (nullopt: none).
  std::optional<std::pair<HostRef, u8*>> (*upload_buffer)(u64 size) = nullptr;
  // host::name(resource, name).
  void (*name)(const HostRef& resource, const std::string& name) = nullptr;
  // Shadow::pieces(resource, start, size).
  ShadowRef (*make_shadow)(const HostRef& resource, u64 start, u64 size) = nullptr;
  // descriptor::stage::changed(start, end), left(start, end).
  void (*stage_changed)(u64 start, u64 end) = nullptr;
  void (*stage_left)(u64 start, u64 end) = nullptr;
  // host::reap_now(0, dropped). Unset: dropped here.
  void (*reap_now)(std::vector<SettledDrop>&& dropped) = nullptr;
  // pager::in_arena(at, len). Unset: false.
  bool (*in_arena)(usize at, usize len) = nullptr;
  // host::read_title(src, dst). Unset: false.
  bool (*read_title)(const u8* src, std::span<u8> dst) = nullptr;
  // The module's lines (tracing's debug/warn): `warn` false is a debug line. Unset: core log.
  void (*log)(bool warn, const std::string& text) = nullptr;
};

[[nodiscard]] const PiecesCalls& pieces_calls() noexcept;
void set_pieces_calls(const PiecesCalls& calls) noexcept;
// (pieces_install.cpp, Windows) Sets PiecesCalls' real entries and fills pieces.rs's entries in the tables of
// the modules that ask it (draw, host_memory, list, resource, shadow lookup/copy, streamed, pager, descriptor::stage),
// each table read first. Not called at run time yet.
void install();

// The address range `[base, base + len)` was reserved for pieces (whole slots of kLarge).
void open(usize base, usize len);
// The address range could not be reserved (said).
void not_reserved(usize len);
// Whether `[at, at + len)` starts in the range of pieces' addresses.
[[nodiscard]] bool holds(u64 at, u64 len) noexcept;
// The vtables of placed and vertex buffer objects (a piece's kind: diagnostics only).
void classes(usize placed, usize vertex) noexcept;
// The title makes buffer object `object` over `len` bytes at `system`: its piece's address (nullopt: none).
[[nodiscard]] std::optional<u64> make(usize object, usize vtable, usize system, usize len, u16 bind);
// The piece at `address` is not the object's any more (the front end's make failed after).
void unmade(u64 address);
// Buffer object `object` (its memory at `system`) ends.
void ended(usize object, usize system);
// The copies waiting for this submission (host.rs's pieces_send).
[[nodiscard]] std::vector<CopyUp> take();
// The title filled `[system, system + len)`: the pieces meeting it go up again.
void filled(usize system, usize len);
// `[system, system + len)` of the arena was released: the pieces meeting it are released.
void released(usize system, usize len);
// The host copy object of the slot holding `address` (null: none, or not a piece's address).
[[nodiscard]] ShadowRef answer(u64 address);
// The system copy's address of a piece's address.
[[nodiscard]] std::optional<u64> system(u64 address);
// Where the layer reads `[at, at + len)`: a piece's address in its system copy, else `at`.
[[nodiscard]] u64 readable(u64 at, u64 len, Reader reader);
// readable, nullopt where a program was declared to write the piece.
[[nodiscard]] std::optional<u64> readable_unwritten(u64 at, u64 len, Reader reader);
// A program was declared to write `[address, address + len)`.
void gpu_written(u64 address, u64 len);
// A write of the layer's own at a piece's address is refused (said once per kind).
void refused(Refused what, u64 at, u64 len);
// The piece of buffer object `object` (an alias's source).
[[nodiscard]] std::optional<u64> alias_source(usize object, u64 size);
// Counts only (diagnostics): nothing in the release.
inline void header(u64, u64) noexcept {}
inline void copies_waited() noexcept {}
inline void rects_gone() noexcept {}
inline void sent(std::span<const CopyUp>) noexcept {}

namespace detail {
// Back to the state before `open` (tests and refdiff; the once-per-process lines stay said).
void reset_for_tests();
// `n` units from the first free run that has them; units given back, joined with their neighbours.
[[nodiscard]] std::optional<u32> take_units(std::map<u32, u32>& free, u32 n);
void give(std::map<u32, u32>& free, u32 first, u32 n);
// The free runs' index of one large buffer: for each 1 << kFitShift units (the last entry: all units from its
// first on) a number no free run that starts there is longer than, at most[kFitLeaves + entry], and over those the
// larger of each two, up to most[1], which no free run is longer than. `most` empty: not built yet (built from the
// runs at the first use). The first free run of `n` units is found from it with no walk over the runs before it.
inline constexpr u32 kFitShift = 8;
inline constexpr u32 kFitLeaves = 4096;
struct Fit {
  std::vector<u32> most;
};
// take_units and give with the runs' index kept: the same units taken (the lowest run that has `n`) and the same
// runs left as by the two above. Once a list's index is built, every take and give of the list goes through these.
[[nodiscard]] std::optional<u32> take_units(std::map<u32, u32>& free, Fit& fit, u32 n);
void give(std::map<u32, u32>& free, Fit& fit, u32 first, u32 n);
}  // namespace detail

}  // namespace larp::gpu::pieces
