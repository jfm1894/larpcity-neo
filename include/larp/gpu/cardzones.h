// cardzones.rs (gpu-mods-c-2 on): where the card's time goes. As zones in the profiler (builds that are its client,
// LARP_TRACY), and in any build with LARP_CARD_TIMES set as sums by what ran, printed behind the frame line (report).
// Nothing otherwise. This part is the sums': whether they are on (times, read once; detail::forget_env reads it
// again, for the refdiff), the frames counted, the title's phase on this thread (title_records), the waits put on a
// host queue ahead of a submission (behind) and how a submission came to its queue (Sending, sending, sent_at), the
// sums of the landed lists' stretches by mark name and of the time between lists (landed_sums, between), the report,
// and the names marks go under (pipeline, program). The list side (gpu-mods-c-3): a list's marks and timestamps
// (OnList, a field of list::HostList: mark, own, close, landed, discard), the layer's own lists (layer, layer_close,
// layers_before/sent/unread/landed) and those an owner lands itself (OwnerLanded).
// Every call outside the file goes through CardzonesCalls, so the refdiff runs it on stand-ins. The Rust keeps the
// sums in HashMaps, whose order is unspecified; here they are ordered by name (byte order), so a report's ties come
// out in one order.
#pragma once

#include <array>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"

struct ID3D12GraphicsCommandList;

namespace larp::gpu::pipeline {
struct HostPipeline;
}
namespace larp::gpu::list {
struct HostList;
}

namespace larp::gpu::cardzones {

// The mark at the start of a list (own): what the title records before its first draw or dispatch there.
inline constexpr const char* kStart = "list start, before a draw or dispatch";
// The mark behind the layer's answer to the title's upscaler dispatch.
inline constexpr const char* kAfterUpscaler = "the title's work behind its upscaler dispatch";

// Whether this build is the profiler's client (larp_tracy::ON).
#if defined(LARP_TRACY)
inline constexpr bool kTracy = true;
#else
inline constexpr bool kTracy = false;
#endif

// What cardzones calls outside the file. Unset entries are the real ones (cardzones_win.cpp).
struct CardzonesCalls {
  // An environment variable's value (std::env::var: nullopt when unset or not Unicode).
  std::optional<std::string> (*env)(const char* name) = nullptr;
  // A file's bytes (nullopt: not read).
  std::optional<std::string> (*read_file)(const std::string& path) = nullptr;
  // host_if_initialized()?.queue_clock(queue): the queue's clock now and its ticks a second.
  std::optional<std::pair<u64, u64>> (*queue_clock)(usize queue) = nullptr;
  // An info line of the module's (larp_gpu::cardzones).
  void (*info)(std::string_view text) = nullptr;
  // framewaits::report, tablefill::report, descriptor::stage::ways::report, behind the report's line.
  void (*framewaits_report)(f64 frames) = nullptr;
  void (*tablefill_report)(f64 frames) = nullptr;
  void (*ways_report)(f64 frames) = nullptr;
  // The list side (gpu-mods-c-3). host()?.device (null: no host), and whether host() answers.
  void* (*device)() = nullptr;
  bool (*host_present)() = nullptr;
  // device.CreateQueryHeap of `count` timestamps (null: not made).
  void* (*create_query_heap)(void* device, u32 count) = nullptr;
  // device.CreateCommittedResource: a buffer of `bytes` in a READBACK heap, COPY_DEST (null: not made).
  void* (*create_readback)(void* device, u64 bytes) = nullptr;
  // resource.Map(0, None): where its bytes are (null: not mapped).
  void* (*map)(void* resource) = nullptr;
  // hostmem::committed(Diagnostics, READBACK, resource).
  void (*committed)(void* resource) = nullptr;
  // A query heap's or a resource's reference given back.
  void (*release)(void* object) = nullptr;
  // list.EndQuery(heap, TIMESTAMP, index) and list.ResolveQueryData(heap, TIMESTAMP, start, count, back, offset).
  void (*end_query)(ID3D12GraphicsCommandList* list, void* heap, u32 index) = nullptr;
  void (*resolve)(ID3D12GraphicsCommandList* list, void* heap, u32 start, u32 count, void* back, u64 offset) = nullptr;
  // larp_tracy::connected() (real: false; the C++ build is no profiler client yet).
  bool (*tracy_connected)() = nullptr;
  // Host queue `queue`'s row in the profiler (cardzones.rs's row; null: none) and a zone's begin and end on it.
  void* (*row)(usize queue) = nullptr;
  void (*row_begin)(void* row, std::string_view name, i64 at) = nullptr;
  void (*row_end)(void* row, i64 at) = nullptr;
};
[[nodiscard]] const CardzonesCalls& cardzones_calls() noexcept;
// Sets the entries given (others real); the tables set stay for the process.
void set_cardzones_calls(const CardzonesCalls& calls) noexcept;

// LARP_CARD_TIMES's value asks for the sums: set, not empty and not "0".
[[nodiscard]] inline bool parse_times(const std::optional<std::string>& value) noexcept {
  return value.has_value() && !value->empty() && *value != "0";
}
// Whether the card's time is summed by what ran (LARP_CARD_TIMES, read once).
[[nodiscard]] bool times() noexcept;
// Whether lists take timestamps at all in this run.
[[nodiscard]] inline bool on() noexcept { return kTracy || times(); }
// Whether a draw is marked by its pipeline and not by its targets.
[[nodiscard]] inline bool draws_by_pipeline() noexcept { return times(); }
// Marks a list keeps: one timestamp each and one at the close.
[[nodiscard]] inline usize limit() noexcept { return times() ? 4095 : 255; }

// A mark a full list did not take (FULL).
void full() noexcept;
// At each frame presented.
void frame() noexcept;

// Says what the title records on this thread from here on (null: nothing named), and returns what was said before.
const char* title_records(const char* what) noexcept;
// What the title records on this thread (SCOPE).
[[nodiscard]] const char* scope() noexcept;

// A wait a host queue was told to make before it runs what is sent to it from then on: for the copy queue's fence,
// the other host queue's, the compute queue's for the relay's fetch.
inline constexpr u8 kWaitCopy = 1;
inline constexpr u8 kWaitOther = 2;
inline constexpr u8 kWaitFetch = 4;
// Host queue `queue` was told to make the wait `what`: the next submission sent to it stands behind it (sums on).
void behind(usize queue, u8 what) noexcept;
// What a submission stood behind, for the report.
[[nodiscard]] const char* behind_name(u8 behind) noexcept;

// How lists came to their queue: their submission's number (0: none taken), the queue's clock before the call that
// sent its first lists (0: not read), the waits put on the queue ahead of them.
struct Sending {
  u64 submission = 0;
  u64 clock = 0;
  u8 behind = 0;
};
// A submission about to go to host queue `queue` (Sending::now).
[[nodiscard]] Sending sending_now(usize queue) noexcept;
// Before lists of the submission this thread prepares go to host queue `queue` (sums on).
void sending(usize queue) noexcept;
// What sending noted for the submission this thread prepared (taken).
[[nodiscard]] Sending sent_at() noexcept;

// A place in a list where its work became another kind: the title's phase then and the mark's name.
struct Mark {
  const char* scope = nullptr;
  std::string name;
};

// One close in so many measures what its read-back takes.
inline constexpr u64 kProbeEvery = 8;

// The timestamps of a list and where they are read: a query heap and a read-back buffer with room for them twice
// (a close reads them back into the first half, a close that measures the read-back into the second half first),
// mapped for as long as it lives (`at`), `count` timestamps. Their references are given back when it goes (the heap
// first).
struct Stamps {
  void* heap = nullptr;
  void* back = nullptr;
  const u64* at = nullptr;
  u32 count = 0;
  Stamps() = default;
  Stamps(Stamps&& other) noexcept;
  Stamps& operator=(Stamps&& other) noexcept;
  Stamps(const Stamps&) = delete;
  Stamps& operator=(const Stamps&) = delete;
  ~Stamps();
};

// A list's marks: mark i is at timestamp i. `on`: this recording takes timestamps (a profiler was connected or the
// sums on at its first mark); `closed`: the timestamps its close copied out (0: none), one for each mark and the
// close's; `probed`: the close measured its read-back, one more timestamp behind those.
struct Marks {
  std::optional<Stamps> stamps;
  std::vector<Mark> marks;
  bool on = false;
  usize closed = 0;
  bool probed = false;
};

// A host list's marks: what the last mark was for (0: none since the reset), and the marks behind `mu`.
struct OnList {
  std::atomic<u64> key{0};
  mutable std::mutex mu;
  Marks m;
  // For a list taken into use again.
  void reset() noexcept;
};

// Discards a list's marks that is skipped without submission, so that landed reads no stale timestamps for it.
void discard(const list::HostList& list) noexcept;
// Before work of kind `what` (not 0) is recorded into `list`: a mark named by name(context) if the last one was for
// another kind or under another phase of the title's.
void mark(const list::HostList& list, u64 what, std::string (*name)(const void* context), const void* context);
// mark for work of the layer's own, by its name (its pointer the kind).
void own(const list::HostList& list, const char* name);
// At the close of `list`, behind everything recorded into it: the last timestamp, and all of them into its buffer.
void close(const list::HostList& list);
// After the card ran `list` on host queue `queue` (lists in the order it ran them): its marks, to the sums and the
// profiler. `sent`: how its submission was sent (sent_at).
void landed(usize queue, const list::HostList& list, Sending sent);

// A list of the layer's own, one recording of it: the list (its pointer), its one mark, the host queue that runs it;
// `ahead`: sent to the graphics queue at once, ahead of its submission's lists, else among them before the
// submission's title list of place `at` (none yet: behind all); `sent`: how a send ahead was sent.
struct Layer {
  usize list = 0;
  std::unique_ptr<OnList> zones;
  usize queue = 0;
  bool ahead = false;
  std::optional<usize> at;
  Sending sent{};
};
// At the start of `list`, a list of the layer's own recorded while a submission is prepared on this thread: its
// first timestamp, under `name`. layer_close takes its last.
void layer(ID3D12GraphicsCommandList* list, bool ahead, const char* name);
// Before such a list is closed: close for it (a send ahead notes how it is sent).
void layer_close(ID3D12GraphicsCommandList* list);
// Once the layer's lists that run before the title list of place `run` on host queue `queue` are recorded.
void layers_before(usize run, usize queue);
// At the end of a submission's preparing on host queue `queue` with `runs` title lists: this thread's layer lists,
// in the order the queues run them (the sends ahead first), for its flight.
[[nodiscard]] std::vector<Layer> layers_sent(usize runs, usize queue);
// A submission waited for at once has run: its layer lists are not read.
void layers_unread();
// As a flight lands, before its title list of place `run` (usize max: behind the last): its layer lists that ran
// before it, each landed. `sent`: the flight's sent_at.
void layers_landed(std::vector<Layer>& layers, usize run, Sending sent);

// The marks of a list of the layer's own that is no flight's (frame generation's): its owner sends it to the
// graphics queue itself and lands it once it has run. With the sums on only.
class OwnerLanded {
 public:
  // Marks such a list keeps.
  static constexpr usize kMarks = 2;
  // At the start of `list`, open: its first timestamp under `name` (a run before it that did not land is dropped).
  void begin(ID3D12GraphicsCommandList* list, const char* name);
  // Before work of another kind: a mark under `name` if the last was under another (past kMarks: counted, full).
  void mark(ID3D12GraphicsCommandList* list, const char* name);
  // Before `list` is closed and sent to the graphics queue: close for it, and how it is sent.
  void close(ID3D12GraphicsCommandList* list);
  // Closed and not sent after all.
  void not_sent();
  // The card has run it: landed, once for each run.
  void landed();
  [[nodiscard]] const OnList& zones() const noexcept { return zones_; }

 private:
  OnList zones_;
  Sending sent_{};
};

// The sums' part of a list landing on host queue `queue` (landed_on with the sums on): its marks, the `closed`
// timestamps its close copied out (marks.size() + 1) and, where `probed`, the one behind a measured read-back.
void landed_sums(usize queue, std::span<const Mark> marks, std::span<const u64> t, usize closed, bool probed,
                 Sending sent);

// One kind of work's stretches on one queue since the last report.
struct Sum {
  u64 stretches = 0;
  u64 ticks = 0;
  u64 longest = 0;
  // A stretch of the time between lists (none if 0 ticks).
  void add(u64 ticks) noexcept;
};

// The time on a host queue that no landed list's timestamps cover, by how the next list came to the queue.
struct Gaps {
  Sum all;
  Sum inside;
  Sum unsent;
  Sum sent;
  std::array<Sum, 8> sent_behind{};
  std::array<Sum, 8> sent_late{};
  std::array<Sum, 8> sent_lead{};
  Sum unknown;
  std::map<std::string, Sum, std::less<>> after;
};
// A submission sent less than this before the list ahead of it ended is counted apart.
inline constexpr u64 kSentLateMs = 1;
// The time on host queue `queue` since the last report between its landed lists. `late`: kSentLateMs in ticks.
[[nodiscard]] Gaps between(usize queue, u64 late);

// With LARP_CARD_TIMES, behind the frame line: the card's time since the last report by what ran.
void report();

// What the name of a graphics pipeline's work starts with.
inline constexpr std::string_view kDraws = "draws: ";
// What a pipeline's work goes under: its programs joined by " + ". Made once per pipeline and kept.
[[nodiscard]] const char* pipeline(const pipeline::HostPipeline& p);
// A program's name in a mark: its name in LARP_SHADER_NAMES's file (read once), else its stage and hash.
[[nodiscard]] std::string program(std::string_view stage, std::string_view hash);

// Sets cardzones' entries of the tables that ask it (cardzones_install.cpp): host_list's HostListCalls
// (cardzones_own, cardzones_close, zones_reset, cardzones_layer, cardzones_layer_close), draw's DrawHooks
// (cardzones_own_start, cardzones_draws_by_pipeline, cardzones_mark, cardzones_pipeline), list's and hudless's
// own entries, and cardzones_times of descriptor stage's, framewaits' and heapfeed's; their others stay.
void install() noexcept;

namespace detail {
// mark and close on a list and its marks (what mark and close do with a HostList's).
void mark_on(ID3D12GraphicsCommandList* list, OnList& zones, u64 what, std::string (*name)(const void* context),
             const void* context);
void close_on(ID3D12GraphicsCommandList* list, OnList& zones);
// landed for a list whose marks are `zones`.
void landed_on(usize queue, OnList& zones, Sending sent);
// landed_on's zones on a profiler row: a mark's under its title phase's (marks of one phase in a row).
void row_zones(void* row, std::span<const Mark> marks, std::span<const u64> t);
// times() and the names file are read again at their next ask (the refdiff's cases set them).
void forget_env() noexcept;
// str::lines of `text`: split at '\n', a '\r' before it dropped, no last empty line.
[[nodiscard]] std::vector<std::string_view> lines(std::string_view text);
// Whether `bytes` are UTF-8 as Rust's String::from_utf8 takes them.
[[nodiscard]] bool utf8(std::string_view bytes) noexcept;
}  // namespace detail

}  // namespace larp::gpu::cardzones
