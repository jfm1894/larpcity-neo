// rt.rs's binding side (port of larp-gpu rt.rs at 06c7b857, rt-5b of gpu-mods-a): the host top level a structure
// view names for a translated query (structure), the view-heap slots that show a top level (show, shown_built,
// Remake, heap_structures), the pool's and the counters' addresses (pool, counters), the programs bound with their
// walks (walks_bound, walks_unbuilt) and the per-program counts (count, P). Not ported: the diagnostics (DECLARED,
// BOUND_TOPS, UNBUILT, heap_counts; shows::wrote, a no-op without them).
//
// What it asks outside rt.rs (the host list's keep and deferred host work, the site table's program lookup, the
// view's making, shows::wrote, descriptor's structure_view_at and remake, host::retire of what a slot let go, the
// lines) is a `ShowCalls` entry; real_show_calls() (rt_show_win.cpp) are the real ones. install_show() (called by
// rt::install()) fills DrawHooks rt_walks_bound/rt_heap_structures/rt_walks_unbuilt/rt_structure/rt_pool/
// rt_counters and descriptor::host HostHooks::rt_show.
#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>

#include "larp/core/base.h"
#include "larp/gpu/rt_map.h"

struct ID3D12Resource;

namespace larp::gpu::rt {

// Per program of the site table: its structure views bound to a host top level, to the empty one, its dispatches
// dropped before the host side was ready, its dispatches bound with its walks.
inline constexpr usize kPBoundHost = 0;
inline constexpr usize kPBoundEmpty = 1;
inline constexpr usize kPDropped = 2;
inline constexpr usize kPWalksBound = 3;
// Programs of the site table counted at most (the table has fewer).
inline constexpr usize kProgramsMost = 256;
[[nodiscard]] std::atomic<u64>& p(usize program, usize what) noexcept;
// Counts `what` for the program with this hash (hexadecimal, as logs name it) where it is in the site table.
void count(std::string_view hash, usize what);
// The hash as Rust's u64::from_str_radix(hash, 16) reads it (an optional '+', hex digits, no overflow).
[[nodiscard]] std::optional<u64> hex(std::string_view hash) noexcept;

// The heap slots' counts: remakes retired, remakes run, slots made while the host side was not ready, dispatches of
// programs that read heap structures, those dispatched while no slot showed a structure.
inline constexpr usize kHRetired = 0;
inline constexpr usize kHRun = 1;
inline constexpr usize kHUnready = 2;
inline constexpr usize kHDispatches = 3;
inline constexpr usize kHNoneShown = 4;
[[nodiscard]] std::atomic<u64>& h(usize i) noexcept;

// The host GPU address of the top level a structure view names (the host structure mapped at `title`, else the
// empty one), kept with what it holds until `list` is reset, and its instance array's (the pool's start where it
// has none); none before Ready is made (the dispatch is dropped, said once). Counted for `hash`.
[[nodiscard]] std::optional<std::pair<u64, u64>> structure(const list::HostList* list, std::optional<u64> title,
                                                           std::string_view hash, u32 view);

// Makes the host slot at `at` (a CPU descriptor handle) for the title slot `handle`, which holds a structure view
// of the top level at `title`: of the newest top level built there, else of the empty one. What the slot keeps;
// null before Ready is made (the slot is made null, and made again at the first bind of a program that reads it).
[[nodiscard]] HostRef show(u64 handle, u64 title, usize at);

// The top level at `dest` was built on `l` into `gpu`: its slots show it once `l`'s submission has finished (its
// first build: a Remake), else they keep what it holds now.
void shown_built(const list::HostList* l, u64 dest, const HostRef& resource, u64 gpu, const Held& span,
                 const std::shared_ptr<Holds>& holds);

// Let go of when the submission that builds a top level has finished: the slots of `dest` show it.
struct Remake {
  u64 dest = 0;
  std::optional<Shown> shown;
  Remake(u64 dest_, std::optional<Shown> shown_) : dest(dest_), shown(std::move(shown_)) {}
  Remake(Remake&& o) noexcept : dest(o.dest), shown(std::exchange(o.shown, std::nullopt)) {}
  Remake& operator=(Remake&&) = delete;
  Remake(const Remake&) = delete;
  Remake& operator=(const Remake&) = delete;
  ~Remake();
};

// At a bind of a program that picks structures from the view heap: slots made before Ready are made, and the list
// keeps what every slot shows and the structure at its title address now. False before Ready (counted for `hash`).
bool heap_structures(const list::HostList* list, std::string_view hash);

// The pool's address and the sites' counters' (none before Ready is made).
[[nodiscard]] std::optional<u64> pool();
[[nodiscard]] std::optional<u64> counters();
// A listed program bound with its walks; a program that reads title memory and traces no host structure.
void walks_bound(std::string_view hash);
void walks_unbuilt(std::string_view hash);

// ---- calls ----

struct ShowCalls {
  // larp_shader::emit::sites::program(hash) (null: none).
  std::optional<usize> (*program)(u64 hash) = nullptr;
  // HostList::keep(resource), defer_host(work).
  void (*keep)(const list::HostList* list, const HostRef& resource) = nullptr;
  void (*defer_host)(const list::HostList* list, std::move_only_function<void()> work) = nullptr;
  // The host device's CreateShaderResourceView of a structure view of `gpu` at the CPU handle `at`; false: no host.
  bool (*make_view)(u64 gpu, usize at) = nullptr;
  // descriptor::structure_view_at(handle), descriptor::remake(handle, By::Write).
  std::optional<u64> (*structure_view_at)(u64 handle) = nullptr;
  void (*remake)(u64 handle) = nullptr;
  // host::retire of what a slot keeps (a top level's holds, a span) and of a Remake.
  void (*retire_holds)(std::shared_ptr<Holds> holds) = nullptr;
  void (*retire_span)(Held span) = nullptr;
  void (*retire_remake)(Remake remake) = nullptr;
  // One reference of a shown top level's buffer handed to the slot (AddRef'd: the descriptor heap adopts it).
  ID3D12Resource* (*adopt)(const HostRef& resource) = nullptr;
  // The lines (warn): dispatches dropped before Ready (once), a heap program with no slot shown (once), a program
  // with its walks / walks of the console's structures (once per hash).
  void (*said_dropped)() = nullptr;
  void (*said_none_shown)(std::string_view hash) = nullptr;
  void (*said_walks)(std::string_view hash) = nullptr;
  void (*said_unbuilt)(std::string_view hash) = nullptr;
};
[[nodiscard]] const ShowCalls& show_calls() noexcept;
void set_show_calls(const ShowCalls& calls) noexcept;
[[nodiscard]] ShowCalls real_show_calls() noexcept;

// DrawHooks rt_* and descriptor::host HostHooks::rt_show (each table read first, others kept).
void install_show() noexcept;

}  // namespace larp::gpu::rt
