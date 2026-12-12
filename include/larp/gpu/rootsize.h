// The sizes of root views, as the engine has them, and the use of them (port of larp-gpu rootsize.rs at 06c7b857;
// the release patches leave the file as it was).
//
// The title binds a root view by address alone, so a view is taken as all that is left of its buffer (draw's
// root_srv/root_uav/root_view), and all of that is brought up to date for every draw. The engine knows the size: its
// setters store it beside the address before the bind. The front end replaces those setters (apps/larp pieces.cpp)
// and passes on what each stores (learned): the address as it will be bound, the size, and whether it is the compute
// setter or the graphics one.
//
// Carried, not looked up: what a setter stored is kept for the thread that ran it and for its kind (compute or
// graphics), and the next root shader resource view bind of that kind on that thread takes it if it binds that very
// address, in the same frame or the next (bound); it is then used up. The size travels with the bound root to every
// draw or dispatch that uses it. A root shader resource view with a size is brought up to date for exactly that many
// bytes (host's Step::Exact); without one, as before.
//
// The release build's parts: hooked, learned, bound. The address map, the tallies, used, taken_exact and the report
// are the diagnostics build's. The frame number is a RootsizeCalls entry (frame::current by default).
//
// fill_rootsize_hooks() sets ListHooks::rootsize_bound (the table read first, its other entries kept). The front end's
// layer::rootsize_hooked/learned are for host-21 (SWITCH-ON part c) to point at hooked/learned. Nothing calls
// fill_rootsize_hooks until host-21's install.
#pragma once

#include <optional>

#include "larp/core/base.h"

namespace larp::gpu::rootsize {

struct RootsizeCalls {
  u64 (*frame)() = nullptr;  // crate::frame::current
};
void set_rootsize_calls(const RootsizeCalls& calls) noexcept;
[[nodiscard]] const RootsizeCalls& rootsize_calls() noexcept;
[[nodiscard]] RootsizeCalls real_rootsize_calls() noexcept;

// The setters are replaced: binds take the sizes they store from here on.
void hooked() noexcept;

// A setter of the compute kind (`compute`) or the graphics one stored `address` for a bind to come on this thread,
// with the view's `size` in bytes.
void learned(bool compute, u64 address, u64 size) noexcept;

// The title bound a root shader resource view (or, with `uav`, an unordered access view) at `address` at root
// parameter `slot`, on this thread. The size the engine's setter of that kind stored on this thread for this address
// in this frame or the last, if one did and no bind took it yet (it is used up now); never for an unordered access
// view, nor a size of 0. None without the hooks.
[[nodiscard]] std::optional<u64> bound(bool compute, bool uav, u32 slot, u64 address) noexcept;

void fill_rootsize_hooks() noexcept;

namespace detail {
// Not hooked, and this thread's stored sizes forgotten (tests).
void reset() noexcept;
}  // namespace detail

}  // namespace larp::gpu::rootsize
