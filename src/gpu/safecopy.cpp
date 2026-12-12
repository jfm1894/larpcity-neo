// safecopy.rs's counts, copy and fill steps and hook table (gpu-mods-a-2); see gpu/safecopy.h. The copy itself and
// read with the layer's modules are safecopy_win.cpp's.
#include "larp/gpu/safecopy.h"

#include <mutex>

namespace larp::gpu::safecopy {

namespace {

Counts g_not_in_place{};

// In a copy or fill step: how::kNone until its first read says how it went; kNotStep outside one.
thread_local u8 t_step = kNotStep;

// The table as last set: a copy that is never changed once published and stays for the process (one per set that
// changes an entry: the installs', and the tests'), so a read of title memory takes it with one load and no lock.
// Null: nothing set. The lock is the setters' only.
std::mutex g_hooks_mu;
std::atomic<const SafecopyHooks*> g_hooks{nullptr};

ArenaCounts g_arena{};

}  // namespace

Counts& not_in_place_counts() noexcept { return g_not_in_place; }

ArenaCounts& arena_counts() noexcept { return g_arena; }

void not_in_place(usize why, usize len) noexcept {
  g_not_in_place[why][0].fetch_add(1, std::memory_order_relaxed);
  g_not_in_place[why][1].fetch_add(static_cast<u64>(len), std::memory_order_relaxed);
}

Step::~Step() { t_step = kNotStep; }

Step step() noexcept {
  t_step = how::kNone;
  return Step();
}

void step_read(u8 how) noexcept {
  if (t_step == how::kNone) t_step = how;
}

namespace detail {
u8 step_now() noexcept { return t_step; }
}  // namespace detail

void set_safecopy_hooks(const SafecopyHooks& hooks) noexcept {
  std::lock_guard lock(g_hooks_mu);
  const SafecopyHooks* const now = g_hooks.load();
  const SafecopyHooks was = now != nullptr ? *now : SafecopyHooks{};
  // The same entries as are published: a reader gets them either way.
  if (was.title_memory_reading_now == hooks.title_memory_reading_now &&
      was.title_memory_read_done == hooks.title_memory_read_done && was.read_only_why == hooks.read_only_why &&
      was.titleviews_shown == hooks.titleviews_shown) {
    return;
  }
  // Never freed: a reader may be copying the one published before.
  g_hooks.store(new SafecopyHooks(hooks));
}

SafecopyHooks safecopy_hooks() noexcept {
  const SafecopyHooks* const now = g_hooks.load();
  return now != nullptr ? *now : SafecopyHooks{};
}

}  // namespace larp::gpu::safecopy
