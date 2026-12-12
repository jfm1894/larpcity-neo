// host.rs's lists of the host (gpu-host-15a; host.rs 490-589, 2009-2044, 7805-8039). See host_lists.h.
#include "larp/gpu/host_lists.h"

#include <format>
#include <string>
#include <utility>

#include "larp/gpu/allocators.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/list.h"
#include "larp/gpu/host_present.h"
#include "larp/gpu/queues.h"

namespace larp::gpu::host {

namespace {

ListsCalls g_calls = real_lists_calls();

const ListsCalls& c() noexcept { return g_calls; }

void say(Level level, std::string_view text) { c().log(level, text); }

// The card's clock (CLOCK, WATCH): leaked, as the Rust's static.
struct ClockCell {
  std::mutex mu;
  bool made = false;
  CardClock* clock = nullptr;
  bool watched = false;
};
ClockCell& clock_cell() noexcept {
  static ClockCell* cell = new ClockCell();
  return *cell;
}

// counted_list's make_list: a host list, open on one of this thread's allocators or closed on none.
std::expected<std::unique_ptr<list::HostList>, WinError> make_list(const Host& host, bool open) {
  std::unique_ptr<list::HeldLease> lease;
  ListRef list;
  if (open) {
    auto made = c().create(allocators::kDirect, host.device);
    if (!made) return std::unexpected(made.error());
    lease = std::move(made->first);
    list = ListRef(made->second);
  } else {
    auto made = c().closed_list(allocators::kDirect, host.device);
    if (!made) return std::unexpected(made.error());
    list = ListRef(*made);
  }
  auto list7 = c().cast7(list.get());
  if (!list7) {
    // The Rust's locals go in reverse: the list, then the lease.
    list.reset();
    lease.reset();
    return std::unexpected(list7.error());
  }
  auto made = std::make_unique<list::HostList>();
  made->list = list.take();
  made->list7 = *list7;
  made->owns_list = true;
  made->dirty.store(lease != nullptr, std::memory_order_relaxed);
  made->leases[list::kLeaseList] = std::move(lease);
  made->id_.store(fresh_id(), std::memory_order_relaxed);
  return made;
}

std::expected<std::unique_ptr<list::HostList>, WinError> counted_list(const Host& host, bool open) {
  if (c().made_at != nullptr) c().made_at("host list", 0);
  auto made = make_list(host, open);
  report_counters().lists[0].fetch_add(1, std::memory_order_relaxed);
  return made;
}

}  // namespace

void ListRef::reset() noexcept {
  if (list_ != nullptr) c().release(std::exchange(list_, nullptr));
}

const ListsCalls& lists_calls() noexcept { return g_calls; }

void set_lists_calls(const ListsCalls& calls) noexcept {
  const ListsCalls real = real_lists_calls();
  g_calls = calls;
  auto fill = [](auto& entry, auto real_entry) {
    if (entry == nullptr) entry = real_entry;
  };
  fill(g_calls.made_at, real.made_at);
  fill(g_calls.create, real.create);
  fill(g_calls.closed_list, real.closed_list);
  fill(g_calls.open, real.open);
  fill(g_calls.cast7, real.cast7);
  fill(g_calls.cast_command_list, real.cast_command_list);
  fill(g_calls.create_allocator, real.create_allocator);
  fill(g_calls.create_list, real.create_list);
  fill(g_calls.close, real.close);
  fill(g_calls.create_fence, real.create_fence);
  fill(g_calls.add_ref, real.add_ref);
  fill(g_calls.release, real.release);
  fill(g_calls.spawn, real.spawn);
  fill(g_calls.clock_watch, real.clock_watch);
  fill(g_calls.clock_held, real.clock_held);
  fill(g_calls.layer, real.layer);
  fill(g_calls.layer_close, real.layer_close);
  fill(g_calls.sync_on, real.sync_on);
  fill(g_calls.log, real.log);
}

ListPools& list_pools() noexcept {
  static ListPools* pools = new ListPools();
  return *pools;
}

void keep_small(u64 number, Small sent, std::vector<std::shared_ptr<shadow::Shadow>> held) {
  sent.lease->closed();
  ListPools& p = list_pools();
  std::lock_guard lock(p.small_mu);
  SmallList kept;
  kept.number = number;
  kept.lease = std::move(sent.lease);
  kept.list = std::move(sent.list);
  kept.held = std::move(held);
  p.small_lists.push_back(std::move(kept));
}

void keep_copy(u64 number, Small copy) {
  copy.lease->closed();
  ListPools& p = list_pools();
  std::lock_guard lock(p.copy_mu);
  CopyList kept;
  kept.number = number;
  kept.lease = std::move(copy.lease);
  kept.list = std::move(copy.list);
  p.copy_lists.push_back(std::move(kept));
}

std::expected<std::unique_ptr<list::HostList>, WinError> new_list(const Host& host) { return counted_list(host, true); }

std::expected<std::unique_ptr<list::HostList>, WinError> new_closed_list(const Host& host) {
  return counted_list(host, false);
}

std::optional<Prelude> own_pair(const Host& host) {
  if (c().made_at != nullptr) c().made_at("allocator and list", 0);
  auto failed = [](const WinError& e) -> std::optional<Prelude> {
    say(Level::Warn, std::format("copies in the card's memory: no allocator and list error={}", error_text(e)));
    return std::nullopt;
  };
  auto allocator = c().create_allocator(host.device);
  if (!allocator) return failed(allocator.error());
  auto list = c().create_list(host.device, *allocator);
  if (!list) {
    c().release(*allocator);
    return failed(list.error());
  }
  if (auto closed = c().close(*list); !closed) {
    // The Rust's locals go in reverse: the list, then the allocator.
    c().release(*list);
    c().release(*allocator);
    return failed(closed.error());
  }
  return Prelude(Held<ID3D12CommandAllocator>(*allocator), Held<ID3D12GraphicsCommandList>(*list));
}

ListRef closed_list(const Host& host, usize kind) {
  if (c().made_at != nullptr) c().made_at(kind == allocators::kCopy ? "copy list" : "list", 0);
  auto made = c().closed_list(kind, host.device);
  if (!made) {
    say(Level::Warn, std::format("host lists: no list of our own error={}", error_text(made.error())));
    return ListRef();
  }
  return ListRef(*made);
}

ListRef prelude_list(const Host& host) {
  report_counters().lists[1].fetch_add(1, std::memory_order_relaxed);
  return closed_list(host, allocators::kDirect);
}

CardClock* current_card_clock() {
  ClockCell& cell = clock_cell();
  std::lock_guard lock(cell.mu);
  return cell.clock;
}

CardClock* card_clock(const Host& host) {
  ClockCell& cell = clock_cell();
  std::lock_guard lock(cell.mu);
  if (!cell.made) {
    cell.made = true;
    ID3D12Fence* const first = c().create_fence(host.device);
    ID3D12Fence* const second = first != nullptr ? c().create_fence(host.device) : nullptr;
    if (first != nullptr && second == nullptr) c().release(first);
    if (first != nullptr && second != nullptr) {
      auto* clock = new CardClock();
      clock->fences = {first, second};
      for (usize q = 0; q < 2; ++q) {
        c().add_ref(host.fences[q]);
        clock->host[q] = static_cast<ID3D12Fence*>(host.fences[q]);
      }
      clock->state = clock_state_at(now_us());
      cell.clock = clock;
    }
  }
  CardClock* const clock = cell.clock;
  if (clock == nullptr) return nullptr;
  if (!cell.watched) {
    cell.watched = true;
    for (const usize queue : {queues::kGraphics, queues::kCompute}) {
      auto watch = c().clock_watch;
      if (auto e = c().spawn(std::format("larp-card-clock-{}", queues::name(queue)),
                             [watch, clock, queue] { watch(*clock, queue); })) {
        say(Level::Warn, std::format("card's clock: no thread; its idle times stay 0 error={}", *e));
      }
      auto held = c().clock_held;
      if (auto e = c().spawn(std::format("larp-card-clock-{}-held", queues::name(queue)),
                             [held, clock, queue] { held(*clock, queue); })) {
        say(Level::Warn, std::format("card's clock: no thread; its held times stay 0 error={}", *e));
      }
    }
  }
  return clock;
}

std::optional<Small> small_list(const Host& host) {
  const u64 done = finished();
  ListRef kept;
  {
    ListPools& p = list_pools();
    std::lock_guard lock(p.small_mu);
    // Those whose submission has finished give their allocators back.
    for (SmallList& s : p.small_lists) {
      if (s.number <= done) s.lease.reset();
    }
    for (usize i = 0; i < p.small_lists.size(); ++i) {
      if (p.small_lists[i].number > done) continue;
      SmallList taken = std::move(p.small_lists[i]);
      if (i + 1 != p.small_lists.size()) p.small_lists[i] = std::move(p.small_lists.back());
      p.small_lists.pop_back();
      kept = std::move(taken.list);
      break;  // taken's copies go here, under the lock, as the Rust's tuple does
    }
  }
  if (!kept) {
    kept = closed_list(host, allocators::kDirect);
    if (!kept) return std::nullopt;
  }
  auto lease = c().open(allocators::kDirect, kept.get());
  if (!lease) {
    say(Level::Warn,
        std::format("submissions: a list sent ahead of one did not open error={}", error_text(lease.error())));
    return std::nullopt;
  }
  Small out;
  out.lease = std::move(*lease);
  out.list = std::move(kept);
  return out;
}

ID3D12CommandList* sync_list(const Host& host, u64 number) {
  std::optional<Small> sent = small_list(host);
  if (!sent) return nullptr;
  ID3D12GraphicsCommandList* const list = sent->list.get();
  c().layer(list, false, "layer: title's waits for earlier work, recorded again");
  const bool recorded = c().sync_on(list);
  // (A list not sent is not closed for the card's times: they are not read.)
  if (recorded) c().layer_close(list);
  // Closed also where nothing was recorded, as a list kept is.
  const bool closed = c().close(list).has_value();
  ID3D12CommandList* out = nullptr;
  if (recorded && closed) {
    if (auto cast = c().cast_command_list(list)) out = *cast;
  }
  keep_small(number, std::move(*sent), {});
  return out;
}

void fill_lists_hooks() {
  PresentCalls p = present_calls();
  p.new_list = [](const Host& h) -> std::expected<list::HostList*, WinError> {
    auto made = new_list(h);
    if (!made) return std::unexpected(made.error());
    return made->release();
  };
  set_present_calls(p);

  list::ListHooks l = list::list_hooks();
  // host::host().is_some(): without it list.rs's host_there() is false, so no title list gets a host list.
  l.host = [] { return host() != nullptr; };
  l.host_new_list = [](std::string* error) -> list::HostList* {
    Host* const h = host();
    if (h == nullptr) return nullptr;
    auto made = new_list(*h);
    if (!made) {
      if (error != nullptr) *error = error_text(made.error());
      return nullptr;
    }
    return made->release();
  };
  l.host_new_closed_list = []() -> list::HostList* {
    Host* const h = host();
    if (h == nullptr) return nullptr;
    auto made = new_closed_list(*h);
    return made ? made->release() : nullptr;
  };
  l.host_list_drop = [](list::HostList* list) { delete list; };
  list::set_list_hooks(l);

  HostListCalls hl = host_list_calls();
  hl.prelude_list = []() -> ID3D12GraphicsCommandList* {
    Host* const h = host();
    return h != nullptr ? prelude_list(*h).take() : nullptr;
  };
  set_host_list_calls(hl);
}

namespace detail {
void reset_card_clock() noexcept {
  ClockCell& cell = clock_cell();
  std::lock_guard lock(cell.mu);
  cell.made = false;
  cell.clock = nullptr;
  cell.watched = false;
}
}  // namespace detail

}  // namespace larp::gpu::host
