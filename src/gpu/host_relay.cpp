// host.rs's card work before and after a submission (gpu/host_relay.h): make_card_work, make_card_inflight,
// card_before, card_results_low, card_done, every outside call through RelayCalls.
// shadow_copy.h first: <windows.h> (host_cardwork.h's) defines `small`.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_relay.h"

#include <algorithm>
#include <format>
#include <mutex>
#include <unordered_set>

#include "larp/gpu/host_batch.h"
#include "larp/gpu/host_pure.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/queues.h"
#include "larp/gpu/submitzones.h"

namespace larp::gpu::host {

namespace {

// The defaults of the Host methods of other steps, until host-21 points them at the Host's.
std::optional<Prelude> no_own_pair(Host&) { return std::nullopt; }
void no_card_sent(Host&, usize) {}
void no_behind_copies(Host&, usize) {}
bool no_flights(Host&, usize, u64, const std::function<void(std::span<const FlightAt>, u64)>&) { return false; }
bool no_order(Host&, usize, u64, usize) { return false; }

RelayCalls filled(const RelayCalls& calls) {
  const RelayCalls real = real_relay_calls();
  RelayCalls r = calls;
  auto fill = [](auto& entry, auto real_entry) {
    if (entry == nullptr) entry = real_entry;
  };
  fill(r.own_pair, real.own_pair);
  fill(r.card_sent, real.card_sent);
  fill(r.behind_copies, real.behind_copies);
  fill(r.flights, real.flights);
  fill(r.order, real.order);
  fill(r.own_pair, &no_own_pair);
  fill(r.card_sent, &no_card_sent);
  fill(r.behind_copies, &no_behind_copies);
  fill(r.flights, &no_flights);
  fill(r.order, &no_order);
  fill(r.shared_buffer, real.shared_buffer);
  fill(r.uav_buffer, real.uav_buffer);
  fill(r.name, real.name);
  fill(r.compare_root, real.compare_root);
  fill(r.fetch_root, real.fetch_root);
  fill(r.card_dirty, real.card_dirty);
  fill(r.layer, real.layer);
  fill(r.layer_close, real.layer_close);
  fill(r.fail, real.fail);
  fill(r.warn, real.warn);
  fill(r.debug, real.debug);
  fill(r.compile, real.compile);
  fill(r.create_compute_pso, real.create_compute_pso);
  fill(r.allocator_reset, real.allocator_reset);
  fill(r.list_reset, real.list_reset);
  fill(r.close, real.close);
  fill(r.cast_list, real.cast_list);
  fill(r.copy_buffer_region, real.copy_buffer_region);
  fill(r.transitions, real.transitions);
  fill(r.uav_barrier, real.uav_barrier);
  fill(r.set_root_signature, real.set_root_signature);
  fill(r.set_pipeline_state, real.set_pipeline_state);
  fill(r.set_srv, real.set_srv);
  fill(r.set_uav, real.set_uav);
  fill(r.set_constants, real.set_constants);
  fill(r.dispatch, real.dispatch);
  fill(r.execute, real.execute);
  fill(r.gpu_address, real.gpu_address);
  return r;
}

RelayCalls& table() {
  static RelayCalls calls = filled(RelayCalls{});
  return calls;
}

const RelayCalls& c() { return table(); }

using shadow::Range;
using shadow::Shadow;
using shadow::ShadowRef;

ID3D12Resource* res(const shadow::HostRef& r) { return static_cast<ID3D12Resource*>(r.get()); }
ID3D12Resource* buffer_of(const Shadow& s) { return res(s.buffer); }
usize key(const ShadowRef& s) { return reinterpret_cast<usize>(s.get()); }

// A buffer the shadow holds from now on: its reference let go with the last holder.
shadow::HostRef held_ref(ID3D12Resource* object) {
  return shadow::HostRef(object, [](void* p) {
    if (p != nullptr) plan_calls().release(p);
  });
}

// work.sync.pop().or_else(|| self.own_pair()).
std::optional<Prelude> take_list(Host& host, std::vector<Prelude>& kept) {
  if (!kept.empty()) {
    Prelude p = std::move(kept.back());
    kept.pop_back();
    return p;
  }
  return c().own_pair(host);
}

// Close, cast and ExecuteCommandLists on the graphics queue, as a host call.
std::expected<void, WinError> close_and_send(Host& host, ID3D12GraphicsCommandList* list) {
  const RelayCalls& k = c();
  return submitzones::host([&]() -> std::expected<void, WinError> {
    if (auto closed = k.close(list); !closed) return closed;
    auto cast = k.cast_list(list);
    if (!cast) return std::unexpected(cast.error());
    const Held<ID3D12CommandList> sent(*cast);
    k.execute(host.queues[queues::kGraphics], sent.get());
    return {};
  });
}

// The allocator's and the list's Reset, as a host call.
std::expected<void, WinError> reset(Prelude& p) {
  const RelayCalls& k = c();
  return submitzones::host([&]() -> std::expected<void, WinError> {
    if (auto a = k.allocator_reset(p.first.get()); !a) return a;
    return k.list_reset(p.second.get(), p.first.get());
  });
}

}  // namespace

const RelayCalls& relay_calls() noexcept { return table(); }

void set_relay_calls(const RelayCalls& calls) noexcept { table() = filled(calls); }

std::expected<CardWork, WinError> make_card_work(Host& host) {
  const RelayCalls& k = c();
  const Compiled compiled = k.compile(kCardCompareWide, "card compare", "main", "cs_5_1", true);
  if (compiled.error) {
    if (compiled.errors) {
      k.warn(std::format("card compare: its shader did not compile: {}", detail::utf8_lossy(*compiled.errors)));
    }
    return std::unexpected(*compiled.error);
  }
  if (!compiled.code) return std::unexpected(error_empty());
  const std::vector<u8>& code = *compiled.code;
  const auto list = [&]() -> std::expected<Prelude, WinError> {
    std::optional<Prelude> p = k.own_pair(host);
    if (!p) return std::unexpected(error_empty());
    return std::move(*p);
  };
  // A megabyte of results: 262,144 pieces, 16 GB of declared ranges in one submission.
  constexpr u64 kResults = u64{1} << 20;
  const std::optional<MappedBuffer> shared = k.shared_buffer(host, hostmem::Pool::ReadBack, kResults);
  if (!shared) return std::unexpected(error_empty());
  Held<ID3D12Resource> differs(shared->buffer);
  k.name(differs.get(), "card compare results");
  auto root = k.compare_root(host.device);
  if (!root) return std::unexpected(root.error());
  Held<ID3D12RootSignature> root_held(*root);
  auto pso = k.create_compute_pso(host.device, root_held.get(), code);
  if (!pso) return std::unexpected(pso.error());
  Held<ID3D12PipelineState> pso_held(*pso);
  CardWork work;
  auto sync = list();
  if (!sync) return std::unexpected(sync.error());
  work.sync.push_back(std::move(*sync));
  auto check = list();
  if (!check) return std::unexpected(check.error());
  work.check.push_back(std::move(*check));
  auto fetch = list();
  if (!fetch) return std::unexpected(fetch.error());
  work.fetch = std::move(*fetch);
  work.root = std::move(root_held);
  work.pso = std::move(pso_held);
  work.differs = Mapped{std::move(differs), reinterpret_cast<usize>(shared->data), kResults};
  if (inflight_fetch()) work.inflight = make_card_inflight(host, kResults);
  return work;
}

std::optional<CardInflight> make_card_inflight(Host& host, u64 results) {
  const RelayCalls& k = c();
  auto made = [&]() -> std::expected<CardInflight, WinError> {
    const Compiled compiled = k.compile(kCardFetch, "card fetch in flight", "main", "cs_5_1", false);
    if (compiled.error) return std::unexpected(*compiled.error);
    if (!compiled.code) return std::unexpected(error_empty());
    const u32 slots = inflight_slots(INFLIGHT_FETCH_BYTES);
    const std::optional<MappedBuffer> table = k.shared_buffer(host, hostmem::Pool::ReadBack, 4 + results);
    if (!table) return std::unexpected(error_empty());
    Held<ID3D12Resource> table_held(table->buffer);
    k.name(table_held.get(), "card fetch in flight: tickets");
    const u64 fetched_bytes = u64{slots} * INFLIGHT_SLOT;
    const std::optional<MappedBuffer> fetched = k.shared_buffer(host, hostmem::Pool::ReadBack, fetched_bytes);
    if (!fetched) return std::unexpected(error_empty());
    Held<ID3D12Resource> fetched_held(fetched->buffer);
    k.name(fetched_held.get(), "card fetch in flight: pieces");
    // The mapping holds the counter; nothing of ours ran on the card with it yet.
    *reinterpret_cast<volatile u32*>(table->data) = 0;
    auto root = k.fetch_root(host.device);
    if (!root) return std::unexpected(root.error());
    Held<ID3D12RootSignature> root_held(*root);
    auto pso = k.create_compute_pso(host.device, root_held.get(), *compiled.code);
    if (!pso) return std::unexpected(pso.error());
    CardInflight inflight;
    inflight.root = std::move(root_held);
    inflight.pso = Held<ID3D12PipelineState>(*pso);
    inflight.table = Mapped{std::move(table_held), reinterpret_cast<usize>(table->data), 4 + results};
    inflight.fetched = MappedAs<u32>{std::move(fetched_held), reinterpret_cast<usize>(fetched->data), slots};
    inflight.landed = 0;
    return inflight;
  }();
  if (made) {
    k.debug(std::format("card copies' pieces: flagged ones are fetched inside their flights slots={}",
                        made->fetched.size));
    return std::move(*made);
  }
  k.warn(std::format(
      "card copies' pieces: no fetch inside flights; they are fetched after their flight lands error={}",
      error_text(made.error())));
  return std::nullopt;
}

std::optional<CardPlan> card_before(Host& host, std::span<const Declared> back, bool flown) {
  const RelayCalls& k = c();
  // The ranges this submission's shaders may write, per copy in card memory.
  std::vector<Declared> declared;
  for (const auto& [s, r] : back) {
    if (s->carded()) declared.emplace_back(s, r);
  }
  // The compute flights in the air the sends below go behind: the newest, and the host copies they name (none: one
  // of them is not known). Taken before the order of the queue is held.
  std::optional<std::pair<u64, std::optional<std::unordered_set<usize>>>> air;
  (void)k.flights(host, queues::kCompute, 0, [&](std::span<const FlightAt> flights, u64 waited) {
    std::vector<const FlightAt*> live;
    for (const FlightAt& f : flights) {
      if (f.fence > waited) live.push_back(&f);
    }
    if (live.empty()) return;
    const u64 latest = live.back()->fence;
    std::optional<std::unordered_set<usize>> named(std::in_place);
    for (const FlightAt* f : live) {
      if (f->touch != nullptr && named) {
        const Touch& t = *f->touch;
        named->insert(t.held.begin(), t.held.end());
        for (const auto& [copy, ranges] : t.reads) named->insert(copy);
        for (const auto& [copy, ranges] : t.writes) named->insert(copy);
        for (const auto& [copy, ranges] : t.steps) named->insert(copy);
        named->insert(t.card.begin(), t.card.end());
      } else {
        named.reset();
      }
    }
    air.emplace(latest, std::move(named));
  });
  // With the relay: the order of the queue is held from here until what is taken is on the queue, and the taking is
  // numbered.
  std::unique_lock<std::mutex> order;
  u64 sent_as = 0;
  if (late()) {
    QueueOrder& q = queue_order();
    order = std::unique_lock(q.mu);
    q.count += 1;
    sent_as = q.count;
  }
  auto dirty = k.card_dirty(sent_as);
  // The submission's copies between host copies (copy_late, refresh_late).
  std::vector<CardCopy> copies = std::exchange(late_plan().card_copies, {});
  if (declared.empty() && dirty.empty() && copies.empty()) return std::nullopt;
  CardWorkSlot& slot = card_work();
  const std::unique_lock work_lock(slot.mu);
  if (!slot.work) return std::nullopt;
  CardWork& work = *slot.work;
  // A copy whose shader writes are declared for the first time gets its bytes from before, whole.
  std::vector<ShadowRef> whole;
  for (const Declared& d : declared) {
    const ShadowRef& shadow = d.first;
    const bool made = shadow->card_make_before([&](u64 size) -> shadow::HostRef {
      ID3D12Resource* before = k.uav_buffer(host, hostmem::Pool::Copies, shadow::card_hash_bytes(size));
      if (before == nullptr) return {};
      k.name(before, "title buffer on the card, hashes of its pieces");
      return held_ref(before);
    });
    if (made) {
      whole.push_back(shadow);
      const bool there = std::any_of(dirty.begin(), dirty.end(), [&](const auto& e) { return e.first == shadow; });
      if (!there) dirty.emplace_back(shadow, std::vector<Range>{});
    }
  }
  // The sends below behind the compute flights in the air, and marked for the compute queue's lists.
  if (!dirty.empty() || !copies.empty()) host.sends_made.store(true, std::memory_order_relaxed);
  if (air && (!dirty.empty() || !copies.empty())) {
    const u64 latest = air->first;
    const auto& named = air->second;
    bool touches = true;
    if (named) {
      touches = std::any_of(dirty.begin(), dirty.end(), [&](const auto& d) { return named->contains(key(d.first)); }) ||
                std::any_of(copies.begin(), copies.end(), [&](const CardCopy& cc) {
                  return named->contains(key(cc.src)) || named->contains(key(cc.dst));
                });
    }
    const usize why = touches ? queues::kWhySend : queues::kWhyUntold;
    if (k.order(host, queues::kGraphics, latest, why) && !touches) queues::untold_send(queues::kSendCopies);
  }
  // A copy between host copies may write or read a buffer the copy queue was sent bytes for: the graphics queue goes
  // behind those first, as the submission's lists do.
  if (!copies.empty()) k.behind_copies(host, queues::kGraphics);
  std::vector<std::pair<bool, Prelude>> used;
  if (!dirty.empty()) {
    std::optional<Prelude> sync = take_list(host, work.sync);
    if (!sync) {
      k.fail("no host list to bring host copies in the card's memory up to date");
      return std::nullopt;
    }
    ID3D12GraphicsCommandList* const list = sync->second.get();
    const auto recorded = [&]() -> std::expected<void, WinError> {
      if (auto r = reset(*sync); !r) return r;
      k.layer(list, true, "layer: card copies brought up to date");
      const auto copy = [&](const Shadow& shadow, ID3D12Resource* staging, std::span<const Range> ranges) {
        for (const auto& [a, b] : ranges) {
          k.copy_buffer_region(list, buffer_of(shadow), a, staging, a, b - a);
          shadow::counters().card_stats[0].fetch_add(b - a, std::memory_order_relaxed);
        }
        shadow::counters().card_stats[1].fetch_add(ranges.size(), std::memory_order_relaxed);
      };
      // All copies first, then one barrier, then all passes.
      std::vector<Transition> barriers;
      for (const auto& [shadow, ranges] : dirty) {
        const auto sides = shadow->card_sides();
        if (!sides) continue;
        copy(*shadow, res(sides->staging), ranges);
        if (sides->before && !ranges.empty()) {
          barriers.push_back(Transition{buffer_of(*shadow), static_cast<u32>(D3D12_RESOURCE_STATE_COPY_DEST),
                                        static_cast<u32>(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)});
        }
      }
      if (!barriers.empty()) k.transitions(list, barriers);
      for (const auto& entry : dirty) {
        const ShadowRef& shadow = entry.first;
        const std::vector<Range>& ranges = entry.second;
        const auto sides = shadow->card_sides();
        if (!sides) continue;
        if (!sides->before) continue;
        // `before` holds a 128-bit hash of each 64 KiB piece. The pieces just sent up are hashed again, all of them
        // the first time; the compare after the lists hashes the declared pieces and flags those whose hash is
        // another.
        k.set_root_signature(list, work.root.get());
        k.set_pipeline_state(list, work.pso.get());
        k.set_srv(list, 1, k.gpu_address(buffer_of(*shadow)));
        k.set_uav(list, 2, k.gpu_address(res(sides->before)));
        k.set_uav(list, 3, k.gpu_address(work.differs.buffer.get()));
        std::vector<shadow::CardSpan> runs;
        if (std::any_of(whole.begin(), whole.end(), [&](const ShadowRef& s) { return s == shadow; })) {
          runs.push_back(shadow->card_run(0, ~usize{0}));
        } else {
          for (const auto& [a, b] : ranges) runs.push_back(shadow->card_run(a, b));
        }
        card_counters().card_passes[0].fetch_add(runs.size(), std::memory_order_relaxed);
        u64 pieces = 0;
        for (const auto& run : runs) pieces += run.pieces;
        card_counters().card_passes[1].fetch_add(pieces, std::memory_order_relaxed);
        for (const auto& run : runs) {
          const u32 constants[6] = {run.first, run.skew, static_cast<u32>(sides->size), run.pieces, 0, 0};
          k.set_constants(list, 0, 6, constants, 0);
          k.dispatch(list, run.pieces, 1, 1);
        }
      }
      k.layer_close(list);
      return close_and_send(host, list);
    }();
    if (!recorded) {
      k.fail(std::format("host copies in the card's memory could not be brought up to date ({})",
                         error_text(recorded.error())));
      return std::nullopt;
    }
    k.card_sent(host, queues::kGraphics);
    used.emplace_back(false, std::move(*sync));
  }
  // Behind the send-up, in a list of their own: the copies between host copies, ahead of the submission's lists.
  if (!copies.empty()) {
    std::optional<Prelude> sync = take_list(host, work.sync);
    if (!sync) {
      k.fail("no host list for copies between host copies on the card");
      return std::nullopt;
    }
    ID3D12GraphicsCommandList* const list = sync->second.get();
    const auto recorded = [&]() -> std::expected<void, WinError> {
      if (auto r = reset(*sync); !r) return r;
      k.layer(list, true, "layer: copies between card copies");
      for (const CardCopy& cc : copies) {
        k.copy_buffer_region(list, buffer_of(*cc.dst), cc.to, buffer_of(*cc.src), cc.from, cc.len);
      }
      k.layer_close(list);
      return close_and_send(host, list);
    }();
    if (!recorded) {
      k.fail(std::format("copies between host copies on the card could not be sent ({})", error_text(recorded.error())));
      return std::nullopt;
    }
    k.card_sent(host, queues::kGraphics);
    used.emplace_back(false, std::move(*sync));
  }
  // The copies' buffers live until the flight lands.
  CardPlan plan;
  for (auto& [shadow, ranges] : dirty) plan.synced.push_back(std::move(shadow));
  for (CardCopy& cc : copies) {
    plan.synced.push_back(std::move(cc.src));
    plan.synced.push_back(std::move(cc.dst));
  }
  if (order.owns_lock()) order.unlock();
  plan.lists = std::move(used);
  plan.sent_as = sent_as;
  // Each byte once, as the copy-back joins the declared ranges. The results go behind those of plans still in the
  // air.
  u32 at = work.taken;
  for (const auto& [shadow, ranges] : declared) {
    std::vector<Range> sorted = ranges;
    std::sort(sorted.begin(), sorted.end());
    std::vector<Range> spans;
    for (const auto& [from, to] : sorted) {
      if (!spans.empty() && from <= spans.back().second) {
        spans.back().second = std::max(spans.back().second, to);
      } else {
        spans.emplace_back(from, to);
      }
    }
    const auto sides = shadow->card_sides();
    const bool twin = sides && sides->before;
    for (const auto& [from, to] : spans) {
      const std::optional<shadow::CardSpan> span = shadow->card_span(from, to);
      if (!span) continue;
      const bool compared = twin && u64{static_cast<u32>(at + span->pieces)} * 4 <= work.differs.size;
      plan.ranges.push_back(CardRange{shadow, {from, to}, *span, at, compared});
      if (compared) at += span->pieces;
    }
  }
  work.taken = at;
  if (std::any_of(plan.ranges.begin(), plan.ranges.end(), [](const CardRange& r) { return r.compared; })) {
    std::optional<Prelude> check = take_list(host, work.check);
    if (!check) {
      k.fail("no host list for the compare of host copies in the card's memory");
      return std::nullopt;
    }
    ID3D12CommandAllocator* const allocator = check->first.get();
    ID3D12GraphicsCommandList* const list = check->second.get();
    const auto recorded = [&]() -> std::expected<ID3D12CommandList*, WinError> {
      if (auto a = k.allocator_reset(allocator); !a) return std::unexpected(a.error());
      if (auto r = k.list_reset(list, allocator); !r) return std::unexpected(r.error());
      k.layer(list, false, "layer: compare of card copies");
      // What the submission's shaders wrote, first.
      k.uav_barrier(list);
      k.set_root_signature(list, work.root.get());
      k.set_pipeline_state(list, work.pso.get());
      k.set_uav(list, 3, k.gpu_address(work.differs.buffer.get()));
      for (const CardRange& r : plan.ranges) {
        if (!r.compared) continue;
        const auto sides = r.shadow->card_sides();
        if (!sides || !sides->before) continue;
        const u32 constants[6] = {r.span.first, r.span.skew,  static_cast<u32>(sides->size),
                                  r.span.pieces, r.at * 4, flown ? 2u : 1u};
        k.set_constants(list, 0, 6, constants, 0);
        k.set_srv(list, 1, k.gpu_address(buffer_of(*r.shadow)));
        k.set_uav(list, 2, k.gpu_address(res(sides->before)));
        k.dispatch(list, r.span.pieces, 1, 1);
        card_counters().card_passes[2].fetch_add(1, std::memory_order_relaxed);
      }
      // The fetch inside the flight (inflight_fetch): behind every compare of the list, the pieces they flagged go
      // to slots in the PC's memory.
      if (flown && work.inflight) {
        const CardInflight& inflight = *work.inflight;
        k.uav_barrier(list);
        k.set_root_signature(list, inflight.root.get());
        k.set_pipeline_state(list, inflight.pso.get());
        k.set_uav(list, 2, k.gpu_address(work.differs.buffer.get()));
        k.set_uav(list, 3, k.gpu_address(inflight.table.buffer.get()));
        k.set_uav(list, 4, k.gpu_address(inflight.fetched.buffer.get()));
        bool every = true;
        for (const CardRange& r : plan.ranges) {
          if (!r.compared) continue;
          const auto sides = r.shadow->card_sides();
          if (!sides || !sides->before) {
            every = false;
            continue;
          }
          const u32 groups = std::clamp(r.span.pieces, u32{1}, u32{65535});
          const u32 constants[8] = {r.span.first,  r.span.skew,        static_cast<u32>(sides->size),
                                    r.span.pieces, r.at * 4,           inflight.landed,
                                    inflight.fetched.size, groups};
          k.set_constants(list, 0, 8, constants, 0);
          k.set_srv(list, 1, k.gpu_address(buffer_of(*r.shadow)));
          k.dispatch(list, groups, 1, 1);
        }
        plan.inflight = every;
        plan.inflight_landed = inflight.landed;
      }
      k.layer_close(list);
      if (auto closed = k.close(list); !closed) return std::unexpected(closed.error());
      return k.cast_list(list);
    }();
    if (!recorded) {
      k.fail(std::format("the compare of host copies in the card's memory could not be recorded ({})",
                         error_text(recorded.error())));
      return std::nullopt;
    }
    plan.check = Held<ID3D12CommandList>(*recorded);
    plan.lists.emplace_back(true, std::move(*check));
  }
  work.out += 1;
  return plan;
}

bool card_results_low() {
  CardWorkSlot& slot = card_work();
  const std::lock_guard lock(slot.mu);
  return slot.work && u64{slot.work->taken} * 8 > slot.work->differs.size;
}

void card_done(CardPlan plan) {
  CardWorkSlot& slot = card_work();
  const std::lock_guard lock(slot.mu);
  if (!slot.work) return;
  CardWork& work = *slot.work;
  for (auto& [check, list] : plan.lists) {
    if (check) {
      work.check.push_back(std::move(list));
    } else {
      work.sync.push_back(std::move(list));
    }
  }
  work.out = work.out > 0 ? work.out - 1 : 0;
  // With the relay other plans may be on the card, their results not read yet: the area starts again only when none
  // is out.
  if (!late() || work.out == 0) work.taken = 0;
}

}  // namespace larp::gpu::host
