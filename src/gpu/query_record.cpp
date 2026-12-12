// The title's occlusion queries on host lists (query.rs 183-614; gpu-host-g3). See query_record.h.
#include "larp/gpu/query_record.h"

#include <algorithm>
#include <utility>

namespace larp::gpu::query {

namespace {

RecordCalls g_calls = real_record_calls();

const RecordCalls& c() noexcept { return g_calls; }

constexpr auto RX = std::memory_order_relaxed;

u8* answer_at(const Answers& answers, u32 index) { return reinterpret_cast<u8*>(answers.answer(index)); }

queue::Written own(u64 value) { return queue::Written{queue::Written::Kind::Own, value}; }
queue::Written add(uptr from) { return queue::Written{queue::Written::Kind::Add, static_cast<u64>(from)}; }

void hold_in(Queries& q, const std::shared_ptr<Answers>& answers) {
  for (const std::shared_ptr<Answers>& a : q.held) {
    if (a.get() == answers.get()) return;
  }
  q.held.push_back(answers);
}

// The steps that give query `o` its count on this list, done when the list has run: from zero if it was begun
// here, then each segment's count added.
void flush(const Queries& q, const HostList* list, Open& o) {
  u8* const at = answer_at(*o.answers, o.index);
  if (std::exchange(o.fresh, false)) c().defer_write(list, at, own(0), 8);
  for (const u32 slot : o.slots) {
    const Chunk& chunk = q.chunks[slot / kChunk];
    const uptr from = reinterpret_cast<uptr>(chunk.data + slot % kChunk);
    c().defer_write(list, at, add(from), 8);
  }
  o.slots.clear();
}

// Ends the open segment, if any: its count goes to every open query.
void end_segment(Queries& q, const HostList* list) {
  if (!q.segment) return;
  const u32 slot = *q.segment;
  q.segment.reset();
  const Chunk& chunk = q.chunks[slot / kChunk];
  c().end_query(list, chunk.heap.get(), slot % kChunk);
  for (Open& o : q.open) {
    o.segments += 1;
    o.slots.push_back(slot);
  }
}

// Begins a segment for the open queries, if there are any.
void begin_segment(Queries& q, const HostList* list) {
  if (q.open.empty()) return;
  const u32 slot = q.used;
  if (slot / kChunk >= q.chunks.size()) {
    std::optional<Chunk> made = c().make_chunk();
    if (!made) {
      for (Open& o : q.open) o.lost = true;
      return;
    }
    q.chunks.push_back(std::move(*made));
  }
  q.used += 1;
  const Chunk& chunk = q.chunks[slot / kChunk];
  c().begin_query(list, chunk.heap.get(), slot % kChunk);
  q.segment = slot;
}

// Query `o`, no longer open on `list`, is answered: the old answer if the host could not count it.
void finish(const HostList* list, const Open& o) {
  if (o.lost || (o.draws > 0 && o.recorded == 0)) c().defer_write(list, answer_at(*o.answers, o.index), own(kOld), 8);
}

}  // namespace

void set_record_calls(const RecordCalls& calls) noexcept { g_calls = calls; }
const RecordCalls& record_calls() noexcept { return g_calls; }

void OnList::hold(std::shared_ptr<Answers> answers) const {
  const std::lock_guard lock(mu);
  hold_in(state, answers);
}

void begin(const HostList* list, This heap, u32 kind, u32 index) {
  if (kind != kOcclusion) return;
  const std::shared_ptr<Answers> answers = c().occlusion(heap, index);
  if (!answers) return;
  const OnList& on = c().on_list(list);
  const std::lock_guard lock(on.mu);
  Queries& q = on.state;
  on.touched.store(true, RX);
  hold_in(q, answers);
  end_segment(q, list);
  // Begun again while open: what it counted so far is not its answer.
  const auto again = std::find_if(q.open.begin(), q.open.end(), [&](const Open& o) {
    return o.answers.get() == answers.get() && o.index == index;
  });
  if (again != q.open.end()) q.open.erase(again);
  if (q.open.size() >= kOpenMost) {
    c().defer_write(list, answer_at(*answers, index), own(kOld), 8);
    begin_segment(q, list);
    return;
  }
  Open o;
  o.answers = answers;
  o.index = index;
  q.open.push_back(std::move(o));
  begin_segment(q, list);
  on.open_now.store(true, RX);
}

void end(const HostList* list, This heap, u32 kind, u32 index) {
  if (kind != kOcclusion) return;
  const std::shared_ptr<Answers> answers = c().occlusion(heap, index);
  if (!answers) return;
  const OnList& on = c().on_list(list);
  const std::lock_guard lock(on.mu);
  Queries& q = on.state;
  on.touched.store(true, RX);
  hold_in(q, answers);
  const auto at = std::find_if(q.open.begin(), q.open.end(), [&](const Open& o) {
    return o.answers.get() == answers.get() && o.index == index;
  });
  if (at == q.open.end()) {
    // Begun on another list, or not at all: not counted here.
    c().defer_write(list, answer_at(*answers, index), own(kOld), 8);
  } else {
    const usize i = static_cast<usize>(at - q.open.begin());
    end_segment(q, list);
    Open o = std::move(q.open[i]);
    q.open.erase(q.open.begin() + static_cast<std::ptrdiff_t>(i));
    flush(q, list, o);
    finish(list, o);
    begin_segment(q, list);
  }
  on.open_now.store(!q.open.empty(), RX);
}

void drawn(const HostList* list, bool ran) {
  const OnList& on = c().on_list(list);
  if (!on.open()) return;
  const std::lock_guard lock(on.mu);
  for (Open& o : on.state.open) {
    o.draws += 1;
    o.recorded += ran ? 1 : 0;
  }
}

void outside(const HostList* list, const std::function<void()>& work) {
  const OnList& on = c().on_list(list);
  if (!on.open()) {
    work();
    return;
  }
  {
    const std::lock_guard lock(on.mu);
    end_segment(on.state, list);
  }
  work();
  const std::lock_guard lock(on.mu);
  begin_segment(on.state, list);
}

std::vector<Open> hand_over(const HostList* list) {
  const OnList& on = c().on_list(list);
  const std::lock_guard lock(on.mu);
  Queries& q = on.state;
  end_segment(q, list);
  on.open_now.store(false, RX);
  std::vector<Open> open = std::exchange(q.open, {});
  for (Open& o : open) {
    flush(q, list, o);
    o.cut = true;
  }
  return open;
}

void take_over(const HostList* list, std::vector<Open> open) {
  if (open.empty()) return;
  const OnList& on = c().on_list(list);
  const std::lock_guard lock(on.mu);
  Queries& q = on.state;
  for (const Open& o : open) hold_in(q, o.answers);
  q.open = std::move(open);
  begin_segment(q, list);
  on.touched.store(true, RX);
  on.open_now.store(true, RX);
}

void close(const HostList* list) {
  const OnList& on = c().on_list(list);
  const std::lock_guard lock(on.mu);
  Queries& q = on.state;
  if (q.used == 0 && q.open.empty()) return;
  end_segment(q, list);
  on.open_now.store(false, RX);
  // The open records go, the vector's allocation kept.
  for (const Open& o : q.open) c().defer_write(list, answer_at(*o.answers, o.index), own(kOld), 8);
  q.open.clear();
  const u32 used = q.used;
  for (usize i = 0; i < q.chunks.size(); ++i) {
    const u32 from = static_cast<u32>(i) * kChunk;
    if (from >= used) break;
    c().resolve(list, q.chunks[i].heap.get(), std::min(used - from, kChunk), q.chunks[i].back.get());
  }
}

void reset(const HostList* list) {
  const OnList& on = c().on_list(list);
  const std::lock_guard lock(on.mu);
  Queries& q = on.state;
  q.used = 0;
  q.segment.reset();
  q.open.clear();
  q.held.clear();
  on.touched.store(false, RX);
  on.open_now.store(false, RX);
}

}  // namespace larp::gpu::query
