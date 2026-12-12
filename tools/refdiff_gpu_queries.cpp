// refdiff gpu-queries (gpu-host-g3): query.rs's recording half against the Rust (larp-gpu query.rs 183-368,
// 420-614, 617-682 verbatim over stand-ins, scratch/gpu-host rd/mk_queries.py). Seed 0x4057_0603. Every call
// outside the file is a stand-in that says what is asked of it: the lists' query commands, their deferred writes
// (an answer of a title heap, a slot of a chunk), the chunks of host slots (a mask of failures per case), the title
// heaps (three, the third sometimes not occlusion; 0 and 4 not ours). Sessions of 6 cases on 3 host lists; each case
// a run of begins, ends, draws, the layer's own work, hand-overs, closes, resets and holds, now and then a long run
// (a second chunk) or 70 nested begins (the open set full), then each list's state.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "larp/gpu/query_record.h"

namespace qr = larp::gpu::query;
using larp::u32;
using larp::u64;
using larp::u8;
using larp::uptr;
using larp::usize;

namespace {

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

std::string g_out;
void say(const std::string& s) {
  g_out += "  ";
  g_out += s;
  g_out += '\n';
}

struct FakeHeap {
  u32 id;
  std::shared_ptr<qr::Answers> answers;
  bool occlusion;
};
struct FakeList {
  u32 id;
  qr::OnList q;
};
struct FakeQueryHeap {
  u32 id;
};
struct FakeBack {
  u32 id;
};

std::vector<std::unique_ptr<FakeHeap>> g_heaps;
std::vector<std::unique_ptr<FakeHeap>> g_old_heaps;
u64 g_chunk_fail = 0;
u32 g_chunk_n = 0;
u32 g_next_chunk = 1;
std::vector<std::pair<u32, uptr>> g_chunks;
std::vector<std::unique_ptr<u64[]>> g_chunk_data;

const FakeList* fl(const qr::HostList* l) { return reinterpret_cast<const FakeList*>(l); }
const qr::HostList* as_list(const FakeList& l) { return reinterpret_cast<const qr::HostList*>(&l); }
qr::This as_heap(usize h) { return reinterpret_cast<qr::This>(h); }

std::string target(uptr at) {
  for (const std::unique_ptr<FakeHeap>& h : g_heaps) {
    const uptr first = h->answers->answer(0);
    if (at >= first && at < first + 16 * usize{h->answers->count()}) {
      return std::format("A{}.{}", h->answers == nullptr ? 0 : h->id, (at - first) / 16);
    }
  }
  return "?";
}

std::string source(uptr from) {
  for (const auto& [id, data] : g_chunks) {
    if (from >= data && from < data + 8 * usize{qr::kChunk}) return std::format("C{}.{}", id, (from - data) / 8);
  }
  return "?";
}

qr::RecordCalls stand_calls() {
  qr::RecordCalls c;
  c.on_list = [](const qr::HostList* l) -> const qr::OnList& { return fl(l)->q; };
  c.make_chunk = []() -> std::optional<qr::Chunk> {
    const u32 k = g_chunk_n++;
    if (((g_chunk_fail >> (k & 63)) & 1) != 0) {
      say("chunk none");
      return std::nullopt;
    }
    const u32 id = g_next_chunk++;
    g_chunk_data.push_back(std::make_unique<u64[]>(qr::kChunk));
    const u64* data = g_chunk_data.back().get();
    g_chunks.emplace_back(id, reinterpret_cast<uptr>(data));
    say(std::format("chunk C{}", id));
    qr::Chunk ch;
    ch.heap = std::shared_ptr<void>(new FakeQueryHeap{id}, [](void* p) {
      auto* q = static_cast<FakeQueryHeap*>(p);
      say(std::format("free Q{}", q->id));
      delete q;
    });
    ch.back = std::shared_ptr<void>(new FakeBack{id}, [](void* p) { delete static_cast<FakeBack*>(p); });
    ch.data = data;
    return ch;
  };
  c.begin_query = [](const qr::HostList* l, void* heap, u32 slot) {
    say(std::format("begin L{} Q{} 0 {}", fl(l)->id, static_cast<FakeQueryHeap*>(heap)->id, slot));
  };
  c.end_query = [](const qr::HostList* l, void* heap, u32 slot) {
    say(std::format("end L{} Q{} 0 {}", fl(l)->id, static_cast<FakeQueryHeap*>(heap)->id, slot));
  };
  c.resolve = [](const qr::HostList* l, void* heap, u32 n, void* back) {
    say(std::format("resolve L{} Q{} 0 0 {} R{} 0", fl(l)->id, static_cast<FakeQueryHeap*>(heap)->id, n,
                    static_cast<FakeBack*>(back)->id));
  };
  c.defer_write = [](const qr::HostList* l, u8* dst, larp::gpu::queue::Written what, usize bytes) {
    const std::string w = what.kind == larp::gpu::queue::Written::Kind::Own
                              ? std::format("own {:x}", what.value)
                              : std::format("add {}", source(static_cast<uptr>(what.value)));
    say(std::format("w L{} {} {} {}", fl(l)->id, target(reinterpret_cast<uptr>(dst)), w, bytes));
  };
  c.occlusion = [](qr::This heap, u32 index) -> std::shared_ptr<qr::Answers> {
    const usize h = reinterpret_cast<usize>(heap);
    if (h < 1 || h > g_heaps.size() || !g_heaps[h - 1]->occlusion) return nullptr;
    if (index >= g_heaps[h - 1]->answers->count()) return nullptr;
    return g_heaps[h - 1]->answers;
  };
  return c;
}

std::string dump_list(const FakeList& l) {
  const qr::OnList& on = l.q;
  const qr::Queries& q = on.state;
  std::string t = std::format("  L{} u{} s{} o{} t{} w{} c{} h", l.id, q.used,
                              q.segment ? std::to_string(*q.segment) : std::string("-"), on.open() ? 1 : 0,
                              on.touched.load() ? 1 : 0, on.has_work() ? 1 : 0, q.chunks.size());
  const auto id_of = [](const qr::Answers* a) {
    for (const std::unique_ptr<FakeHeap>& h : g_heaps) {
      if (h->answers.get() == a) return h->id;
    }
    return u32{99};
  };
  for (const std::shared_ptr<qr::Answers>& a : q.held) t += std::format(",{}", id_of(a.get()));
  for (const qr::Open& o : q.open) {
    t += std::format(" [A{}.{} d{} r{} s", id_of(o.answers.get()), o.index, o.draws, o.recorded);
    for (const u32 s : o.slots) t += std::format(",{}", s);
    t += std::format(" f{} g{} c{} l{}]", o.fresh ? 1 : 0, o.segments, o.cut ? 1 : 0, o.lost ? 1 : 0);
  }
  return t;
}

struct Pick {
  usize heap;
  u32 kind;
  u32 index;
};

Pick pick_heap(Mix& m) {
  Pick p{};
  p.heap = m.below(5);
  p.kind = m.below(10) == 0 ? 1 + m.below(5) : qr::kOcclusion;
  const u32 count = p.heap >= 1 && p.heap <= g_heaps.size() ? g_heaps[p.heap - 1]->answers->count() : 4;
  p.index = m.below(count + 2);
  return p;
}

// The lists let go in order, each one's chunks in order (the Rust's drop order).
void drop_lists(std::vector<std::unique_ptr<FakeList>>& lists) {
  for (std::unique_ptr<FakeList>& l : lists) {
    for (qr::Chunk& ch : l->q.state.chunks) {
      ch.heap.reset();
      ch.back.reset();
    }
  }
  lists.clear();
}

void reset_session(std::vector<std::unique_ptr<FakeList>>& lists, Mix& m) {
  say("session");
  drop_lists(lists);
  g_chunks.clear();
  g_next_chunk = 1;
  for (std::unique_ptr<FakeHeap>& h : g_heaps) g_old_heaps.push_back(std::move(h));
  g_heaps.clear();
  const std::array<u32, 3> sizes{8, 80, 3};
  for (u32 i = 0; i < 3; ++i) {
    auto h = std::make_unique<FakeHeap>();
    h->id = i;
    h->answers = std::make_shared<qr::Answers>(sizes[i]);
    h->occlusion = i != 2 || m.below(2) == 0;
    g_heaps.push_back(std::move(h));
  }
  for (u32 i = 0; i < 3; ++i) {
    auto l = std::make_unique<FakeList>();
    l->id = i;
    lists.push_back(std::move(l));
  }
}

void one_case(std::vector<std::unique_ptr<FakeList>>& lists, Mix& m, u64 c) {
  if (c % 6 == 0) reset_session(lists, m);
  g_chunk_n = 0;
  if (m.below(8) == 0) {
    const u64 a = m.next();
    g_chunk_fail = a & m.next();
  } else {
    g_chunk_fail = 0;
  }
  say(std::format("{}:", c));
  const u32 ops = 5 + m.below(26);
  for (u32 i = 0; i < ops; ++i) {
    const usize l = m.below(3);
    const u32 op = m.below(100);
    const qr::HostList* list = as_list(*lists[l]);
    if (op <= 29) {
      const Pick p = pick_heap(m);
      say(std::format("op begin L{} H{} {} {}", l, p.heap, p.kind, p.index));
      qr::begin(list, as_heap(p.heap), p.kind, p.index);
    } else if (op <= 54) {
      const Pick p = pick_heap(m);
      say(std::format("op end L{} H{} {} {}", l, p.heap, p.kind, p.index));
      qr::end(list, as_heap(p.heap), p.kind, p.index);
    } else if (op <= 69) {
      const bool ran = m.below(4) != 0;
      say(std::format("op drawn L{} {}", l, ran ? 1 : 0));
      qr::drawn(list, ran);
    } else if (op <= 74) {
      say(std::format("op outside L{}", l));
      qr::outside(list, [] { say("work"); });
    } else if (op <= 82) {
      say(std::format("op hand_over L{}", l));
      std::vector<qr::Open> open = qr::hand_over(list);
      say(std::format("handed {}", open.size()));
      if (m.below(10) < 7) {
        const usize to = (l + 1 + m.below(2)) % 3;
        say(std::format("op take_over L{}", to));
        qr::take_over(as_list(*lists[to]), std::move(open));
      }
    } else if (op <= 89) {
      say(std::format("op close L{}", l));
      qr::close(list);
    } else if (op <= 95) {
      say(std::format("op reset L{}", l));
      qr::reset(list);
    } else {
      const usize h = m.below(3);
      say(std::format("op hold L{} A{}", l, h));
      lists[l]->q.hold(g_heaps[h]->answers);
    }
  }
  if (m.below(40) == 0) {
    const usize l = m.below(3);
    const u32 n = 300 + m.below(400);
    say(std::format("op run L{} {}", l, n));
    const qr::HostList* list = as_list(*lists[l]);
    for (u32 i = 0; i < n; ++i) {
      if (i % 2 == 0) {
        qr::begin(list, as_heap(2), qr::kOcclusion, i / 2 % 80);
      } else {
        qr::drawn(list, true);
        qr::end(list, as_heap(2), qr::kOcclusion, i / 2 % 80);
      }
    }
  }
  if (m.below(40) == 0) {
    const usize l = m.below(3);
    say(std::format("op nest L{}", l));
    for (u32 i = 0; i < 70; ++i) qr::begin(as_list(*lists[l]), as_heap(2), qr::kOcclusion, i);
  }
  for (const std::unique_ptr<FakeList>& l : lists) say(dump_list(*l));
}

int cases(u64 n) {
  const qr::RecordCalls saved = qr::record_calls();
  qr::set_record_calls(stand_calls());
  Mix m{0x4057'0603ull};
  std::vector<std::unique_ptr<FakeList>> lists;
  for (u64 c = 0; c < n; ++c) {
    one_case(lists, m, c);
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  drop_lists(lists);
  std::fwrite(g_out.data(), 1, g_out.size(), stdout);
  g_out.clear();
  g_heaps.clear();
  g_old_heaps.clear();
  g_chunks.clear();
  g_chunk_data.clear();
  qr::set_record_calls(saved);
  return 0;
}

}  // namespace

int gpu_queries_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-queries") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
