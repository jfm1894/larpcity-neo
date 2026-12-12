// refdiff gpu-host-relay (gpu-host-16a): host.rs's make_card_work, make_card_inflight, card_before, card_results_low
// and card_done (host_relay.cpp) against the Rust's lines verbatim on stand-ins (seed 0x4057_016a). Per case: late in
// three of four; the card work made (in one of eight with faults: D3DCompile giving code, no code, an error with or
// without its error blob, and one or two of the fallible calls failing), or none; the result area's taken dwords and
// the inflight landed mark drawn; then up to five calls of card_before (1-4 copies, some in the card's memory with or
// without their hashes from before; declared ranges, changed ranges, copies between copies, compute flights with or
// without touches naming the copies, the order's answer, flown or not, one or two of the fallible calls failing),
// card_results_low and card_done of a plan made before. Every stand-in says what it is asked; the work, the plan and
// the counters are said after each call. Never two draws in one expression.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_relay.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "larp/gpu/host_batch.h"
#include "larp/gpu/host_pure.h"
#include "larp/gpu/hostmem.h"

using namespace larp;
namespace gp = larp::gpu;
namespace ho = larp::gpu::host;
namespace sh = larp::gpu::shadow;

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

std::string g_said;
bool g_late = true;
usize g_next = 16;
u32 g_ask = 0;
u64 g_mask = 0;
u32 g_code = 0x8007'0057;
std::vector<u32> g_compile;
std::string g_errors;
struct FlightsAnswer {
  std::vector<std::pair<u64, std::unique_ptr<ho::Touch>>> list;
  u64 waited = 0;
};
std::optional<FlightsAnswer> g_flights;
bool g_order = false;
bool g_failed = false;
std::vector<std::pair<sh::ShadowRef, std::vector<sh::Range>>> g_dirty;
std::deque<std::array<u32, 4>> g_mappings;

void say(const std::string& line) {
  g_said += line;
  g_said += '\n';
}
std::string take_out() { return std::exchange(g_said, {}); }
usize new_id() { return g_next++; }
bool bad() {
  const u32 k = g_ask++;
  return k < 64 && ((g_mask >> k) & 1) == 1;
}
gp::host::WinError err() { return ho::error_from_hresult(static_cast<i32>(g_code)); }
const char* ok_or(bool failed) { return failed ? "fails" : "ok"; }
usize id(const void* p) { return reinterpret_cast<usize>(p); }
template <class T>
T* obj(usize v) {
  return reinterpret_cast<T*>(v);
}
u32 fnv32(const u8* p, usize n) {
  u32 h = 0x811c'9dc5u;
  for (usize i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 0x0100'0193u;
  }
  return h;
}
const char* pool_name(gp::hostmem::Pool pool) { return pool == gp::hostmem::Pool::ReadBack ? "ReadBack" : "Copies"; }

ho::RelayCalls stand_calls() {
  ho::RelayCalls k;
  k.own_pair = [](ho::Host&) -> std::optional<ho::Prelude> {
    if (bad()) {
      say("own_pair none");
      return std::nullopt;
    }
    const usize a = new_id();
    const usize l = new_id();
    say(std::format("own_pair a{} l{}", a, l));
    return ho::Prelude{ho::Held<ID3D12CommandAllocator>(obj<ID3D12CommandAllocator>(a)),
                       ho::Held<ID3D12GraphicsCommandList>(obj<ID3D12GraphicsCommandList>(l))};
  };
  k.card_sent = [](ho::Host&, usize queue) { say(std::format("card_sent {}", queue)); };
  k.behind_copies = [](ho::Host&, usize queue) { say(std::format("behind_copies {}", queue)); };
  k.flights = [](ho::Host&, usize of, u64 floor,
                 const std::function<void(std::span<const ho::FlightAt>, u64)>& f) -> bool {
    if (!g_flights) {
      say(std::format("flights {} {} none", of, floor));
      return false;
    }
    say(std::format("flights {} {} n{} w{}", of, floor, g_flights->list.size(), g_flights->waited));
    std::vector<ho::FlightAt> at;
    for (const auto& [fence, touch] : g_flights->list) at.push_back(ho::FlightAt{fence, touch.get()});
    f(at, g_flights->waited);
    return true;
  };
  k.order = [](ho::Host&, usize queue, u64 value, usize why) {
    say(std::format("order {} {} {} {}", queue, value, why, g_order ? 1 : 0));
    return g_order;
  };
  k.shared_buffer = [](ho::Host&, gp::hostmem::Pool pool, u64 size) -> std::optional<ho::MappedBuffer> {
    if (bad()) {
      say(std::format("shared_buffer {} {} none", pool_name(pool), size));
      return std::nullopt;
    }
    const usize b = new_id();
    say(std::format("shared_buffer {} {} r{}", pool_name(pool), size, b));
    // Only the first dword is written (make_card_inflight's counter).
    std::array<u32, 4>& mapping = g_mappings.emplace_back();
    mapping.fill(0xaaaa'aaaau);
    return ho::MappedBuffer{obj<ID3D12Resource>(b), reinterpret_cast<u8*>(mapping.data())};
  };
  k.uav_buffer = [](ho::Host&, gp::hostmem::Pool pool, u64 size) -> ID3D12Resource* {
    if (bad()) {
      say(std::format("uav_buffer {} {} none", pool_name(pool), size));
      return nullptr;
    }
    const usize b = new_id();
    say(std::format("uav_buffer {} {} r{}", pool_name(pool), size, b));
    return obj<ID3D12Resource>(b);
  };
  k.name = [](ID3D12Resource* object, std::string_view text) { say(std::format("name r{} {}", id(object), text)); };
  k.compare_root = [](ID3D12Device* device) -> std::expected<ID3D12RootSignature*, ho::WinError> {
    const bool failed = bad();
    const usize r = failed ? 0 : new_id();
    say(std::format("root compare d{} {} r{}", id(device), ok_or(failed), r));
    if (failed) return std::unexpected(err());
    return obj<ID3D12RootSignature>(r);
  };
  k.fetch_root = [](ID3D12Device* device) -> std::expected<ID3D12RootSignature*, ho::WinError> {
    const bool failed = bad();
    const usize r = failed ? 0 : new_id();
    say(std::format("root fetch d{} {} r{}", id(device), ok_or(failed), r));
    if (failed) return std::unexpected(err());
    return obj<ID3D12RootSignature>(r);
  };
  k.card_dirty = [](u64 sent_as) {
    auto out = std::exchange(g_dirty, {});
    say(std::format("card_dirty {} n{}", sent_as, out.size()));
    return out;
  };
  k.layer = [](ID3D12GraphicsCommandList* list, bool ahead, const char* name) {
    say(std::format("layer l{} {} {}", id(list), ahead ? 1 : 0, name));
  };
  k.layer_close = [](ID3D12GraphicsCommandList* list) { say(std::format("layer_close l{}", id(list))); };
  k.fail = [](std::string what) {
    say(std::format("fail {}", what));
    g_failed = true;
  };
  k.warn = [](std::string_view text) { say(std::format("W {}", text)); };
  k.debug = [](std::string_view text) { say(std::format("D {}", text)); };
  k.compile = [](std::string_view source, const char* name, const char* entry, const char* target,
                 bool errors) -> ho::Compiled {
    u32 answer = 0;
    if (!g_compile.empty()) {
      answer = g_compile.front();
      g_compile.erase(g_compile.begin());
    }
    say(std::format("compile {} n{} h{:08x} {} {} {} {} e{} a{}", name, source.size(),
                    fnv32(reinterpret_cast<const u8*>(source.data()), source.size()), entry, target, 0, 0,
                    errors ? 1 : 0, answer));
    ho::Compiled out;
    switch (answer) {
      case 0: {
        const usize n = source.size() % 13 + 3;
        std::vector<u8> code(n);
        for (usize i = 0; i < n; ++i) code[i] = static_cast<u8>(i * 31 + source.size());
        out.code = std::move(code);
        break;
      }
      case 1: break;
      case 2:
        if (errors) out.errors = g_errors;
        out.error = err();
        break;
      default: out.error = err(); break;
    }
    return out;
  };
  k.create_compute_pso = [](ID3D12Device* device, ID3D12RootSignature* root,
                            std::span<const u8> code) -> std::expected<ID3D12PipelineState*, ho::WinError> {
    const bool failed = bad();
    const usize p = failed ? 0 : new_id();
    say(std::format("pso d{} r{} n{} h{:08x} m0 f0 {} p{}", id(device), id(root), code.size(),
                    fnv32(code.data(), code.size()), ok_or(failed), p));
    if (failed) return std::unexpected(err());
    return obj<ID3D12PipelineState>(p);
  };
  k.allocator_reset = [](ID3D12CommandAllocator* a) -> std::expected<void, ho::WinError> {
    const bool failed = bad();
    say(std::format("a{} Reset {}", id(a), ok_or(failed)));
    if (failed) return std::unexpected(err());
    return {};
  };
  k.list_reset = [](ID3D12GraphicsCommandList* l, ID3D12CommandAllocator* a) -> std::expected<void, ho::WinError> {
    const bool failed = bad();
    say(std::format("l{} Reset a{} p0 {}", id(l), id(a), ok_or(failed)));
    if (failed) return std::unexpected(err());
    return {};
  };
  k.close = [](ID3D12GraphicsCommandList* l) -> std::expected<void, ho::WinError> {
    const bool failed = bad();
    say(std::format("l{} Close {}", id(l), ok_or(failed)));
    if (failed) return std::unexpected(err());
    return {};
  };
  k.cast_list = [](ID3D12GraphicsCommandList* l) -> std::expected<ID3D12CommandList*, ho::WinError> {
    const bool failed = bad();
    say(std::format("l{} cast {}", id(l), ok_or(failed)));
    if (failed) return std::unexpected(err());
    return obj<ID3D12CommandList>(id(l));
  };
  k.copy_buffer_region = [](ID3D12GraphicsCommandList* l, ID3D12Resource* to, u64 to_at, ID3D12Resource* from,
                            u64 from_at, u64 bytes) {
    say(std::format("l{} copy r{} {} r{} {} {}", id(l), id(to), to_at, id(from), from_at, bytes));
  };
  k.transitions = [](ID3D12GraphicsCommandList* l, std::span<const ho::Transition> barriers) {
    std::string line = std::format("l{} barrier", id(l));
    for (const ho::Transition& t : barriers) {
      line += std::format(" t0 r{} {:#x}>{:#x} s0xffffffff", id(t.resource), t.before, t.after);
    }
    say(line);
  };
  k.uav_barrier = [](ID3D12GraphicsCommandList* l) { say(std::format("l{} barrier u2.0 r0", id(l))); };
  k.set_root_signature = [](ID3D12GraphicsCommandList* l, ID3D12RootSignature* r) {
    say(std::format("l{} root r{}", id(l), id(r)));
  };
  k.set_pipeline_state = [](ID3D12GraphicsCommandList* l, ID3D12PipelineState* p) {
    say(std::format("l{} pso p{}", id(l), id(p)));
  };
  k.set_srv = [](ID3D12GraphicsCommandList* l, u32 index, u64 address) {
    say(std::format("l{} srv {} {:#x}", id(l), index, address));
  };
  k.set_uav = [](ID3D12GraphicsCommandList* l, u32 index, u64 address) {
    say(std::format("l{} uav {} {:#x}", id(l), index, address));
  };
  k.set_constants = [](ID3D12GraphicsCommandList* l, u32 index, u32 count, const u32* data, u32 offset) {
    std::string line = std::format("l{} constants {} {}:", id(l), index, offset);
    for (u32 i = 0; i < count; ++i) line += std::format(" {:#x}", data[i]);
    say(line);
  };
  k.dispatch = [](ID3D12GraphicsCommandList* l, u32 x, u32 y, u32 z) {
    say(std::format("l{} dispatch {} {} {}", id(l), x, y, z));
  };
  k.execute = [](void* queue, ID3D12CommandList* list) { say(std::format("q{} execute c{}", id(queue), id(list))); };
  k.gpu_address = [](ID3D12Resource* r) -> u64 { return static_cast<u64>(id(r)) << 20; };
  return k;
}

u64 mask(Mix& m, u32 asks) {
  switch (m.below(4)) {
    case 0: {
      const u32 a = m.below(asks);
      return u64{1} << a;
    }
    case 1: {
      const u32 a = m.below(asks);
      const u32 b = m.below(asks);
      return (u64{1} << a) | (u64{1} << b);
    }
    default: return 0;
  }
}

u32 code(Mix& m) {
  switch (m.below(3)) {
    case 0: return 0x8007'0057u;
    case 1: return 0x887a'0005u;
    default: return 0x8000'4005u;
  }
}

std::string error(const ho::WinError& e) {
  return std::format("{:#x} {}", static_cast<u32>(e.code()), ho::error_text(e));
}

std::string ids(const std::vector<ho::Prelude>& lists) {
  std::string out;
  for (const auto& [a, l] : lists) out += std::format(" a{}/l{}", id(a.get()), id(l.get()));
  return out;
}

std::string say_work() {
  ho::CardWorkSlot& slot = ho::card_work();
  const std::lock_guard lock(slot.mu);
  if (!slot.work) return "work none";
  const ho::CardWork& w = *slot.work;
  std::string out = std::format(
      "work sync[{}] check[{}] fetch a{}/l{} r{} p{} differs r{} {} fetched {} taken {} out {}", ids(w.sync),
      ids(w.check), id(w.fetch.first.get()), id(w.fetch.second.get()), id(w.root.get()), id(w.pso.get()),
      id(w.differs.buffer.get()), w.differs.size, w.fetched ? 1 : 0, w.taken, w.out);
  if (w.inflight) {
    const ho::CardInflight& i = *w.inflight;
    const u32 counter = *reinterpret_cast<const u32*>(i.table.mapping);
    out += std::format(" inflight r{} p{} table r{} {} c{:#x} fetched r{} {} landed {:#x} brought {}", id(i.root.get()),
                       id(i.pso.get()), id(i.table.buffer.get()), i.table.size, counter, id(i.fetched.buffer.get()),
                       i.fetched.size, i.landed, i.brought.size());
  } else {
    out += " inflight none";
  }
  return out;
}

std::string say_plan(const ho::CardPlan& p) {
  std::string out = std::format("plan sent {} inflight {} landed {:#x} check", p.sent_as, p.inflight ? 1 : 0,
                                p.inflight_landed);
  if (p.check.get() != nullptr) {
    out += std::format(" c{}", id(p.check.get()));
  } else {
    out += " -";
  }
  out += " ranges";
  for (const ho::CardRange& r : p.ranges) {
    out += std::format(" [c{} {:#x}-{:#x} {}-{} f{} n{} k{:#x} at{} {}]", r.shadow->id, r.declared.first,
                       r.declared.second, r.span.from, r.span.to, r.span.first, r.span.pieces, r.span.skew, r.at,
                       r.compared ? 1 : 0);
  }
  out += " synced";
  for (const auto& s : p.synced) out += std::format(" c{}", s->id);
  out += " lists";
  for (const auto& [check, pre] : p.lists) {
    out += std::format(" {}:a{}/l{}", check ? 1 : 0, id(pre.first.get()), id(pre.second.get()));
  }
  return out;
}

std::string say_counts(ho::Host& host) {
  auto& passes = ho::card_counters().card_passes;
  const u64 p0 = passes[0].exchange(0, std::memory_order_relaxed);
  const u64 p1 = passes[1].exchange(0, std::memory_order_relaxed);
  const u64 p2 = passes[2].exchange(0, std::memory_order_relaxed);
  const u64 s0 = sh::counters().card_stats[0].exchange(0, std::memory_order_relaxed);
  const u64 s1 = sh::counters().card_stats[1].exchange(0, std::memory_order_relaxed);
  const u64 b1 = sh::counters().card_bytes[1].exchange(0, std::memory_order_relaxed);
  const bool made = host.sends_made.exchange(false, std::memory_order_relaxed);
  u64 order = 0;
  {
    ho::QueueOrder& q = ho::queue_order();
    const std::lock_guard lock(q.mu);
    order = q.count;
  }
  return std::format("counts passes {} {} {} stats {} {} bytes {} made {} order {}", p0, p1, p2, s0, s1, b1,
                     made ? 1 : 0, order);
}

sh::HostRef ref(usize v) {
  return sh::HostRef(reinterpret_cast<void*>(v), [](void*) {});
}

std::vector<sh::ShadowRef> shadows(Mix& m) {
  std::vector<sh::ShadowRef> pool;
  const u32 n = m.below(4) + 1;
  for (usize i = 0; i < n; ++i) {
    const u64 base = u64{m.below(64)} * 0x10000;
    u64 skew = 0;
    switch (m.below(3)) {
      case 0: skew = 0; break;
      case 1: skew = u64{m.below(0x10000)} & ~u64{15}; break;
      default: skew = m.below(0x10000); break;
    }
    u64 len = 0;
    switch (m.below(4)) {
      case 0: len = u64{m.below(0x100)} + 1; break;
      case 1: len = u64{m.below(0x400000)} + 1; break;
      default: len = u64{m.below(0x60000)} + 1; break;
    }
    const bool carded = m.below(4) != 0;
    const bool has_before = m.below(3) == 0;
    auto s = std::make_shared<sh::Shadow>();
    s->id = i;
    s->buffer = ref(new_id());
    if (carded) {
      auto card = std::make_unique<sh::Card>();
      card->staging = ref(new_id());
      if (has_before) card->before = ref(new_id());
      card->size = len;
      s->card = std::move(card);
    }
    s->start = base + skew;
    s->len = len;
    pool.push_back(std::move(s));
  }
  return pool;
}

sh::ShadowRef pick(Mix& m, const std::vector<sh::ShadowRef>& pool) {
  const usize i = m.below(static_cast<u32>(pool.size()));
  return pool[i];
}

std::vector<ho::Declared> declared(Mix& m, const std::vector<sh::ShadowRef>& pool) {
  std::vector<ho::Declared> out;
  const u32 n = m.below(4);
  for (u32 j = 0; j < n; ++j) {
    sh::ShadowRef s = pick(m, pool);
    std::vector<sh::Range> ranges;
    const u32 rn = m.below(4);
    for (u32 r = 0; r < rn; ++r) {
      const u32 span = static_cast<u32>(s->len) + 0x200;
      const usize at = m.below(span);
      const usize sum = static_cast<usize>(s->start) + at;
      const usize address = sum > 0x100 ? sum - 0x100 : 0;
      usize len = 0;
      switch (m.below(4)) {
        case 0: len = 0; break;
        case 1: len = m.below(0x100); break;
        default: len = m.below(span); break;
      }
      ranges.emplace_back(address, address + len);
    }
    out.emplace_back(std::move(s), std::move(ranges));
  }
  return out;
}

std::vector<std::pair<sh::ShadowRef, std::vector<sh::Range>>> dirty(Mix& m, const std::vector<sh::ShadowRef>& pool) {
  std::vector<std::pair<sh::ShadowRef, std::vector<sh::Range>>> out;
  const u32 n = m.below(4);
  for (u32 j = 0; j < n; ++j) {
    sh::ShadowRef s = pick(m, pool);
    bool there = false;
    for (const auto& o : out) there = there || o.first == s;
    if (there) continue;
    std::vector<sh::Range> ranges;
    usize at = 0;
    const u32 rn = m.below(3) + 1;
    for (u32 r = 0; r < rn; ++r) {
      const usize gap = m.below(0x3000);
      const usize len = static_cast<usize>(m.below(0x30000)) + 1;
      const usize from = at + gap;
      ranges.emplace_back(from, from + len);
      at = from + len + 1;
    }
    out.emplace_back(std::move(s), std::move(ranges));
  }
  return out;
}

std::vector<ho::CardCopy> copies(Mix& m, const std::vector<sh::ShadowRef>& pool) {
  std::vector<ho::CardCopy> out;
  if (m.below(2) == 0) return out;
  const u32 n = m.below(3) + 1;
  for (u32 j = 0; j < n; ++j) {
    sh::ShadowRef src = pick(m, pool);
    sh::ShadowRef dst = pick(m, pool);
    const u64 from = m.below(0x10000);
    const u64 to = m.below(0x10000);
    const u64 len = u64{m.below(0x1000)} + 1;
    out.push_back(ho::CardCopy{std::move(src), from, std::move(dst), to, len});
  }
  return out;
}

ho::RangesOf ranges_of(Mix& m, const std::vector<sh::ShadowRef>& pool) {
  ho::RangesOf out;
  if (m.below(3) == 0) {
    const sh::ShadowRef s = pick(m, pool);
    out[reinterpret_cast<usize>(s.get())] = {{0, 1}};
  }
  return out;
}

std::unordered_set<usize> keys_of(Mix& m, const std::vector<sh::ShadowRef>& pool) {
  std::unordered_set<usize> out;
  if (m.below(4) == 0) {
    const sh::ShadowRef s = pick(m, pool);
    out.insert(reinterpret_cast<usize>(s.get()));
  }
  return out;
}

std::optional<FlightsAnswer> flights(Mix& m, const std::vector<sh::ShadowRef>& pool) {
  if (m.below(3) == 0) return std::nullopt;
  FlightsAnswer a;
  u64 fence = m.below(10);
  const u32 n = m.below(4);
  for (u32 j = 0; j < n; ++j) {
    fence += u64{m.below(3)} + 1;
    std::unique_ptr<ho::Touch> touch;
    if (m.below(5) != 0) {
      touch = std::make_unique<ho::Touch>();
      touch->held = keys_of(m, pool);
      touch->reads = ranges_of(m, pool);
      touch->writes = ranges_of(m, pool);
      touch->steps = ranges_of(m, pool);
      touch->card = keys_of(m, pool);
    }
    a.list.emplace_back(fence, std::move(touch));
  }
  a.waited = m.below(16);
  return a;
}

std::string make(Mix& m, ho::Host& host, bool faults) {
  if (faults) {
    g_mask = mask(m, 16);
    std::vector<u32> answers;
    for (int i = 0; i < 2; ++i) {
      u32 a = 0;
      switch (m.below(8)) {
        case 0: a = 1; break;
        case 1: a = 2; break;
        case 2: a = 3; break;
        default: a = 0; break;
      }
      answers.push_back(a);
    }
    g_compile = std::move(answers);
    std::string text;
    const u32 n = m.below(6);
    for (u32 i = 0; i < n; ++i) {
      u8 b = 0;
      switch (m.below(6)) {
        case 0: b = 0xff; break;
        case 1: b = '\n'; break;
        default: b = static_cast<u8>('a' + static_cast<u8>(m.below(26))); break;
      }
      text.push_back(static_cast<char>(b));
    }
    g_errors = std::move(text);
  } else {
    g_mask = 0;
    g_compile.clear();
  }
  g_ask = 0;
  auto made = ho::make_card_work(host);
  const std::string line = made ? std::string("make ok") : std::format("make err {}", error(made.error()));
  ho::CardWorkSlot& slot = ho::card_work();
  const std::lock_guard lock(slot.mu);
  if (made) {
    slot.work = std::move(*made);
  } else {
    slot.work.reset();
  }
  return line;
}

std::string one_case(Mix& m, ho::Host& host, u64 c) {
  g_next = 16;
  const bool late_on = m.below(4) != 0;
  g_late = late_on;
  g_code = code(m);
  const u32 kind = m.below(8);
  std::string out = std::format("c{}: k{} late {}\n", c, kind, late_on ? 1 : 0);
  const u64 order = m.below(5);
  {
    ho::QueueOrder& q = ho::queue_order();
    const std::lock_guard lock(q.mu);
    q.count = order;
  }
  if (kind == 1) {
    ho::CardWorkSlot& slot = ho::card_work();
    const std::lock_guard lock(slot.mu);
    slot.work.reset();
    out += "no work\n";
  } else {
    out += make(m, host, kind == 0);
    out += "\n";
  }
  out += take_out();
  {
    ho::CardWorkSlot& slot = ho::card_work();
    const std::lock_guard lock(slot.mu);
    if (slot.work) {
      switch (m.below(4)) {
        case 0: slot.work->taken = 262'140 + m.below(8); break;
        case 1: slot.work->taken = 131'068 + m.below(8); break;
        default: slot.work->taken = 0; break;
      }
      if (slot.work->inflight) slot.work->inflight->landed = static_cast<u32>(m.next());
    }
  }
  out += say_work();
  out += "\n";
  const std::vector<sh::ShadowRef> pool = shadows(m);
  std::vector<ho::CardPlan> plans;
  const u32 calls = kind == 0 ? m.below(3) : m.below(5) + 1;
  for (u32 i = 0; i < calls; ++i) {
    const u32 what = m.below(6);
    if (what == 0) {
      const bool low = ho::card_results_low();
      out += std::format("#{} low {}\n", i, low ? 1 : 0);
      continue;
    }
    if (what == 1 && !plans.empty()) {
      const usize at = m.below(static_cast<u32>(plans.size()));
      ho::CardPlan plan = std::move(plans[at]);
      plans.erase(plans.begin() + static_cast<std::ptrdiff_t>(at));
      ho::card_done(std::move(plan));
      out += std::format("#{} done {}\n", i, at);
      out += say_work();
      out += "\n";
      continue;
    }
    const std::vector<ho::Declared> back = declared(m, pool);
    g_dirty = dirty(m, pool);
    ho::late_plan().card_copies = copies(m, pool);
    g_flights = flights(m, pool);
    g_order = m.below(2) == 0;
    const bool flown = m.below(3) != 0;
    const u64 k = mask(m, 14);
    g_mask = k;
    g_ask = 0;
    std::string line = std::format("#{} before flown {} mask {:#x} back", i, flown ? 1 : 0, k);
    for (const auto& [s, r] : back) {
      line += std::format(" c{}:", s->id);
      for (const auto& [a, b] : r) line += std::format("{:#x}-{:#x},", a, b);
    }
    out += line;
    out += "\n";
    g_failed = false;
    std::optional<ho::CardPlan> made = ho::card_before(host, back, flown);
    out += take_out();
    // A fail said: the Rust unwinds out of card_before (card_before returned none).
    if (g_failed) {
      out += "failed\n";
    } else if (made) {
      out += say_plan(*made);
      out += "\n";
      plans.push_back(std::move(*made));
    } else {
      out += "plan none\n";
    }
    out += say_work();
    out += "\n";
    out += say_counts(host);
    out += "\n";
  }
  out += take_out();
  {
    ho::CardWorkSlot& slot = ho::card_work();
    const std::lock_guard lock(slot.mu);
    slot.work.reset();
  }
  plans.clear();
  g_mappings.clear();
  g_flights.reset();
  return out;
}

int cases(u64 n) {
  const ho::RelayCalls saved = ho::relay_calls();
  const ho::FlightCalls saved_flights = ho::flight_calls();
  const ho::PlanCalls saved_plan = ho::plan_calls();
  ho::set_relay_calls(stand_calls());
  ho::FlightCalls f;
  f.timing_on = [] { return !g_late; };
  ho::set_flight_calls(f);
  ho::PlanCalls p;
  p.release = [](void*) {};
  ho::set_plan_calls(p);
  ho::Host host;
  host.device = obj<ID3D12Device>(1);
  host.queues = {reinterpret_cast<void*>(usize{2}), reinterpret_cast<void*>(usize{3})};
  Mix m{0x4057'016aull};
  std::string out;
  for (u64 c = 0; c < n; ++c) out += one_case(m, host, c);
  // Not ours to let go: the stand-in objects are numbers.
  host.device = nullptr;
  host.queues = {};
  ho::set_relay_calls(saved);
  ho::set_flight_calls(saved_flights);
  ho::set_plan_calls(saved_plan);
  std::fwrite(out.data(), 1, out.size(), stdout);
  return 0;
}

}  // namespace

int gpu_host_relay_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-host-relay") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
