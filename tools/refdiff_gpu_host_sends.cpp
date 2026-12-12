// refdiff gpu-host-sends (gpu-host-15b1): host.rs's sends ahead of a submission (host_sends.cpp: small_and_heap_send,
// small_send, pieces_send, copy_list, copy_send, signal_copies, behind_copies, card_sent) against the Rust's lines
// verbatim on stand-ins (seed 0x4057_015b). As gpu-host-lists' (counted fakes saying "free X", calls failing by the
// case's mask, leases saying closed and back) and: resources are counted COM fakes placed in the case's block in the
// order of their numbers (the copy runs order buffers by pointer); queue and fence calls say themselves; what is
// retired is held until the case's end ("reap"); fail says itself, throws, and what the unwinding lets go is not
// said. Per case: the card's clock (made, or not by a failed fence), a mask, FINISHED, the batch flag, the copy
// fence's completed value, 1-5 ops; the copy queue's sent and waited values, the counts and both pools said after.
// Never two draws in one expression.
#include "larp/gpu/host_sends.h"

#include <windows.h>
#include <unknwn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "larp/gpu/host_list.h"
#include "larp/gpu/host_plan.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;
namespace sh = larp::gpu::shadow;
namespace pc = larp::gpu::pieces;
namespace hf = larp::gpu::heapfeed;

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
u64 g_mask = 0;
std::array<u32, 16> g_calls{};
u32 g_next = 1;
bool g_mute = false;
bool g_opt = false;
u64 g_now = 0;
u64 g_completed = 0;

void say(std::string s) {
  if (g_mute) return;
  g_said += s;
  g_said += '\n';
}
u32 next_id() { return g_next++; }

constexpr usize kAlloc = 0, kList = 1, kClose = 2, kCreate = 3, kClosed = 4, kOpen = 5, kCast7 = 6, kCastCl = 7,
                kFence = 8, kSpawn = 9, kSync = 10, kSignal = 11, kWait = 12;

// Whether this call of `kind` fails: its HRESULT.
std::optional<u32> fails(usize kind) {
  const u32 n = g_calls[kind]++;
  const u32 bit = static_cast<u32>(kind) * 4 + std::min(n, 3u);
  if (((g_mask >> bit) & 1) == 0) return std::nullopt;
  return 0x8abc'0000u + static_cast<u32>(kind) * 16 + std::min(n, 15u);
}
ho::WinError err(u32 code) { return ho::error_from_hresult(static_cast<i32>(code)); }
std::string text(u32 code) { return ho::error_text(err(code)); }

struct Fake {
  std::string name;
  int refs = 1;
};
Fake* fake(const char* prefix) { return new Fake{std::format("{}{}", prefix, next_id()), 1}; }
Fake* of(const void* p) { return static_cast<Fake*>(const_cast<void*>(p)); }
const std::string& name(const void* p) { return of(p)->name; }
void add_ref(void* p) {
  if (p != nullptr) ++of(p)->refs;
}
void release(void* p) {
  if (p == nullptr) return;
  Fake* f = of(p);
  if (--f->refs == 0) {
    say("free " + f->name);
    delete f;
  }
}

// ---- resources: COM fakes in the case's block, at their number ----
constexpr usize kBlock = 1024;
struct Res;
struct Block {
  Res* slots = nullptr;
  usize live = 0;
  bool current = true;
};
struct Res final : IUnknown {
  u32 id = 0;
  ULONG refs = 1;
  Block* block = nullptr;
  HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void** out) override {
    *out = nullptr;
    return E_NOINTERFACE;
  }
  ULONG STDMETHODCALLTYPE AddRef() override { return ++refs; }
  ULONG STDMETHODCALLTYPE Release() override;
};
void block_gone(Block* b) {
  ::operator delete(static_cast<void*>(b->slots));
  delete b;
}
ULONG Res::Release() {
  if (--refs != 0) return refs;
  say(std::format("free R{}", id));
  Block* const b = block;
  this->~Res();
  if (--b->live == 0 && !b->current) block_gone(b);
  return 0;
}
Block* g_block = nullptr;
void new_block() {
  g_block = new Block();
  g_block->slots = static_cast<Res*>(::operator new(sizeof(Res) * kBlock));
}
void end_block() {
  g_block->current = false;
  if (g_block->live == 0) block_gone(g_block);
  g_block = nullptr;
}
ID3D12Resource* res() {
  const u32 id = next_id();
  if (id >= kBlock) std::abort();
  Res* r = new (&g_block->slots[id]) Res();
  r->id = id;
  r->block = g_block;
  ++g_block->live;
  return reinterpret_cast<ID3D12Resource*>(static_cast<IUnknown*>(r));
}
Res* res_of(const void* p) { return static_cast<Res*>(static_cast<IUnknown*>(const_cast<void*>(p))); }
std::string rname(const void* p) { return std::format("R{}", res_of(p)->id); }
void res_add_ref(ID3D12Resource* p) { static_cast<IUnknown*>(static_cast<void*>(p))->AddRef(); }
void res_release(void* p) {
  if (p != nullptr) static_cast<IUnknown*>(p)->Release();
}
// A piece's reference (shared_ptr<void>, Released at its end).
pc::HostRef ref_of(ID3D12Resource* r) { return pc::HostRef(static_cast<void*>(r), &res_release); }
pc::HostRef ref_again(ID3D12Resource* r) {
  res_add_ref(r);
  return ref_of(r);
}

// ---- host copies: fakes of their own, said when let go ----
struct FakeShadow {
  u32 id = 0;
  ID3D12Resource* buffer = nullptr;
  bool rb = false;
  bool up = false;
};
FakeShadow* shadow_of(const ho::SendRef& s) { return reinterpret_cast<FakeShadow*>(s.get()); }
ho::SendRef shadow(FakeShadow* f) {
  return ho::SendRef(reinterpret_cast<sh::Shadow*>(f), [](sh::Shadow* p) {
    FakeShadow* const f = reinterpret_cast<FakeShadow*>(p);
    say(std::format("free c{}", f->id));
    res_release(f->buffer);
    delete f;
  });
}

struct Lease final : ls::HeldLease {
  explicit Lease(u32 n) : id(n) {}
  ~Lease() override { say(std::format("lease {} back", id)); }
  void closed() noexcept override { say(std::format("lease {} closed", id)); }
  u32 id;
};

template <class T>
T* as(Fake* f) {
  return reinterpret_cast<T*>(f);
}

ho::ListsCalls stand_calls() {
  ho::ListsCalls c;
  c.made_at = [](const char* what, u64 bytes) { say(std::format("made {} {}", what, bytes)); };
  c.create = [](usize kind, ID3D12Device*)
      -> std::expected<std::pair<std::unique_ptr<ls::HeldLease>, ID3D12GraphicsCommandList*>, ho::WinError> {
    if (auto code = fails(kCreate)) {
      say(std::format("allocators::create {} -> err {}", kind, text(*code)));
      return std::unexpected(err(*code));
    }
    Fake* list = fake("L");
    const u32 n = next_id();
    say(std::format("allocators::create {} -> {} lease {}", kind, list->name, n));
    return std::pair<std::unique_ptr<ls::HeldLease>, ID3D12GraphicsCommandList*>(std::make_unique<Lease>(n),
                                                                                  as<ID3D12GraphicsCommandList>(list));
  };
  c.closed_list = [](usize kind, ID3D12Device*) -> std::expected<ID3D12GraphicsCommandList*, ho::WinError> {
    if (auto code = fails(kClosed)) {
      say(std::format("allocators::closed_list {} -> err {}", kind, text(*code)));
      return std::unexpected(err(*code));
    }
    Fake* list = fake("L");
    say(std::format("allocators::closed_list {} -> {}", kind, list->name));
    return as<ID3D12GraphicsCommandList>(list);
  };
  c.open = [](usize kind, ID3D12GraphicsCommandList* list) -> std::expected<std::unique_ptr<ls::HeldLease>, ho::WinError> {
    if (auto code = fails(kOpen)) {
      say(std::format("allocators::open {} {} -> err {}", kind, name(list), text(*code)));
      return std::unexpected(err(*code));
    }
    const u32 n = next_id();
    say(std::format("allocators::open {} {} -> lease {}", kind, name(list), n));
    return std::make_unique<Lease>(n);
  };
  c.cast7 = [](ID3D12GraphicsCommandList* list) -> std::expected<ID3D12GraphicsCommandList7*, ho::WinError> {
    if (auto code = fails(kCast7)) {
      say(std::format("cast7 {} -> err {}", name(list), text(*code)));
      return std::unexpected(err(*code));
    }
    add_ref(list);
    say(std::format("cast7 {} -> ok", name(list)));
    return reinterpret_cast<ID3D12GraphicsCommandList7*>(list);
  };
  c.cast_command_list = [](ID3D12GraphicsCommandList* list) -> std::expected<ID3D12CommandList*, ho::WinError> {
    if (auto code = fails(kCastCl)) {
      say(std::format("castcl {} -> err {}", name(list), text(*code)));
      return std::unexpected(err(*code));
    }
    add_ref(list);
    say(std::format("castcl {} -> ok", name(list)));
    return reinterpret_cast<ID3D12CommandList*>(list);
  };
  c.create_allocator = [](ID3D12Device*) -> std::expected<ID3D12CommandAllocator*, ho::WinError> {
    if (auto code = fails(kAlloc)) {
      say(std::format("CreateCommandAllocator -> err {}", text(*code)));
      return std::unexpected(err(*code));
    }
    Fake* a = fake("A");
    say("CreateCommandAllocator -> " + a->name);
    return as<ID3D12CommandAllocator>(a);
  };
  c.create_list = [](ID3D12Device*, ID3D12CommandAllocator* allocator)
      -> std::expected<ID3D12GraphicsCommandList*, ho::WinError> {
    if (auto code = fails(kList)) {
      say(std::format("CreateCommandList {} -> err {}", name(allocator), text(*code)));
      return std::unexpected(err(*code));
    }
    Fake* l = fake("L");
    say(std::format("CreateCommandList {} -> {}", name(allocator), l->name));
    return as<ID3D12GraphicsCommandList>(l);
  };
  c.close = [](ID3D12GraphicsCommandList* list) -> std::expected<void, ho::WinError> {
    if (auto code = fails(kClose)) {
      say(std::format("Close {} -> err {}", name(list), text(*code)));
      return std::unexpected(err(*code));
    }
    say(std::format("Close {} -> ok", name(list)));
    return {};
  };
  c.create_fence = [](ID3D12Device*) -> ID3D12Fence* {
    if (fails(kFence)) {
      say("CreateFence -> none");
      return nullptr;
    }
    Fake* f = fake("F");
    say("CreateFence -> " + f->name);
    return as<ID3D12Fence>(f);
  };
  c.add_ref = &add_ref;
  c.release = &release;
  c.spawn = [](std::string thread, std::function<void()>) -> std::optional<std::string> {
    const u32 n = g_calls[kSpawn];
    if (fails(kSpawn)) {
      say(std::format("spawn {} -> err", thread));
      return std::format("no thread {}", n);
    }
    say(std::format("spawn {} -> ok", thread));
    return std::nullopt;
  };
  c.clock_watch = [](ho::CardClock&, usize) {};
  c.clock_held = [](ho::CardClock&, usize) {};
  c.layer = [](ID3D12GraphicsCommandList* list, bool ahead, const char* what) {
    say(std::format("layer {} {} {}", name(list), ahead ? 1 : 0, what));
  };
  c.layer_close = [](ID3D12GraphicsCommandList* list) { say("layer_close " + name(list)); };
  c.sync_on = [](ID3D12GraphicsCommandList* list) {
    if (auto code = fails(kSync)) {
      say(std::format("sync_on {} -> err {}", name(list), text(*code)));
      return false;
    }
    say(std::format("sync_on {} -> ok", name(list)));
    return true;
  };
  c.log = [](Level level, std::string_view t) {
    say(std::format("{} {}", level == Level::Warn ? "WARN" : "INFO", t));
  };
  return c;
}

// ---- what the sends reach ----
struct Failed {};
std::vector<pc::CopyUp> g_pieces;
std::vector<sh::OwnedSend> g_owned;
std::optional<std::pair<std::vector<hf::Queued>, hf::Kept>> g_heap;
std::vector<usize> g_touch;
std::vector<std::move_only_function<void()>> g_retired;

void let_go_pieces(std::vector<pc::CopyUp>& v) {
  // The Rust's CopyUp: `to`, then `from`.
  for (pc::CopyUp& p : v) {
    p.to.reset();
    p.from.reset();
  }
  v.clear();
}
template <class T>
void let_go_each(std::vector<T>& v) {
  for (T& x : v) {
    T gone = std::move(x);
  }
  v.clear();
}

ho::SendCalls stand_sends() {
  ho::SendCalls c;
  c.pieces_take = [] {
    std::vector<pc::CopyUp> v = std::move(g_pieces);
    g_pieces.clear();
    say(std::format("pieces::take {}", v.size()));
    return v;
  };
  c.pieces_sent = [](std::span<const pc::CopyUp> copies) { say(std::format("pieces::sent {}", copies.size())); };
  c.owned_sends_waiting = [] { return !g_owned.empty(); };
  c.owned_sends = [](u64 number) {
    std::vector<sh::OwnedSend> v = std::move(g_owned);
    g_owned.clear();
    say(std::format("owned_sends {} {}", number, v.size()));
    return v;
  };
  c.copy_readback = [](const ho::SendRef& s) { return shadow_of(s)->rb; };
  c.copy_uploaded = [](const ho::SendRef& s) { return shadow_of(s)->up; };
  c.copy_buffer = [](const ho::SendRef& s) { return shadow_of(s)->buffer; };
  c.heap_queued = [] { return g_heap.has_value(); };
  c.heap_take = [](u64 number) {
    auto h = std::move(g_heap);
    g_heap.reset();
    say(std::format("heapfeed::take_for_send {} {}", number, h ? h->first.size() : 0));
    return h;
  };
  c.sparse_send = [] { say("sparse::send"); };
  c.copies_behind_tiles = [](ho::Host&) { say("copies_behind_tiles"); };
  c.graphics_send = [](ho::Host&, usize kind, const std::function<bool(const ho::Touch&)>& touches) {
    ho::Touch t;
    for (const usize s : g_touch) t.held.insert(s);
    say(std::format("graphics_send {} {}", kind, touches(t) ? 1 : 0));
  };
  c.opt_copy_batch = [] { return g_opt; };
  c.opt_early_copy_signal = [] { return false; };  // Compare the reference signal order regardless of environment.
  c.retire_kept = [](ho::SendKept k) {
    say("retire");
    g_retired.emplace_back([k = std::move(k)]() mutable { ho::SendKept gone = std::move(k); });
  };
  c.retire_copy = [](ho::SendRef s) {
    say("retire");
    g_retired.emplace_back([s = std::move(s)]() mutable { ho::SendRef gone = std::move(s); });
  };
  c.retire_ref = [](pc::HostRef r) {
    say("retire");
    g_retired.emplace_back([r = std::move(r)]() mutable { pc::HostRef gone = std::move(r); });
  };
  c.retire_pieces = [](std::vector<pc::CopyUp> v) {
    say("retire");
    g_retired.emplace_back([v = std::move(v)]() mutable { let_go_pieces(v); });
  };
  c.release_ups = [](usize bytes, std::vector<ho::SendKept> ups) {
    say(std::format("retire_release {}", bytes));
    g_retired.emplace_back([ups = std::move(ups)]() mutable { let_go_each(ups); });
  };
  c.release_sent = [](usize bytes, std::vector<pc::CopyUp> p, std::vector<ho::SendKept> ups,
                      std::vector<ho::SendRef> copies) {
    say(std::format("retire_release {}", bytes));
    g_retired.emplace_back([p = std::move(p), ups = std::move(ups), copies = std::move(copies)]() mutable {
      let_go_pieces(p);
      let_go_each(ups);
      let_go_each(copies);
    });
  };
  c.uav_barrier = [](ID3D12GraphicsCommandList* list) { say(std::format("uav_barrier {} 1", name(list))); };
  c.copy_region = [](ID3D12GraphicsCommandList* list, ID3D12Resource* to, u64 at, ID3D12Resource* from, u64 offset,
                     u64 len) {
    say(std::format("copy {} {}@{} <- {}@{} {}", name(list), rname(to), at, rname(from), offset, len));
  };
  c.copy_barrier = [](ID3D12GraphicsCommandList7* list) {
    // D3D12_BARRIER_TYPE_GLOBAL, one barrier, SYNC_COPY both sides, ACCESS_COPY_DEST both sides.
    say(std::format("barrier {} 0 1 1 1 2 2", name(list)));
  };
  c.execute = [](void* queue, ID3D12CommandList* list) { say(std::format("execute {} {}", name(queue), name(list))); };
  c.signal = [](void* queue, void* fence, u64 value) -> std::expected<void, ho::WinError> {
    if (auto code = fails(kSignal)) {
      say(std::format("Signal {} {} {} -> err {}", name(queue), name(fence), value, text(*code)));
      return std::unexpected(err(*code));
    }
    say(std::format("Signal {} {} {} -> ok", name(queue), name(fence), value));
    return {};
  };
  c.wait = [](void* queue, void* fence, u64 value) -> std::expected<void, ho::WinError> {
    if (auto code = fails(kWait)) {
      say(std::format("Wait {} {} {} -> err {}", name(queue), name(fence), value, text(*code)));
      return std::unexpected(err(*code));
    }
    say(std::format("Wait {} {} {} -> ok", name(queue), name(fence), value));
    return {};
  };
  c.completed = [](void* fence) {
    say(std::format("completed {} {}", name(fence), g_completed));
    return g_completed;
  };
  c.behind = [](usize queue, u8 what) { say(std::format("cardzones::behind {} {}", queue, what)); };
  c.now = [] { return g_now; };
  c.fail = [](std::string what) {
    say("fail " + what);
    // What the unwinding lets go is not said (the Rust's order of it is its own).
    g_mute = true;
    throw Failed{};
  };
  return c;
}

std::string pools() {
  ho::ListPools& p = ho::list_pools();
  std::string s = "small:";
  for (const ho::SmallList& e : p.small_lists) {
    s += std::format(" {}/{}/{}", e.number, e.lease ? std::to_string(static_cast<Lease*>(e.lease.get())->id) : "-",
                     name(e.list.get()));
    for (const auto& c : e.held) s += std::format(",c{}", shadow_of(c)->id);
  }
  s += " copy:";
  for (const ho::CopyList& e : p.copy_lists) {
    s += std::format(" {}/{}/{}", e.number, e.lease ? std::to_string(static_cast<Lease*>(e.lease.get())->id) : "-",
                     name(e.list.get()));
  }
  return s;
}

std::string counts() {
  ho::ListPools& p = ho::list_pools();
  std::string s = "counts";
  for (const auto& c : p.copy_counts) s += std::format(" {}", c.load());
  const auto& clock = ho::report_counters().card_clock_us;
  s += std::format(" waits {} {} unsignalled {} clock {} {} {}", p.copy_waits[0].load(), p.copy_waits[1].load(),
                   p.copies_unsignalled.load() ? 1 : 0, clock[0].load(), clock[1].load(), clock[3].load());
  return s;
}

struct Span {
  u64 offset, at, len;
};
Span span(Mix& m) {
  const u64 offset = 16 * u64{m.below(8)};
  const u64 at = 16 * u64{m.below(8)};
  const u64 len = 16 * (1 + u64{m.below(4)});
  return {offset, at, len};
}

void sources(Mix& m, const std::array<ID3D12Resource*, 3>& dests) {
  std::vector<pc::CopyUp> pieces;
  const u32 np = m.below(4);
  for (u32 i = 0; i < np; ++i) {
    ID3D12Resource* const to = dests[m.below(3)];
    pc::HostRef to_ref = ref_again(to);
    pc::HostRef from = ref_of(res());
    const Span s = span(m);
    pieces.push_back(pc::CopyUp{pc::kCopyClassPieces, std::move(to_ref), std::move(from), s.offset, s.at, s.len});
  }
  g_pieces = std::move(pieces);
  std::vector<sh::OwnedSend> owned;
  std::vector<usize> touch;
  const u32 no = m.below(4);
  for (u32 i = 0; i < no; ++i) {
    auto* f = new FakeShadow();
    f->id = next_id();
    f->buffer = res();
    f->rb = m.below(3) == 0;
    f->up = m.below(2) == 0;
    ho::SendRef copy = shadow(f);
    ID3D12Resource* const upload = res();
    const Span s = span(m);
    std::optional<usize> arena;
    if (m.below(2) == 0) arena = 0;
    if (m.below(2) == 0) touch.push_back(reinterpret_cast<usize>(copy.get()));
    sh::OwnedSend send;
    send.copy = std::move(copy);
    send.upload = ho::SendKept::adopt(upload);
    send.offset = s.offset;
    send.len = s.len;
    send.arena = arena;
    owned.push_back(std::move(send));
  }
  g_owned = std::move(owned);
  g_touch = std::move(touch);
  if (m.below(2) == 0) {
    std::vector<hf::Queued> queued;
    const u32 nq = 1 + m.below(3);
    for (u32 i = 0; i < nq; ++i) {
      ID3D12Resource* const buffer = res();
      const Span s = span(m);
      hf::Queued q;
      q.buffer = hf::Kept::adopt(buffer);
      q.offset = s.offset;
      if (m.below(2) == 0) q.arena = 0;
      q.at = s.at;
      q.len = s.len;
      queued.push_back(std::move(q));
    }
    g_heap.emplace(std::move(queued), hf::Kept::adopt(res()));
  } else {
    g_heap.reset();
  }
}

void leftovers() {
  std::vector<pc::CopyUp> p = std::move(g_pieces);
  g_pieces.clear();
  std::vector<sh::OwnedSend> o = std::move(g_owned);
  g_owned.clear();
  auto h = std::move(g_heap);
  g_heap.reset();
  say(std::format("left {} {} {}", p.size(), o.size(), h ? h->first.size() + 1 : 0));
  let_go_pieces(p);
  // The Rust's OwnedSend: the copy, then the upload.
  for (sh::OwnedSend& s : o) {
    s.copy.reset();
    ho::SendKept gone = std::move(s.upload);
  }
  if (h) {
    // The Rust's tuple: the queued copies (each its buffer), then the destination.
    let_go_each(h->first);
    ho::SendKept gone = std::move(h->second);
  }
}

ho::CopyClass class_of(u32 n) { return static_cast<ho::CopyClass>(n); }

std::string one_case(Mix& m, u64 c) {
  ho::detail::reset_card_clock();
  g_next = 1;
  g_calls = {};
  new_block();
  const bool clock_on = m.below(8) != 0;
  g_mask = clock_on ? 0 : u64{1} << (kFence * 4);
  const u64 now = 1000 + u64{m.below(1000)};
  g_now = now;
  ho::Host host;
  host.device = reinterpret_cast<ID3D12Device*>(fake("D"));
  host.queues[0] = fake("Q");
  host.queues[1] = fake("Q");
  host.fences[0] = fake("F");
  host.fences[1] = fake("F");
  host.copy_queue = fake("Q");
  host.copy_fence = fake("F");
  host.copy_sent.store(m.below(4));
  const u64 w0 = m.below(4);
  const u64 w1 = m.below(4);
  host.copy_waited.value = {w0, w1};
  const bool made = ho::card_clock(host) != nullptr;
  say(std::format("clock {}", made ? 1 : 0));
  g_calls = {};
  u64 mask = 0;
  switch (m.below(4)) {
    case 0:
      break;
    case 1: {
      const u64 a = m.next();
      const u64 b = m.next();
      const u64 d = m.next();
      mask = a & b & d;
      break;
    }
    default: {
      const u64 a = m.next();
      const u64 b = m.next();
      mask = a & b;
      break;
    }
  }
  g_mask = mask;
  const u64 finished = m.below(8);
  ho::retirement().finished.store(finished);
  g_opt = m.below(2) == 1;
  g_completed = m.below(6);
  std::string out = std::format("{}: f{} m{:x} o{} t{}\n", c, finished, mask, g_opt ? 1 : 0, now);
  ho::ListPools& p = ho::list_pools();
  if (p.small_lists.size() > 5) {
    std::vector<ho::SmallList> all = std::move(p.small_lists);
    p.small_lists.clear();
    say("trim small");
  }
  if (p.copy_lists.size() > 5) {
    std::vector<ho::CopyList> all = std::move(p.copy_lists);
    p.copy_lists.clear();
    say("trim copy");
  }
  std::array<ID3D12Resource*, 3> dests{};
  for (auto& d : dests) d = res();
  std::array<ID3D12Resource*, 3> srcs{};
  for (auto& s : srcs) s = res();
  const u32 ops = 1 + m.below(5);
  for (u32 i = 0; i < ops; ++i) {
    const u32 op = m.below(9);
    const u64 number = m.below(8);
    say(std::format("op {} {}", op, number));
    if (op <= 2) sources(m, dests);
    std::vector<ho::CopyUp> copies;
    if (op == 3) {
      const u32 n = m.below(9);
      for (u32 k = 0; k < n; ++k) {
        const ho::CopyClass cls = class_of(m.below(4));
        ID3D12Resource* const to = dests[m.below(3)];
        ID3D12Resource* const from = srcs[m.below(3)];
        const Span s = span(m);
        copies.push_back(ho::CopyUp{cls, to, from, s.offset, s.at, s.len});
      }
    }
    const usize queue = m.below(2);
    const u32 keep = m.below(3);
    try {
      switch (op) {
        case 0:
          ho::small_and_heap_send(host, number);
          break;
        case 1:
          ho::small_send(host, number);
          break;
        case 2:
          ho::pieces_send(host, number);
          break;
        case 3:
          ho::copy_send(host, number, copies);
          break;
        case 4:
          ho::signal_copies(host);
          break;
        case 5:
          ho::behind_copies(host, queue);
          break;
        case 6:
          ho::card_sent(host, queue);
          break;
        case 7: {
          std::optional<ho::Small> s = ho::copy_list(host);
          if (s) {
            say(std::format("copy_list {} lease {}", name(s->list.get()), static_cast<Lease*>(s->lease.get())->id));
            if (keep == 0) {
              // The Rust's tuple: the lease, then the list.
              s->lease.reset();
              s->list.reset();
            } else {
              ho::keep_copy(number, std::move(*s));
            }
          } else {
            say("copy_list none");
          }
          break;
        }
        default:
          ho::retirement().finished.store(number);
          g_now += 37 * number;
          say(std::format("finished {}", number));
          break;
      }
    } catch (const Failed&) {
      g_mute = false;
      say("failed");
    }
    copies.clear();
    if (op <= 2) leftovers();
  }
  say(std::format("sent {} waited [{}, {}]", host.copy_sent.load(), host.copy_waited.value[0],
                  host.copy_waited.value[1]));
  say(counts());
  say(pools());
  std::vector<std::move_only_function<void()>> retired = std::move(g_retired);
  g_retired.clear();
  say(std::format("reap {}", retired.size()));
  for (auto& r : retired) r();
  retired.clear();
  for (ID3D12Resource* s : srcs) res_release(s);
  for (ID3D12Resource* d : dests) res_release(d);
  // The Rust's Host: its fields in order.
  release(std::exchange(host.device, nullptr));
  release(std::exchange(host.queues[0], nullptr));
  release(std::exchange(host.queues[1], nullptr));
  release(std::exchange(host.fences[0], nullptr));
  release(std::exchange(host.fences[1], nullptr));
  release(std::exchange(host.copy_queue, nullptr));
  release(std::exchange(host.copy_fence, nullptr));
  end_block();
  out += g_said;
  g_said.clear();
  return out;
}

int cases(u64 n) {
  const ho::ListsCalls saved = ho::lists_calls();
  const ho::SendCalls saved_sends = ho::send_calls();
  const ho::HostListCalls saved_list = ho::host_list_calls();
  const ho::PlanCalls saved_plan = ho::plan_calls();
  ho::set_lists_calls(stand_calls());
  ho::set_send_calls(stand_sends());
  ho::HostListCalls hl = saved_list;
  hl.release_list = [](ID3D12GraphicsCommandList* list) { release(list); };
  ho::set_host_list_calls(hl);
  ho::PlanCalls pc = saved_plan;
  pc.release = &release;
  ho::set_plan_calls(pc);
  const u64 finished = ho::retirement().finished.load();
  Mix m{0x4057'015bull};
  std::string out;
  for (u64 c = 0; c < n; ++c) out += one_case(m, c);
  // What the pools keep is the stand-ins': let go here, unsaid.
  g_mute = true;
  {
    ho::ListPools& p = ho::list_pools();
    std::vector<ho::SmallList> small_lists = std::move(p.small_lists);
    std::vector<ho::CopyList> copy_lists = std::move(p.copy_lists);
    p.small_lists.clear();
    p.copy_lists.clear();
  }
  g_mute = false;
  ho::detail::reset_card_clock();
  ho::retirement().finished.store(finished);
  ho::set_lists_calls(saved);
  ho::set_send_calls(saved_sends);
  ho::set_host_list_calls(saved_list);
  ho::set_plan_calls(saved_plan);
  std::fwrite(out.data(), 1, out.size(), stdout);
  return 0;
}

}  // namespace

int gpu_host_sends_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-host-sends") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
