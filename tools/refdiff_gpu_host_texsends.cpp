// refdiff gpu-host-texsends (gpu-host-15b2): host.rs's texture sends ahead of a submission (host_texsends.cpp:
// texture_send with mips_send and texture_drain, object_send, card_ready) against the Rust's lines verbatim on
// stand-ins (seed 0x4057_15b2). As gpu-host-sends' (counted fakes saying "free X", calls failing by the case's mask,
// leases saying closed and back, resources counted COM fakes in the case's block, what is retired held until the
// case's end ("reap"), fail saying itself and throwing, what the unwinding lets go not said) and: registry textures
// (texevents::Hosted) and texture objects' host copies are fakes of their own saying "free h<n>"/"free t<n>", made at
// their first texture() unless unmade; an upload's footprints are this file's (its shape pointer their place); the
// barriers and texture copies say themselves. Per case: the card's clock, a mask, FINISHED, four registry textures,
// two host copies, 1-5 ops (texture_send with mip ops, a drain and due slots; texture_send alone; object_send;
// card_ready; FINISHED moved), the lingering slots, the clock's counts and the small lists said after.
// Never two draws in one expression.
#include "larp/gpu/host_texsends.h"

#include <windows.h>
#include <unknwn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/gpu/host_list.h"
#include "larp/gpu/host_plan.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;
namespace te = larp::gpu::texevents;
namespace rs = larp::gpu::resource;
namespace ba = larp::gpu::barriers;
namespace mips = larp::gpu::mips;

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
u64 g_now = 0;

void say(std::string s) {
  if (g_mute) return;
  g_said += s;
  g_said += '\n';
}
u32 next_id() { return g_next++; }

constexpr usize kAlloc = 0, kList = 1, kClose = 2, kCreate = 3, kClosed = 4, kOpen = 5, kCast7 = 6, kCastCl = 7,
                kFence = 8, kSpawn = 9, kSync = 10, kSignal = 11, kWait = 12, kCardWork = 13;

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
void res_release(void* p) {
  if (p != nullptr) static_cast<IUnknown*>(p)->Release();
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


// ---- what the texture sends reach ----
struct Failed {};
std::vector<usize> g_touch_tex;
std::vector<std::move_only_function<void()>> g_retired;
std::vector<mips::Op> g_mips;
std::optional<te::Drained> g_drained;
std::vector<u64> g_due;
std::vector<std::tuple<u64, ho::HostedRef, u64>> g_linger;
std::vector<te::ObjectUpload> g_objects;
// The footprints of an upload's shape (its shape pointer: one past its place here).
std::vector<std::vector<std::pair<u32, ho::Footprint>>> g_shapes;

// A registry texture: made at the first texture() unless `unmade`; says itself let go, then its texture.
struct FakeHosted {
  u32 id = 0;
  ID3D12Resource* tex = nullptr;
  bool unmade = false;
  bool ready = false;
  u32 rest = 0;
};
FakeHosted* hosted_of(const ho::HostedRef& h) { return reinterpret_cast<FakeHosted*>(h.get()); }
ho::HostedRef hosted(FakeHosted* f) {
  return ho::HostedRef(reinterpret_cast<te::Hosted*>(f), [](te::Hosted* p) {
    FakeHosted* const f = reinterpret_cast<FakeHosted*>(p);
    say(std::format("free h{}", f->id));
    res_release(f->tex);
    delete f;
  });
}
// A texture object's host copy: says itself let go, then its texture.
struct FakeHost {
  u32 id = 0;
  ID3D12Resource* texture = nullptr;
  u32 nb = 0;
};
const FakeHost* host_of(const rs::HostTexture& h) { return reinterpret_cast<const FakeHost*>(&h); }
std::shared_ptr<rs::HostTexture> host_copy(FakeHost* f) {
  return std::shared_ptr<rs::HostTexture>(reinterpret_cast<rs::HostTexture*>(f), [](rs::HostTexture* p) {
    FakeHost* const f = reinterpret_cast<FakeHost*>(p);
    say(std::format("free t{}", f->id));
    res_release(f->texture);
    delete f;
  });
}

std::string footprint_text(const ho::Footprint& f) {
  return std::format("{}x{}x{} f{} p{}", f.width, f.height, f.depth, f.format, f.row_pitch);
}

ho::SendCalls stand_sends() {
  ho::SendCalls c;
  c.graphics_send = [](ho::Host&, usize kind, const std::function<bool(const ho::Touch&)>& touches) {
    ho::Touch t;
    for (const usize p : g_touch_tex) t.textures[p] = ho::TexUse{};
    say(std::format("graphics_send {} {}", kind, touches(t) ? 1 : 0));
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
  c.now = [] { return g_now; };
  c.fail = [](std::string what) {
    say("fail " + what);
    // What the unwinding lets go is not said (the Rust's order of it is its own).
    g_mute = true;
    throw Failed{};
  };
  return c;
}

ho::TexSendCalls stand_texsends() {
  ho::TexSendCalls c;
  c.tex_take = [] {
    std::optional<te::Drained> d = std::move(g_drained);
    g_drained.reset();
    say(std::format("texevents::take {}", d ? 1 : 0));
    return d;
  };
  c.tex_due = [] {
    std::vector<u64> d = std::move(g_due);
    g_due.clear();
    say(std::format("due {}", d.size()));
    return d;
  };
  c.tex_tried = [](u64 handle) { say(std::format("tried {}", handle)); };
  c.flips_took = [](u64 us) { say(std::format("flips_took {}", us)); };
  c.lingered = [](u64 finished) {
    auto all = std::move(g_linger);
    g_linger.clear();
    std::vector<std::pair<u64, ho::HostedRef>> over;
    for (auto& [handle, h, number] : all) {
      if (number <= finished) {
        over.emplace_back(handle, std::move(h));
      } else {
        g_linger.emplace_back(handle, std::move(h), number);
      }
    }
    say(std::format("lingered {} {}", finished, over.size()));
    return over;
  };
  c.linger = [](u64 handle, ho::HostedRef h, u64 number) {
    say(std::format("linger {} h{} {}", handle, hosted_of(h)->id, number));
    g_linger.emplace_back(handle, std::move(h), number);
  };
  c.tex_nulled = [] { say("texevents::nulled"); };
  c.shader_read = []() -> u32 { return 0xc0; };
  c.take_objects = [] {
    std::vector<te::ObjectUpload> v = std::move(g_objects);
    g_objects.clear();
    say(std::format("take_objects {}", v.size()));
    return v;
  };
  c.handle_sent = [](u64 handle, const ho::HostedRef& h) {
    say(std::format("handle_sent {} h{}", handle, hosted_of(h)->id));
  };
  c.slots_showing = [](u64 handle) {
    std::vector<u64> v;
    for (u64 k = 0; k < handle % 3; ++k) v.push_back(handle * 10 + k);
    say(std::format("slots_showing {} {}", handle, v.size()));
    return v;
  };
  c.hosted_texture = [](const ho::HostedRef& h) -> ID3D12Resource* {
    FakeHosted* const f = hosted_of(h);
    if (f->unmade) {
      say(std::format("texture h{} none", f->id));
      return nullptr;
    }
    if (f->tex == nullptr) {
      f->tex = res();
      say(std::format("make h{} {}", f->id, rname(f->tex)));
    }
    return f->tex;
  };
  c.hosted_made = [](const ho::HostedRef& h) { return hosted_of(h)->tex; };
  c.hosted_ready = [](const ho::HostedRef& h) { return hosted_of(h)->ready; };
  c.hosted_rest = [](const ho::HostedRef& h) { return hosted_of(h)->rest; };
  c.hosted_drained = [](const ho::HostedRef& h) {
    say(std::format("drained h{}", hosted_of(h)->id));
    hosted_of(h)->ready = true;
  };
  c.hosted_set_sent = [](const ho::HostedRef& h, u64 number) {
    say(std::format("set_sent h{} {}", hosted_of(h)->id, number));
  };
  c.upload_copies = [](const te::Upload& u) -> std::optional<std::vector<std::pair<u32, ho::Footprint>>> {
    if (u.from.get() == nullptr || !u.shape) return std::nullopt;
    const auto& f = g_shapes[reinterpret_cast<usize>(u.shape.get()) - 1];
    say(std::format("copies h{} {}", hosted_of(u.hosted)->id, f.size()));
    return f;
  };
  c.mips_submission = [] { say("mips::submission"); };
  c.mips_take = [] {
    std::vector<mips::Op> v = std::move(g_mips);
    g_mips.clear();
    say(std::format("mips::take {}", v.size()));
    return v;
  };
  c.mips_sent = [](u64 handle) { say(std::format("mips::sent {}", handle)); };
  c.mips_remade = [](u64 n) { say(std::format("mips::remade {}", n)); };
  c.mirror_now = [](u64 handle) {
    say(std::format("mirror_now {}", handle));
    g_now += 5;
  };
  c.unmake_shown = [](u64 handle, ID3D12Resource* texture) {
    const bool r = handle % 3 != 0;
    say(std::format("unmake_shown {} {} {}", handle, rname(texture), r ? 1 : 0));
    return r;
  };
  c.remake = [](u64 slot) { say(std::format("remake {}", slot)); };
  c.slot_nulled = [](u64 handle) { say(std::format("slotfree::nulled {} 0", handle)); };
  c.host_texture = [](const rs::HostTexture& h) { return host_of(h)->texture; };
  c.bracket = [](const rs::HostTexture& h) {
    const FakeHost* const f = host_of(h);
    say(std::format("bracket t{} 400", f->id));
    std::pair<std::vector<ba::Texture>, std::vector<ba::Texture>> out;
    for (u32 i = 0; i < f->nb; ++i) {
      ba::Texture t{};
      t.sub[0] = f->id;
      t.sub[1] = i;
      t.flags = 1;
      out.first.push_back(t);
    }
    for (u32 i = 0; i < f->nb; ++i) {
      ba::Texture t{};
      t.sub[0] = f->id;
      t.sub[1] = i;
      t.flags = 0;
      out.second.push_back(t);
    }
    return out;
  };
  c.record_textures = [](ID3D12GraphicsCommandList* list, std::span<const ba::Texture> b) {
    std::string s = "record " + name(list);
    for (const ba::Texture& t : b) s += std::format(" t{}.{}{}", t.sub[0], t.sub[1], t.flags != 0 ? ">" : "<");
    say(s);
  };
  c.transitions = [](ID3D12GraphicsCommandList* list, std::span<const ho::Transition> b) {
    std::string s = "barriers " + name(list);
    for (const ho::Transition& t : b) s += std::format(" {}:{:x}>{:x}", rname(t.resource), t.before, t.after);
    say(s);
  };
  c.copy_from_buffer = [](ID3D12GraphicsCommandList* list, ID3D12Resource* texture, u32 sub, ID3D12Resource* buffer,
                          const ho::Footprint& f) {
    say(std::format("copytex {} {}[{}] <- {}@{} {}", name(list), rname(texture), sub, rname(buffer), f.offset,
                    footprint_text(f)));
  };
  c.copy_texture = [](ID3D12GraphicsCommandList* list, ID3D12Resource* to, u32 to_sub, ID3D12Resource* from,
                      u32 from_sub) {
    say(std::format("copytex {} {}[{}] <- {}[{}]", name(list), rname(to), to_sub, rname(from), from_sub));
  };
  c.retire_buffer = [](te::ResourceRef b) {
    say("retire");
    g_retired.emplace_back([b = std::move(b)]() mutable { te::ResourceRef gone = std::move(b); });
  };
  c.retire_host = [](std::shared_ptr<rs::HostTexture> h) {
    say("retire");
    g_retired.emplace_back([h = std::move(h)]() mutable { std::shared_ptr<rs::HostTexture> gone = std::move(h); });
  };
  c.make_card_work = [](ho::Host&) -> std::expected<ho::CardWork, ho::WinError> {
    if (auto code = fails(kCardWork)) {
      say(std::format("make_card_work -> err {}", text(*code)));
      return std::unexpected(err(*code));
    }
    ho::CardWork w;
    w.taken = next_id();
    say(std::format("make_card_work -> work{}", w.taken));
    return w;
  };
  return c;
}

std::string pools() {
  ho::ListPools& p = ho::list_pools();
  std::string s = "small:";
  for (const ho::SmallList& e : p.small_lists) {
    s += std::format(" {}/{}/{}/{}", e.number,
                     e.lease ? std::to_string(static_cast<Lease*>(e.lease.get())->id) : "-", name(e.list.get()),
                     e.held.size());
  }
  return s;
}

std::string counts() {
  const auto& clock = ho::report_counters().card_clock_us;
  return std::format("clock {} {} {}", clock[0].load(), clock[1].load(), clock[3].load());
}

ho::Footprint fp(Mix& m) {
  ho::Footprint f;
  f.offset = 256 * u64{m.below(8)};
  f.width = 4u << m.below(4);
  f.height = 4u << m.below(4);
  f.format = 28;
  f.depth = 1;
  f.row_pitch = 256;
  return f;
}
std::vector<std::pair<u32, ho::Footprint>> copies(Mix& m) {
  std::vector<std::pair<u32, ho::Footprint>> v;
  const u32 n = 1 + m.below(2);
  for (u32 i = 0; i < n; ++i) {
    const u32 sub = m.below(6);
    const ho::Footprint f = fp(m);
    v.emplace_back(sub, f);
  }
  return v;
}
ho::HostedRef pick(Mix& m, const std::vector<ho::HostedRef>& h) { return h[m.below(4)]; }

void sources(Mix& m, const std::vector<ho::HostedRef>& h) {
  std::vector<mips::Op> ops;
  const u32 n = m.below(4);
  for (u32 i = 0; i < n; ++i) {
    mips::Op op;
    switch (m.below(3)) {
      case 0: {
        op.kind = mips::Op::Kind::Upload;
        op.into = pick(m, h);
        op.buffer = te::ResourceRef::adopt(res());
        op.copies = copies(m);
        break;
      }
      case 1: {
        op.kind = mips::Op::Kind::Copy;
        op.from = pick(m, h);
        op.into = pick(m, h);
        const u32 k = 1 + m.below(2);
        for (u32 j = 0; j < k; ++j) {
          const u32 s = m.below(6);
          const u32 d = m.below(6);
          op.subresources.emplace_back(s, d);
        }
        break;
      }
      default: {
        op.kind = mips::Op::Kind::Shows;
        op.handle = m.below(16);
        op.into = pick(m, h);
        break;
      }
    }
    ops.push_back(std::move(op));
  }
  g_mips = std::move(ops);
  if (m.below(3) != 0) {
    te::Drained d;
    const u32 nu = m.below(3);
    for (u32 i = 0; i < nu; ++i) {
      const u64 handle = m.below(16);
      d.unbind.emplace_back(handle, pick(m, h));
    }
    const u32 np = m.below(4);
    for (u32 i = 0; i < np; ++i) {
      te::Upload u;
      u.hosted = pick(m, h);
      if (m.below(4) != 0) {
        u.from = te::ResourceRef::adopt(res());
        u.offset = 256 * u64{m.below(4)};
        if (m.below(3) != 0) {
          g_shapes.push_back(copies(m));
          u.shape = std::shared_ptr<const te::Shape>(reinterpret_cast<const te::Shape*>(g_shapes.size()),
                                                     [](const te::Shape*) {});
        }
      }
      d.uploads.push_back(std::move(u));
    }
    const u32 nm = m.below(3);
    for (u32 i = 0; i < nm; ++i) d.mirrors.push_back(m.below(16));
    g_drained = std::move(d);
  } else {
    g_drained.reset();
  }
  std::vector<u64> due;
  const u32 nd = m.below(3);
  for (u32 i = 0; i < nd; ++i) due.push_back(100 + u64{m.below(16)});
  g_due = std::move(due);
}

void objects(Mix& m, const std::vector<std::shared_ptr<rs::HostTexture>>& hosts) {
  std::vector<te::ObjectUpload> v;
  const u32 n = m.below(3);
  for (u32 i = 0; i < n; ++i) {
    te::ObjectUpload u;
    u.host = hosts[m.below(2)];
    u.buffer = te::ResourceRef::adopt(res());
    u.copies = copies(m);
    v.push_back(std::move(u));
  }
  g_objects = std::move(v);
  std::vector<usize> touch;
  for (const auto& h : hosts) {
    if (m.below(2) == 0) touch.push_back(reinterpret_cast<usize>(h.get()));
  }
  g_touch_tex = std::move(touch);
}

// The Rust's drops, each its fields in order.
void drop_ops(std::vector<mips::Op>& ops) {
  for (mips::Op& op : ops) {
    switch (op.kind) {
      case mips::Op::Kind::Upload:
        op.into.reset();
        op.buffer = te::ResourceRef();
        break;
      case mips::Op::Kind::Copy:
        op.from.reset();
        op.into.reset();
        break;
      case mips::Op::Kind::Shows:
        op.into.reset();
        break;
    }
  }
  ops.clear();
}
void drop_drained(std::optional<te::Drained>& d) {
  if (!d) return;
  for (auto& [handle, h] : d->unbind) h.reset();
  for (te::Upload& u : d->uploads) {
    u.hosted.reset();
    u.from = te::ResourceRef();
  }
  d.reset();
}
void drop_objects(std::vector<te::ObjectUpload>& v) {
  for (te::ObjectUpload& u : v) {
    u.host.reset();
    u.buffer = te::ResourceRef();
  }
  v.clear();
}

void leftovers() {
  std::vector<mips::Op> o = std::move(g_mips);
  g_mips.clear();
  std::optional<te::Drained> d = std::move(g_drained);
  g_drained.reset();
  std::vector<u64> u = std::move(g_due);
  g_due.clear();
  std::vector<te::ObjectUpload> j = std::move(g_objects);
  g_objects.clear();
  say(std::format("left {} {} {} {}", o.size(), d ? 1 : 0, u.size(), j.size()));
  drop_ops(o);
  drop_drained(d);
  drop_objects(j);
}

std::string one_case(Mix& m, u64 c) {
  ho::detail::reset_card_clock();
  ho::detail::reset_card_ready();
  g_next = 1;
  g_calls = {};
  g_shapes.clear();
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
  std::string out = std::format("{}: f{} m{:x} t{}\n", c, finished, mask, now);
  ho::ListPools& p = ho::list_pools();
  if (p.small_lists.size() > 5) {
    std::vector<ho::SmallList> all = std::move(p.small_lists);
    p.small_lists.clear();
    say("trim small");
  }
  std::vector<ho::HostedRef> hosteds;
  for (int i = 0; i < 4; ++i) {
    auto* f = new FakeHosted();
    f->id = next_id();
    f->unmade = m.below(5) == 0;
    if (!f->unmade && m.below(2) == 0) f->tex = res();
    f->ready = m.below(2) == 0;
    static constexpr u32 kRests[3] = {0x400, 0xc0, 0x8c0};
    f->rest = kRests[m.below(3)];
    hosteds.push_back(hosted(f));
  }
  std::vector<std::shared_ptr<rs::HostTexture>> hosts;
  for (int i = 0; i < 2; ++i) {
    auto* f = new FakeHost();
    f->id = next_id();
    f->texture = res();
    f->nb = m.below(3);
    hosts.push_back(host_copy(f));
  }
  const u32 ops = 1 + m.below(5);
  for (u32 i = 0; i < ops; ++i) {
    const u32 op = m.below(5);
    const u64 number = m.below(8);
    say(std::format("op {} {}", op, number));
    if (op == 0) sources(m, hosteds);
    if (op == 1) objects(m, hosts);
    try {
      switch (op) {
        case 0:
        case 4:
          ho::texture_send(host, number);
          break;
        case 1:
          ho::object_send(host, number);
          break;
        case 2: {
          const bool ready = ho::card_ready(host);
          std::string work = "-";
          {
            ho::CardWorkSlot& slot = ho::card_work();
            std::lock_guard lock(slot.mu);
            if (slot.work) work = std::format("work{}", slot.work->taken);
          }
          say(std::format("ready {} {}", ready ? 1 : 0, work));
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
    if (op <= 1) leftovers();
  }
  {
    auto linger = std::move(g_linger);
    g_linger.clear();
    say(std::format("lingering {}", linger.size()));
    for (auto& [handle, h, number] : linger) h.reset();
  }
  say(counts());
  say(pools());
  std::vector<std::move_only_function<void()>> retired = std::move(g_retired);
  g_retired.clear();
  say(std::format("reap {}", retired.size()));
  for (auto& r : retired) r();
  retired.clear();
  for (auto& h : hosteds) h.reset();
  for (auto& h : hosts) h.reset();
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
  const ho::TexSendCalls saved_tex = ho::texsend_calls();
  const ho::HostListCalls saved_list = ho::host_list_calls();
  const ho::PlanCalls saved_plan = ho::plan_calls();
  ho::set_lists_calls(stand_calls());
  ho::set_send_calls(stand_sends());
  ho::set_texsend_calls(stand_texsends());
  ho::HostListCalls hl = saved_list;
  hl.release_list = [](ID3D12GraphicsCommandList* list) { release(list); };
  ho::set_host_list_calls(hl);
  ho::PlanCalls pc = saved_plan;
  pc.release = &release;
  ho::set_plan_calls(pc);
  const u64 finished = ho::retirement().finished.load();
  Mix m{0x4057'15b2ull};
  std::string out;
  for (u64 c = 0; c < n; ++c) out += one_case(m, c);
  // What the pools and CARD_WORK keep is the stand-ins': let go here, unsaid.
  g_mute = true;
  {
    ho::ListPools& p = ho::list_pools();
    std::vector<ho::SmallList> small_lists = std::move(p.small_lists);
    p.small_lists.clear();
    ho::CardWorkSlot& slot = ho::card_work();
    std::lock_guard lock(slot.mu);
    slot.work.reset();
  }
  g_mute = false;
  ho::detail::reset_card_clock();
  ho::detail::reset_card_ready();
  ho::retirement().finished.store(finished);
  ho::set_lists_calls(saved);
  ho::set_send_calls(saved_sends);
  ho::set_texsend_calls(saved_tex);
  ho::set_host_list_calls(saved_list);
  ho::set_plan_calls(saved_plan);
  std::fwrite(out.data(), 1, out.size(), stdout);
  return 0;
}

}  // namespace

int gpu_host_texsends_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-host-texsends") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
