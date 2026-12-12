// `refdiff gpu-host-defer <n>` (the Rust side: rd/mk_defer.py's, host.rs 4783-5018 and HostList's deferral verbatim on
// stand-ins, with the same driver): host_defer.cpp's Deferred and a list's deferral. Per case 1-2 lists, pools of 1-4
// host copies, 1-3 buffer objects, 1-3 host textures and 1-4 objects to keep, 1-28 calls (1-150 in one case of eight,
// a quarter of their clears done), each said with its answer: defer_copy, defer_refresh, defer_exact (small address
// and length sets, so ranges repeat), defer_gpu_write, defer_read_back, defer_write, end_at_write, ends_at_write,
// note_open_use, take_open_uses, hold_copy, keep (keep and keep_resource), first, hold, first_use, defer, defer_host,
// defer_host_read, hold_upload, note_wrote, wrote (sorted), deferred_empty, a submission (each step said, its work
// run), a dump and the clear (HostList::release); at the end each list dumped, the counts, the lists dropped in order,
// the counts. Host copies, objects and textures are shared_ptrs aliasing an owner (never dereferenced); resources and
// kept objects are counted boxes numbered across cases that say when they are freed; held things and steps' work are
// tokens that say when they go. Never two draws of the Mix in one expression.
#include "larp/gpu/host_defer.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_scratch.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace larp;

namespace {

namespace gp = larp::gpu;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;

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
void say(std::string s) {
  g_out += s;
  g_out += '\n';
}

// ---- resources and kept objects: counted boxes ----
struct Res {
  usize id;
  usize refs;
};
usize g_next = 1;
Res* res(ID3D12Resource* r) { return reinterpret_cast<Res*>(r); }
Res* res(IUnknown* r) { return reinterpret_cast<Res*>(r); }
Res* made() { return new Res{g_next++, 1}; }
ID3D12Resource* as_resource(Res* r) { return reinterpret_cast<ID3D12Resource*>(r); }
void add_ref(Res* r) { r->refs += 1; }
void release(Res* r) {
  r->refs -= 1;
  if (r->refs == 0) {
    say(std::format("free b{}", r->id));
    delete r;
  }
}

// ---- host copies, buffer objects, host textures: an id by address ----
constexpr usize kShadowBase = 0x5000'0000;
constexpr usize kObjectBase = 0x6000'0000;
constexpr usize kTextureBase = 0x7000'0000;
template <class T>
std::shared_ptr<T> stand(usize base, usize id) {
  const auto owner = std::make_shared<int>(0);
  return std::shared_ptr<T>(owner, reinterpret_cast<T*>(base + id * 0x40));
}
template <class T>
usize id_of(const std::shared_ptr<T>& p, usize base) {
  return (reinterpret_cast<usize>(p.get()) - base) / 0x40;
}

// ---- tokens: held things and steps' work say when they go ----
struct Tok {
  char c;
  u64 n;
  Tok(char c_, u64 n_) : c(c_), n(n_) {}
  Tok(Tok&& o) noexcept : c(o.c), n(std::exchange(o.n, 0)) {}
  Tok(const Tok&) = delete;
  Tok& operator=(const Tok&) = delete;
  Tok& operator=(Tok&&) = delete;
  ~Tok() {
    if (n != 0) say(std::format("drop {}{}", c, n));
  }
};
std::move_only_function<void()> step_work(char c, u64 n) {
  return [t = Tok(c, n)] { say(std::format("work {}{}", t.c, t.n)); };
}

void install() {
  ho::ScratchCalls c;
  c.add_ref = [](ID3D12Resource* r) { add_ref(res(r)); };
  c.release = [](ID3D12Resource* r) { release(res(r)); };
  ho::set_scratch_calls(c);
  ho::DeferCalls d;
  d.add_ref = [](IUnknown* o) { add_ref(res(o)); };
  d.release = [](IUnknown* o) { release(res(o)); };
  ho::set_defer_calls(d);
}

std::string step_text(const ho::Step& s) {
  using K = ho::Step::Kind;
  switch (s.kind) {
    case K::Copy: return std::format("copy {:#x} {:#x} {} {}", s.dst, s.src, s.len, static_cast<int>(s.from));
    case K::Fill: return std::format("fill {:#x} {:#x} {} {}", s.dst, s.src, s.len, static_cast<int>(s.from));
    case K::Refresh:
      return std::format("refresh c{} {:#x} {:#x} {}", id_of(s.copy, kShadowBase), s.src, s.len, s.ask);
    case K::Run: return "run";
    case K::Host: return "host";
    case K::HostRead: return std::format("host_read {:#x} {}", s.src, s.len);
    case K::GpuWrite: return std::format("gpu_write c{} {:#x} {:#x}", id_of(s.copy, kShadowBase), s.src, s.len);
    case K::Exact:
      return std::format("exact c{} {:#x} {:#x} {}", id_of(s.copy, kShadowBase), s.src, s.len, s.ask);
  }
  return "?";
}

std::string joined(const std::vector<std::string>& v) {
  std::string s;
  for (usize i = 0; i < v.size(); ++i) {
    if (i != 0) s += ' ';
    s += v[i];
  }
  return s;
}

std::string dump(usize j, const ls::HostList& l) {
  const u64 epoch = l.refresh_key().second;
  std::lock_guard lock(l.deferred_mu);
  const ho::Deferred& d = l.deferred;
  std::vector<std::string> kept, writes, backs, open;
  for (IUnknown* k : d.kept) kept.push_back(std::format("b{}", res(k)->id));
  for (const ho::DeferredWrite& w : d.writes)
    writes.push_back(std::format("{:#x}:{}:{:#x}:{}", w.dst, static_cast<int>(w.what.kind), w.what.value, w.bytes));
  for (const ho::Back& b : d.backs)
    backs.push_back(std::format("b{}:{:#x}:{}/{}/{}", res(b.buffer)->id, b.dst, b.rows[0], b.rows[1], b.rows[2]));
  for (const auto& o : d.open_uses) open.push_back(std::format("o{}", id_of(o, kObjectBase)));
  return std::format(
      "l{} dump steps {} uploads {} {:#x} kept [{}] ids {} copies {} held {} refreshed {} textures {} writes [{}] "
      "backs [{}] wrote {} zeroed {} indirect {:#x} open [{}] end {} epoch {}",
      j, d.copies.size(), d.uploads.size(), d.upload_bytes, joined(kept), d.kept_ids.size(), d.copies_held.size(),
      d.held.size(), d.refreshed.size(), d.textures.size(), joined(writes), joined(backs), d.wrote.size(),
      d.budget_zeroed, d.indirect_used, joined(open), d.ends_at_write, epoch);
}

struct Pools {
  std::vector<std::shared_ptr<gp::shadow::Shadow>> shadows;
  std::vector<std::shared_ptr<gp::bufobj::Object>> objects;
  std::vector<std::shared_ptr<gp::resource::HostTexture>> textures;
  std::vector<Res*> keeps;
};

std::string counts(const Pools& p) {
  std::vector<std::string> c, o, t, k;
  for (const auto& s : p.shadows) c.push_back(std::to_string(s.use_count()));
  for (const auto& s : p.objects) o.push_back(std::to_string(s.use_count()));
  for (const auto& s : p.textures) t.push_back(std::to_string(s.use_count()));
  for (const Res* r : p.keeps) k.push_back(std::to_string(r->refs));
  const auto& alive = ho::report_counters().alive;
  return std::format("alive {} {:#x} c [{}] o [{}] t [{}] k [{}]", alive[6].load(), alive[7].load(), joined(c),
                     joined(o), joined(t), joined(k));
}

void one(Mix& m, const ls::HostList& l, usize j, const Pools& p, u64& tok, bool big) {
  const u32 k = m.below(32);
  if (k <= 1) {
    const usize dst = 0x1000 + 0x10 * static_cast<usize>(m.below(256));
    const usize src = 0x9000 + 0x10 * static_cast<usize>(m.below(256));
    const usize len = m.below(512);
    const u32 from = m.below(6);
    l.defer_copy(reinterpret_cast<u8*>(dst), reinterpret_cast<const u8*>(src), len, static_cast<ls::StepFrom>(from));
    say(std::format("l{} copy {:#x} {:#x} {} {}", j, dst, src, len, from));
  } else if (k <= 7) {
    const usize s = m.below(static_cast<u32>(p.shadows.size()));
    const usize a = 0x100 * static_cast<usize>(m.below(4));
    const usize n = 0x40 * static_cast<usize>(1 + m.below(2));
    const u32 ask = m.below(1000);
    std::string_view what;
    if (k <= 4) {
      l.defer_refresh(p.shadows[s], a, n, ask);
      what = "refresh";
    } else if (k <= 6) {
      l.defer_exact(p.shadows[s], a, n, ask);
      what = "exact";
    } else {
      l.defer_gpu_write(p.shadows[s], a, n);
      what = "gpu_write";
    }
    say(std::format("l{} {} c{} {:#x} {:#x} {}", j, what, s, a, n, ask));
  } else if (k == 8) {
    Res* b = made();
    const usize id = b->id;
    const usize dst = 0x20000 + 0x100 * static_cast<usize>(m.below(64));
    const usize r0 = m.below(4096);
    const usize r1 = m.below(64);
    const usize r2 = m.below(8192);
    l.defer_read_back(as_resource(b), reinterpret_cast<u8*>(dst), {r0, r1, r2});
    say(std::format("l{} read_back b{} {:#x} {} {} {}", j, id, dst, r0, r1, r2));
  } else if (k == 9) {
    const usize dst = 0x30000 + 8 * static_cast<usize>(m.below(64));
    const u32 kind = m.below(7);
    const u64 value = m.next();
    const usize bytes = m.below(2) == 0 ? 4 : 8;
    l.defer_write(reinterpret_cast<u8*>(dst), gp::queue::Written{static_cast<gp::queue::Written::Kind>(kind), value},
                  bytes);
    say(std::format("l{} write {:#x} {} {:#x} {}", j, dst, kind, value, bytes));
  } else if (k == 10) {
    l.end_at_write();
    say(std::format("l{} end_at_write", j));
  } else if (k == 11) {
    say(std::format("l{} ends_at_write {}", j, l.ends_at_write()));
  } else if (k <= 13) {
    const usize o = m.below(static_cast<u32>(p.objects.size()));
    const bool first = l.note_open_use(p.objects[o]);
    say(std::format("l{} open_use o{} {}", j, o, first));
  } else if (k == 14) {
    const auto taken = l.take_open_uses();
    std::vector<std::string> ids;
    for (const auto& o : taken) ids.push_back(std::format("o{}", id_of(o, kObjectBase)));
    say(std::format("l{} take_open_uses [{}]", j, joined(ids)));
  } else if (k <= 16) {
    const usize s = m.below(static_cast<u32>(p.shadows.size()));
    const bool first = l.hold_copy(p.shadows[s]);
    say(std::format("l{} hold_copy c{} {}", j, s, first));
  } else if (k <= 18) {
    const usize x = m.below(static_cast<u32>(p.keeps.size()));
    // Both of the list's ways in: an object, and a resource (the one interface pointer).
    if (k == 17) {
      l.keep(reinterpret_cast<IUnknown*>(p.keeps[x]));
    } else {
      l.keep_resource(as_resource(p.keeps[x]));
    }
    say(std::format("l{} keep b{}", j, p.keeps[x]->id));
  } else if (k == 19) {
    const u32 sel = m.below(2);
    if (sel == 0) {
      const usize x = m.below(static_cast<u32>(p.keeps.size()));
      const bool first = l.first(reinterpret_cast<usize>(p.keeps[x]));
      say(std::format("l{} first b{} {}", j, p.keeps[x]->id, first));
    } else {
      const usize id = 1 + static_cast<usize>(m.below(8));
      const bool first = l.first(id);
      say(std::format("l{} first {} {}", j, id, first));
    }
  } else if (k == 20) {
    tok += 1;
    l.hold(std::make_shared<Tok>('h', tok));
    say(std::format("l{} hold h{}", j, tok));
  } else if (k == 21) {
    const usize key = m.below(8);
    const bool first = l.first_use(key);
    say(std::format("l{} first_use {} {}", j, key, first));
  } else if (k == 22) {
    tok += 1;
    l.defer(step_work('s', tok));
    say(std::format("l{} defer s{}", j, tok));
  } else if (k == 23) {
    tok += 1;
    l.defer_host(step_work('s', tok));
    say(std::format("l{} defer_host s{}", j, tok));
  } else if (k == 24) {
    const usize src = 0x9000 + 0x10 * static_cast<usize>(m.below(256));
    const usize len = m.below(4096);
    tok += 1;
    l.defer_host_read(reinterpret_cast<const u8*>(src), len, step_work('s', tok));
    say(std::format("l{} defer_host_read {:#x} {} s{}", j, src, len, tok));
  } else if (k == 25) {
    Res* b = made();
    const usize id = b->id;
    const u64 size = m.below(1 << 20);
    {
      std::lock_guard lock(l.deferred_mu);
      l.deferred.hold_upload(as_resource(b), size);
    }
    say(std::format("l{} upload b{} {:#x}", j, id, size));
  } else if (k == 26) {
    const usize r = 1 + static_cast<usize>(m.below(6));
    const usize t = m.below(static_cast<u32>(p.textures.size()));
    l.note_wrote(r, p.textures[t]);
    say(std::format("l{} note_wrote {} t{}", j, r, t));
  } else if (k == 27) {
    std::vector<std::pair<usize, usize>> w;
    for (const auto& [r, t] : l.wrote()) w.emplace_back(r, id_of(t, kTextureBase));
    std::sort(w.begin(), w.end());
    std::vector<std::string> s;
    for (const auto& [r, t] : w) s.push_back(std::format("{}:t{}", r, t));
    say(std::format("l{} wrote [{}]", j, joined(s)));
  } else if (k == 28) {
    say(std::format("l{} empty {}", j, l.deferred_empty()));
  } else if (k == 29) {
    std::lock_guard lock(l.deferred_mu);
    say(std::format("l{} submit {}", j, l.deferred.copies.size()));
    for (ho::Step& s : l.deferred.copies) {
      say(std::format("l{} step {}", j, step_text(s)));
      using K = ho::Step::Kind;
      if (s.kind == K::Run || s.kind == K::Host || s.kind == K::HostRead) s.work();
    }
  } else if (k == 30) {
    say(dump(j, l));
  } else {
    if (!big || m.below(4) == 0) {
      say(std::format("l{} clear", j));
      l.release();
    } else {
      say(std::format("l{} no clear", j));
    }
  }
}

}  // namespace

int gpu_host_defer_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-defer") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  install();
  Mix m{0x4057'9b1d};
  std::string all;
  for (u64 i = 0; i < n; ++i) {
    say(std::format("case {}", i));
    const u32 lists_n = 1 + m.below(2);
    const usize shadows_n = 1 + static_cast<usize>(m.below(4));
    const usize objects_n = 1 + static_cast<usize>(m.below(3));
    const usize textures_n = 1 + static_cast<usize>(m.below(3));
    const usize keeps_n = 1 + static_cast<usize>(m.below(4));
    auto p = std::make_unique<Pools>();
    for (usize id = 0; id < shadows_n; ++id) p->shadows.push_back(stand<gp::shadow::Shadow>(kShadowBase, id));
    for (usize id = 0; id < objects_n; ++id) p->objects.push_back(stand<gp::bufobj::Object>(kObjectBase, id));
    for (usize id = 0; id < textures_n; ++id)
      p->textures.push_back(stand<gp::resource::HostTexture>(kTextureBase, id));
    for (usize id = 0; id < keeps_n; ++id) p->keeps.push_back(made());
    std::vector<std::unique_ptr<ls::HostList>> lists;
    for (u32 j = 0; j < lists_n; ++j) lists.push_back(std::make_unique<ls::HostList>());
    const bool big = m.below(8) == 0;
    u32 ops = 0;
    if (big) {
      ops = 1 + m.below(150);
    } else {
      ops = 1 + m.below(28);
    }
    u64 tok = 0;
    for (u32 o = 0; o < ops; ++o) {
      const usize j = m.below(lists_n);
      one(m, *lists[j], j, *p, tok, big);
    }
    for (usize j = 0; j < lists.size(); ++j) say(dump(j, *lists[j]));
    say(counts(*p));
    for (usize j = 0; j < lists.size(); ++j) {
      say(std::format("drop l{}", j));
      lists[j].reset();
    }
    say(counts(*p));
    // The pools go in the Rust's field order, each in its order.
    p->shadows.clear();
    p->objects.clear();
    p->textures.clear();
    for (Res* r : p->keeps) release(r);
    p.reset();
    all += g_out;
    g_out.clear();
    if (all.size() > (usize{1} << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::fwrite(all.data(), 1, all.size(), stdout);
  return 0;
}
