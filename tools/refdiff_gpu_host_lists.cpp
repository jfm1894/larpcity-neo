// refdiff gpu-host-lists (gpu-host-15a): host.rs's lists of the host (host_lists.cpp: new_list, new_closed_list,
// own_pair, closed_list, prelude_list, card_clock, small_list, sync_list, keep_small, keep_copy) against the Rust's
// lines verbatim on stand-ins (seed 0x4057_015a). D3D12 objects are counted fakes that say "free X" when their last
// reference goes; every call that can fail says itself and fails where the case's mask says (kind * 4 + the nth
// call of the kind, at most 3) with HRESULT 0x8abc0000 + kind * 16 + nth; leases say closed and back; the card's
// clock is made again in each case (its threads said, never run). Per case: a mask, FINISHED, the pools trimmed
// past five, a host of fakes, 1-6 ops; LISTS and both pools said after. Never two draws in one expression.
#include "larp/gpu/host_lists.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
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
std::array<u32, 12> g_calls{};
u32 g_next = 1;

void say(std::string s) {
  g_said += s;
  g_said += '\n';
}
u32 next_id() { return g_next++; }

constexpr usize kAlloc = 0, kList = 1, kClose = 2, kCreate = 3, kClosed = 4, kOpen = 5, kCast7 = 6, kCastCl = 7,
                kFence = 8, kSpawn = 9, kSync = 10;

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

std::string pools() {
  ho::ListPools& p = ho::list_pools();
  std::string s = "small:";
  for (const ho::SmallList& e : p.small_lists) {
    s += std::format(" {}/{}/{}", e.number, e.lease ? std::to_string(static_cast<Lease*>(e.lease.get())->id) : "-",
                     name(e.list.get()));
    for (const auto& c : e.held) s += std::format(",c{}", reinterpret_cast<usize>(c.get()));
  }
  s += " copy:";
  for (const ho::CopyList& e : p.copy_lists) {
    s += std::format(" {}/{}/{}", e.number, e.lease ? std::to_string(static_cast<Lease*>(e.lease.get())->id) : "-",
                     name(e.list.get()));
  }
  return s;
}

// A stand-in host copy: its id as its pointer, said when let go.
std::shared_ptr<sh::Shadow> shadow(u32 id) {
  return std::shared_ptr<sh::Shadow>(reinterpret_cast<sh::Shadow*>(static_cast<usize>(id)),
                                     [id](sh::Shadow*) { say(std::format("free c{}", id)); });
}

std::string one_case(Mix& m, u64 c) {
  ho::detail::reset_card_clock();
  g_next = 1;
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
  std::string out = std::format("{}: f{} m{:x}\n", c, finished, mask);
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
  ho::Host host;
  host.device = as<ID3D12Device>(fake("D"));
  host.fences[0] = fake("F");
  host.fences[1] = fake("F");
  const u32 ops = 1 + m.below(6);
  for (u32 i = 0; i < ops; ++i) {
    const u32 op = m.below(10);
    say(std::format("op {}", op));
    switch (op) {
      case 0:
      case 1: {
        auto r = op == 0 ? ho::new_list(host) : ho::new_closed_list(host);
        if (r) {
          say(std::format("list {} dirty {}", name((*r)->list), (*r)->dirty.load() ? 1 : 0));
          r->reset();
        } else {
          say("list err " + ho::error_text(r.error()));
        }
        break;
      }
      case 2: {
        auto pair = ho::own_pair(host);
        if (pair) {
          say(std::format("pair {} {}", name(pair->first.get()), name(pair->second.get())));
          // The Rust's tuple: the allocator first.
          pair->first.reset();
          pair->second.reset();
        } else {
          say("pair none");
        }
        break;
      }
      case 3:
      case 4: {
        ho::ListRef l;
        if (op == 3) {
          const usize kind = m.below(2);
          l = ho::closed_list(host, kind);
        } else {
          l = ho::prelude_list(host);
        }
        say(l ? "closed " + name(l.get()) : std::string("closed none"));
        break;
      }
      case 5: {
        ho::CardClock* k = ho::card_clock(host);
        if (k != nullptr) {
          say(std::format("clock {} {} host {} {}", name(k->fences[0]), name(k->fences[1]), name(k->host[0]),
                          name(k->host[1])));
        } else {
          say("clock none");
        }
        break;
      }
      case 6: {
        auto s = ho::small_list(host);
        if (!s) {
          say("small none");
          break;
        }
        say(std::format("small {} lease {}", name(s->list.get()), static_cast<Lease*>(s->lease.get())->id));
        if (m.below(3) == 0) {
          s->lease.reset();
          s->list.reset();
        } else {
          const u64 number = m.below(8);
          const u32 k = m.below(3);
          std::vector<std::shared_ptr<sh::Shadow>> held;
          for (u32 j = 0; j < k; ++j) held.push_back(shadow(next_id()));
          ho::keep_small(number, std::move(*s), std::move(held));
        }
        break;
      }
      case 7: {
        const u64 number = m.below(8);
        ID3D12CommandList* l = ho::sync_list(host, number);
        if (l != nullptr) {
          say("sync " + name(l));
          release(l);
        } else {
          say("sync none");
        }
        break;
      }
      case 8: {
        const u64 number = m.below(8);
        auto made = ho::lists_calls().create(1, host.device);
        if (made) {
          ho::Small s;
          s.lease = std::move(made->first);
          s.list = ho::ListRef(made->second);
          ho::keep_copy(number, std::move(s));
        }
        break;
      }
      default: {
        const u64 f = m.below(8);
        ho::retirement().finished.store(f);
        say(std::format("finished {}", f));
        break;
      }
    }
  }
  const auto& lists = ho::report_counters().lists;
  say(std::format("lists {} {} {} {}", lists[0].load(), lists[1].load(), lists[2].load(), lists[3].load()));
  say(pools());
  release(std::exchange(host.device, nullptr));
  release(std::exchange(host.fences[0], nullptr));
  release(std::exchange(host.fences[1], nullptr));
  out += g_said;
  g_said.clear();
  return out;
}

int cases(u64 n) {
  const ho::ListsCalls saved = ho::lists_calls();
  const ho::HostListCalls saved_list = ho::host_list_calls();
  const ho::PlanCalls saved_plan = ho::plan_calls();
  ho::set_lists_calls(stand_calls());
  ho::HostListCalls hl = saved_list;
  hl.release_list = [](ID3D12GraphicsCommandList* list) { release(list); };
  ho::set_host_list_calls(hl);
  ho::PlanCalls pc = saved_plan;
  pc.release = &release;
  ho::set_plan_calls(pc);
  const u64 finished = ho::retirement().finished.load();
  Mix m{0x4057'015aull};
  std::string out;
  for (u64 c = 0; c < n; ++c) out += one_case(m, c);
  // What the pools keep is the stand-ins': let go here, unsaid.
  {
    ho::ListPools& p = ho::list_pools();
    std::vector<ho::SmallList> small_lists = std::move(p.small_lists);
    std::vector<ho::CopyList> copy_lists = std::move(p.copy_lists);
    p.small_lists.clear();
    p.copy_lists.clear();
  }
  ho::detail::reset_card_clock();
  ho::retirement().finished.store(finished);
  ho::set_lists_calls(saved);
  ho::set_host_list_calls(saved_list);
  ho::set_plan_calls(saved_plan);
  std::fwrite(out.data(), 1, out.size(), stdout);
  return 0;
}

}  // namespace

int gpu_host_lists_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-host-lists") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
