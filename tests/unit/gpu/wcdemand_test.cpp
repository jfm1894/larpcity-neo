// wcdemand (gpu-host-g5) on stand-in calls: nothing before arm and reserved; an allocation's pages committed, a
// refused commit counted; a free giving back only the pages no live neighbour shares; the access handler committing
// a page of the heap (and leaving other exceptions, other addresses and execute accesses to the search); figures per
// frame; fill_wcdemand_hooks setting hostmem's entry and keeping the others. Every table is put back.
#include "larp/gpu/wcdemand.h"

#include <format>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/hostmem.h"

using namespace larp;
namespace wc = larp::gpu::wcdemand;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_said;
bool g_fail = false;
u64 g_clock = 0;
u64 g_frames = 0;
int g_handlers = 0;

wc::WcCalls calls() {
  wc::WcCalls c;
  c.commit = [](uptr at, usize len, u32) {
    g_said.push_back(std::format("c {:x}+{:x}", at, len));
    return !g_fail;
  };
  c.decommit = [](uptr at, usize len) { g_said.push_back(std::format("d {:x}+{:x}", at, len)); };
  c.now_ns = [] { return g_clock += 500'000; };
  c.presented = [] { return g_frames; };
  c.is_wc_heap = [](u32 kind, u64, u32) { return kind == 2; };
  c.add_handler = [] { ++g_handlers; };
  c.last_error = []() -> std::string { return "refused"; };
  c.say = [](wc::Level level, const std::string& text) {
    g_said.push_back(std::string(level == wc::Level::Error ? "E " : "W ") + text.substr(0, 20));
  };
  return c;
}

struct Scope {
  wc::WcCalls saved = wc::wc_calls();
  Scope() {
    wc::set_wc_calls(calls());
    wc::detail::reset();
    g_said.clear();
    g_fail = false;
    g_frames = 0;
  }
  ~Scope() {
    wc::detail::reset();
    wc::set_wc_calls(saved);
  }
};

std::string said() {
  std::string t;
  for (const std::string& s : g_said) t += s + ";";
  g_said.clear();
  return t;
}

constexpr uptr kA = 0x77;
constexpr uptr kBase = 0x1000'0000;

}  // namespace

TEST(gpu_wcdemand_off_until_armed_and_reserved) {
  Scope scope;
  CK(!wc::on_demand(2, 0, 0));
  wc::allocated(kA, kBase + 0x10, 0x20);
  CK(said().empty() && !wc::figures().has_value());
  wc::arm(kA);
  CK(wc::on_demand(2, 0, 0) && !wc::on_demand(1, 0, 0));
  wc::allocated(kA, kBase + 0x10, 0x20);
  CK(said().empty());
  wc::reserved(kBase, 0x100'0000, 0x404);
  CK(g_handlers == 1);
  const int handlers = g_handlers;
  wc::reserved(kBase, 0x100'0000, 0x404);
  CK(g_handlers == handlers);
  // Another allocator, address 0, outside the heap: nothing.
  wc::allocated(kA + 1, kBase + 0x10, 0x20);
  wc::allocated(kA, 0, 0x20);
  wc::allocated(kA, kBase + 0x100'0000, 0x20);
  CK(said().empty());
}

TEST(gpu_wcdemand_commits_and_gives_back) {
  Scope scope;
  wc::arm(kA);
  wc::reserved(kBase, 0x100'0000, 0x404);
  wc::allocated(kA, kBase + 0x800, 0x1000);  // pages 0 and 1
  wc::allocated(kA, kBase + 0x1800, 0x2000);  // pages 1, 2 and 3
  wc::allocated(kA, kBase + 0x5000, 0);  // one byte: page 5
  CK(said() == "c 10000000+2000;c 10001000+3000;c 10005000+1000;");
  CK(wc::detail::live_count() == 3 && wc::detail::live_at(1) == kBase + 0x1800);
  // Page 1 shared with the first: only 2 and 3 given back.
  wc::freeing(kA, kBase + 0x1800);
  CK(said() == "d 10002000+2000;");
  // Freed twice, or never handed out: nothing.
  wc::freeing(kA, kBase + 0x1800);
  wc::freeing(kA, kBase + 0x1900);
  CK(said().empty());
  wc::freeing(kA, kBase + 0x800);
  CK(said() == "d 10000000+2000;");
  const std::optional<wc::Figures> f = wc::figures();
  REQUIRE(f.has_value());
  CK(f->counts[0] == 0x1000 && f->counts[1] == 0x6000 && f->counts[2] == 0 && f->counts[3] == 0);
  // Three commits and two decommits of 0.5 ms each, over one frame (none presented: one).
  CK(f->a_frame[0] == 3 && f->a_frame[1] == 1.5 && f->a_frame[2] == 2 && f->a_frame[3] == 1.0);
  g_frames = 4;
  const std::optional<wc::Figures> g = wc::figures();
  CK(g->a_frame[0] == 0 && g->a_frame[2] == 0);
}

TEST(gpu_wcdemand_refused_commit) {
  Scope scope;
  wc::arm(kA);
  wc::reserved(kBase, 0x100'0000, 0x404);
  g_fail = true;
  wc::allocated(kA, kBase, 0x10);
  CK(said() == "c 10000000+1000;E write-combined heap:;");
  CK(wc::figures()->counts[3] == 1 && wc::figures()->counts[0] == 0);
  // Still live: its free gives the page back.
  g_fail = false;
  wc::freeing(kA, kBase);
  CK(said() == "d 10000000+1000;");
}

TEST(gpu_wcdemand_access_handler) {
  Scope scope;
  constexpr i32 kAv = static_cast<i32>(0xC000'0005u);
  CK(!wc::outside_access(kAv, 2, 1, kBase + 0x10, 0));
  wc::arm(kA);
  wc::reserved(kBase, 0x100'0000, 0x404);
  CK(!wc::outside_access(static_cast<i32>(0xC000'001Du), 2, 1, kBase + 0x10, 0));
  CK(!wc::outside_access(kAv, 1, 1, kBase + 0x10, 0));
  CK(!wc::outside_access(kAv, 2, 8, kBase + 0x10, 0));
  CK(!wc::outside_access(kAv, 2, 0, kBase - 1, 0));
  CK(said().empty());
  for (int i = 0; i < 9; ++i) CK(wc::outside_access(kAv, 2, 0, kBase + 0x2345, 0x1400));
  // Said for the first eight.
  CK(g_said.size() == 17 && g_said[0] == "c 10002000+1000" && g_said[1] == "W write-combined heap:" &&
     g_said[16] == "c 10002000+1000");
  g_said.clear();
  CK(wc::figures()->counts[2] == 9);
  g_fail = true;
  CK(!wc::outside_access(kAv, 2, 1, kBase + 0x10, 0));
}

TEST(gpu_wcdemand_fill_hooks) {
  const gpu::hostmem::HostmemHooks saved = gpu::hostmem::hostmem_hooks();
  wc::fill_wcdemand_hooks();
  CK(gpu::hostmem::hostmem_hooks().wcdemand_figures != nullptr);
  CK(gpu::hostmem::hostmem_hooks().host_device == saved.host_device);
  CK(gpu::hostmem::hostmem_hooks().i18n_lookup == saved.i18n_lookup);
  {
    Scope scope;
    gpu::hostmem::WcDemand d;
    CK(!gpu::hostmem::hostmem_hooks().wcdemand_figures(&d));
    wc::arm(kA);
    wc::reserved(kBase, 0x100'0000, 0x404);
    wc::allocated(kA, kBase, 0x10);
    CK(gpu::hostmem::hostmem_hooks().wcdemand_figures(&d) && d.counts[0] == 0x1000 && d.a_frame[0] == 1);
  }
  gpu::hostmem::set_hostmem_hooks(saved);
}
