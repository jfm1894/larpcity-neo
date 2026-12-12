// memory.rs's title memory by address (memory.cpp, gpu-host-g6) on stand-in calls: the Rust's two tests of when a
// numbered copy is let go (orphaned); a first ready making the directory and the faults and the heap's run, naming a
// root view's page (directory entry: number then offset), refreshing the copy once per list and declaring its
// writes; no host, no buffer, no slots: none; a page that is not the title's refused, one past the directory; a
// fault noted by a shader numbered the next frame; an idle copy only the table holds let go (retired, its pages
// emptied); forget_heap taking the run again; fill_memory_hooks setting its three entries and keeping the others.
// Every table is put back.
#include "larp/gpu/memory.h"

#include <array>
#include <cstdlib>
#include <format>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/shadow_lookup.h"

using namespace larp;
namespace mem = larp::gpu::memory;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_said;
u64 g_frame = 0;
bool g_no_host = false;
bool g_no_dynamic = false;
int g_next = 1;
std::vector<std::vector<u32>> g_maps;
std::vector<mem::ShadowRef> g_table;
std::set<usize> g_seen;
std::vector<mem::ShadowRef> g_retired;
const mem::HostList* const kList = reinterpret_cast<const mem::HostList*>(usize{0x1000});
const mem::HostHeap* const kHeap = reinterpret_cast<const mem::HostHeap*>(usize{0x2000});

bool said(const std::string& s) {
  for (const std::string& x : g_said) {
    if (x.starts_with(s)) return true;
  }
  return false;
}

std::optional<mem::Mapped> buffer(u64 bytes) {
  g_maps.emplace_back(static_cast<usize>(bytes / 4), 0x5a5a'5a5au);
  return mem::Mapped{std::shared_ptr<void>(reinterpret_cast<void*>(static_cast<usize>(g_next++)), [](void*) {}),
                     reinterpret_cast<u8*>(g_maps.back().data())};
}

mem::MemoryCalls calls() {
  mem::MemoryCalls c;
  c.has_host = [] { return !g_no_host; };
  c.shared_buffer = buffer;
  c.card_mapped_buffer = [](u64) -> std::optional<mem::Mapped> { return std::nullopt; };
  c.gpu_address = [](ID3D12Resource* b) { return u64{0x100000} * reinterpret_cast<usize>(b); };
  c.say = [](mem::Level, const std::string& t) { g_said.push_back(t); };
  c.frame = [] { return g_frame; };
  c.pieces_holds = [](u64, u64) { return false; };
  c.committed = [](u64 at, u64) { return at < (u64{1} << 32); };
  c.find = [](u64 address, u64 len) -> mem::ShadowRef {
    for (const mem::ShadowRef& s : g_table) {
      if (address >= s->start && address + len <= s->start + s->len) return s;
    }
    return nullptr;
  };
  c.writable = [](const mem::ShadowRef&) { return true; };
  c.uploaded = [](const mem::ShadowRef&) { return false; };
  c.refresh = [](const mem::ShadowRef& s, const mem::HostList*, u64 a, u64 l) {
    g_said.push_back(std::format("refresh S{} {:x}+{:x}", s->id, a, l));
  };
  c.gpu_writes = [](const mem::ShadowRef& s, const mem::HostList*, u64 a, u64 l) {
    g_said.push_back(std::format("writes S{} {:x}+{:x}", s->id, a, l));
  };
  c.retire = [](mem::ShadowRef s) { g_retired.push_back(std::move(s)); };
  c.first_use = [](const mem::HostList*, usize key) { return g_seen.insert(key).second; };
  c.keep = [](const mem::HostList*, ID3D12Resource* b) { g_said.push_back(std::format("keep {}", reinterpret_cast<usize>(b))); };
  c.dynamic = [](const mem::HostHeap*, u32 n) -> std::optional<u32> {
    if (g_no_dynamic) return std::nullopt;
    g_said.push_back(std::format("dynamic {}", n));
    return 500;
  };
  c.null_raw_uav_at = [](const mem::HostHeap*, u32 i) { g_said.push_back(std::format("null {}", i)); };
  c.raw_uav_at = [](const mem::HostHeap*, u32 i, ID3D12Resource*, u64 at, u64 len) {
    g_said.push_back(std::format("uav {} {:x}+{:x}", i, at, len));
  };
  return c;
}

mem::ShadowRef copy(u64 id, u64 start, u64 len) {
  auto s = std::make_shared<mem::Shadow>();
  s->id = id;
  s->start = start;
  s->len = len;
  return s;
}

// A fresh table on the stand-ins; the saved calls to put back.
struct Scope {
  mem::MemoryCalls saved = mem::memory_calls();
  Scope() {
    mem::detail::reset();
    mem::set_memory_calls(calls());
    g_said.clear();
    g_frame = 10;
    g_no_host = false;
    g_no_dynamic = false;
    g_next = 1;
    g_table.clear();
    g_seen.clear();
    g_retired.clear();
  }
  ~Scope() {
    mem::detail::reset();
    g_table.clear();
    g_retired.clear();
    g_maps.clear();
    mem::set_memory_calls(saved);
  }
};

}  // namespace

// A numbered copy another holder still has keeps its number however long ago it was named.
TEST(gpu_memory_a_numbered_copy_another_holder_has_keeps_its_number) {
  for (const usize holders : {usize{2}, usize{3}, usize{64}}) {
    CK(!mem::orphaned(holders, 0, 0));
    CK(!mem::orphaned(holders, 0, mem::kIdleFrames));
    CK(!mem::orphaned(holders, 0, u64{0xFFFF'FFFF}));
  }
}

// One only the table holds goes once nothing named it for kIdleFrames frames, and not a frame earlier.
TEST(gpu_memory_a_numbered_copy_only_the_table_holds_goes_once_idle) {
  const u64 used = 100;
  for (u64 now = used; now < used + mem::kIdleFrames; ++now) CK(!mem::orphaned(1, used, now));
  CK(mem::orphaned(1, used, used + mem::kIdleFrames));
  CK(mem::orphaned(1, used, used + 10 * mem::kIdleFrames));
  CK(!mem::orphaned(1, used, used - 1));
}

TEST(gpu_memory_ready_numbers_a_root_view) {
  Scope scope;
  g_table.push_back(copy(7, 0x40'0000, 0x40'0000));
  const std::array<u64, 1> addresses{0x41'2345};
  const std::optional<mem::Ready> r = mem::ready(kList, kHeap, addresses, {}, true);
  REQUIRE(r.has_value());
  CK(r->base == 500);
  // The directory (buffer 1) and the faults (buffer 2), at their GPU addresses.
  CK(r->directory == 0x100000 && r->faults == 0x200000);
  CK(said("title memory by address: the host maps no buffer"));
  CK(said("dynamic 1024") && said("null 500") && said("uav 501 0+400000"));
  CK(said("refresh S7 400000+400000") && said("writes S7 400000+400000"));
  CK(said("keep 1") && said("keep 2"));
  // The page of 0x412345 (page 0x41) shows copy 1 at offset 0x10000.
  const u32* dir = g_maps[0].data();
  CK(dir[0x41 * 2] == 1 && dir[0x41 * 2 + 1] == 0x10000);
  // Every page the copy holds whole: 0x40..0x7f; the next 4 MiB window (0x80..) has no copy.
  CK(dir[0x40 * 2] == 1 && dir[0x7f * 2] == 1 && dir[0x80 * 2] == 0);
  const std::array<u64, 6> h = mem::held();
  CK(h[0] == 1 && h[1] == 0x40'0000 && h[2] == 0);
  // A second call on the same list: nothing brought up to date again, nothing kept again.
  g_said.clear();
  REQUIRE(mem::ready(kList, kHeap, addresses, {}, true).has_value());
  CK(g_said.empty());
}

TEST(gpu_memory_ready_none) {
  Scope scope;
  g_no_host = true;
  CK(!mem::ready(kList, kHeap, {}, {}, false).has_value());
  CK(mem::detail::dump({}) == "  d none");
  g_no_host = false;
  g_no_dynamic = true;
  CK(!mem::ready(kList, kHeap, {}, {}, false).has_value());
  // The table is made all the same; the heap's run is not.
  CK(mem::detail::dump({}).starts_with("  d h0 f10"));
}

TEST(gpu_memory_refused_and_faults) {
  Scope scope;
  g_table.push_back(copy(3, 0x1'0000'0000 - 0x40'0000, 0x40'0000));
  // Past the title's memory (no copy, refused), past the directory, a pair of constants and a 256-byte one.
  const std::array<u64, 2> addresses{u64{5} << 32, u64{1} << 40};
  const std::array<u32, 3> constants{0x10000, 0x1, 0x0100'0000};
  REQUIRE(mem::ready(kList, kHeap, addresses, constants, false).has_value());
  // Refused: the two pages of the address (it and the window after), the pair's two, the 256-byte one's (its
  // window after is the pair's).
  CK(mem::detail::dump({}).find(" r5 ") != std::string::npos);
  CK(mem::held()[0] == 0);
  // A shader noted a fault on a page of copy 3: numbered the next frame.
  u32* faults = mem::detail::faults_data();
  REQUIRE(faults != nullptr);
  faults[7] = static_cast<u32>((0x1'0000'0000 - 0x10000) >> 16);
  g_frame += 1;
  REQUIRE(mem::ready(kList, kHeap, {}, {}, false).has_value());
  CK(faults[7] == 0);
  CK(said("title memory by address: shaders touched pages that had no copy"));
  CK(mem::held()[0] == 1);
}

TEST(gpu_memory_orphans_let_go) {
  Scope scope;
#ifdef _WIN32
  _putenv_s("LARP_MEMORY_ORPHANS", "1");
#else
  setenv("LARP_MEMORY_ORPHANS", "1", 1);
#endif
  mem::detail::reset_orphans_switch();
  g_table.push_back(copy(9, 0x80'0000, 0x40'0000));
  const std::array<u64, 1> addresses{0x80'0000};
  REQUIRE(mem::ready(kList, kHeap, addresses, {}, false).has_value());
  CK(mem::held()[0] == 1);
  // The title's buffer went: only the table holds the copy. Not let go before it is idle.
  g_table.clear();
  g_frame += mem::kIdleFrames - 1;
  REQUIRE(mem::ready(kList, kHeap, {}, {}, false).has_value());
  CK(g_retired.empty());
  g_frame += 1;
  const std::array<u64, 6> before = mem::held();
  REQUIRE(mem::ready(kList, kHeap, {}, {}, false).has_value());
  REQUIRE(g_retired.size() == 1);
  CK(g_retired[0]->id == 9);
  CK(mem::held()[0] == 0 && mem::held()[4] == before[4] + 1);
  CK(g_maps[0][0x80 * 2] == 0 && g_maps[0][0x80 * 2 + 1] == 0);
  // Its slot shows the null view from the next look on.
  CK(said("null 501"));
#ifdef _WIN32
  _putenv_s("LARP_MEMORY_ORPHANS", "");
#else
  unsetenv("LARP_MEMORY_ORPHANS");
#endif
  mem::detail::reset_orphans_switch();
}

TEST(gpu_memory_forget_heap) {
  Scope scope;
  REQUIRE(mem::ready(kList, kHeap, {}, {}, false).has_value());
  g_said.clear();
  REQUIRE(mem::ready(kList, kHeap, {}, {}, false).has_value());
  CK(!said("dynamic"));
  mem::forget_heap(kHeap);
  REQUIRE(mem::ready(kList, kHeap, {}, {}, false).has_value());
  CK(said("dynamic 1024"));
}

TEST(gpu_memory_fill_hooks) {
  const larp::gpu::draw::DrawHooks draw = larp::gpu::draw::draw_hooks();
  const larp::gpu::shadow::LookupHooks lookup = larp::gpu::shadow::lookup_hooks();
  const larp::gpu::descriptor::DescriptorHooks descriptor = larp::gpu::descriptor::descriptor_hooks();
  mem::fill_memory_hooks();
  CK(larp::gpu::draw::draw_hooks().memory_ready != nullptr);
  CK(larp::gpu::shadow::lookup_hooks().memory_held != nullptr);
  CK(larp::gpu::descriptor::descriptor_hooks().memory_forget_heap != nullptr);
  // The other entries kept.
  CK(larp::gpu::draw::draw_hooks().view_address == draw.view_address);
  CK(larp::gpu::shadow::lookup_hooks().shared_buffer == lookup.shared_buffer);
  CK(larp::gpu::descriptor::descriptor_hooks().draw_forget_heap == descriptor.draw_forget_heap);
  larp::gpu::draw::set_draw_hooks(draw);
  larp::gpu::shadow::set_lookup_hooks(lookup);
  larp::gpu::descriptor::set_descriptor_hooks(descriptor);
}
