// host.rs's lists' scratch and budget (host_scratch.cpp, gpu-host-9a): Spare keeps the last given of a size and
// refuses past its most; a list's scratch is placed front to back in a small first chunk, then 4 MiB ones, larger asks
// in buffers of their own held as uploads, and its chunks go to the spare ones at its clear and come back; the budget
// zeroes the card's copy in the list and copies its notes out at the close, its step takes the notes; the indirect
// slots follow each other and a grown buffer keeps the old one. On stand-ins; every table is put back.
#include "larp/gpu/host_scratch.h"

#include <format>
#include <functional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_report.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Box {
  u64 gpu;
  int refs;
  std::vector<u32> mem;
};
std::vector<std::string> g_said;
std::vector<std::function<void()>> g_steps;
std::vector<ID3D12Resource*> g_kept;
bool g_card = false;
bool g_list2 = true;
u64 g_gpu = 1;

Box* box(ID3D12Resource* r) { return reinterpret_cast<Box*>(r); }
std::pair<ID3D12Resource*, u8*> make() {
  Box* b = new Box{(g_gpu++) << 32, 1, std::vector<u32>(64, 0)};
  return {reinterpret_cast<ID3D12Resource*>(b), reinterpret_cast<u8*>(b->mem.data())};
}

void install() {
  g_said.clear();
  g_steps.clear();
  g_kept.clear();
  ho::ScratchCalls c;
  c.host_present = [] { return true; };
  c.card_mapped_buffer = [](u64) -> std::optional<std::pair<ID3D12Resource*, u8*>> {
    if (!g_card) return std::nullopt;
    return make();
  };
  c.upload_buffer = [](gpu::hostmem::Pool, u64) -> std::optional<std::pair<ID3D12Resource*, u8*>> { return make(); };
  c.shared_buffer = [](u64) -> std::optional<std::pair<ID3D12Resource*, u8*>> { return make(); };
  c.uav_buffer = [](u64) { return make().first; };
  c.heaps_buffer = [](u64) { return make().first; };
  c.made_at = [](const char*, u64, const std::source_location&) {};
  c.name = [](ID3D12Resource*, const std::function<std::string()>&) {};
  c.gpu_address = [](ID3D12Resource* b) { return box(b)->gpu; };
  c.add_ref = [](ID3D12Resource* b) { box(b)->refs += 1; };
  c.release = [](ID3D12Resource* b) {
    if (--box(b)->refs == 0) delete box(b);
  };
  c.has_list2 = [](ID3D12GraphicsCommandList*) { return g_list2; };
  c.write_buffer_immediate = [](ID3D12GraphicsCommandList*, std::span<const std::pair<u64, u32>> w) {
    g_said.push_back(std::format("wbi {} {:#x}", w.size(), w.back().first - w.front().first));
  };
  c.defer_host = [](const ls::HostList&, std::function<void()> step) { g_steps.push_back(std::move(step)); };
  c.keep = [](const ls::HostList&, ID3D12Resource* object) { g_kept.push_back(object); };
  ho::set_scratch_calls(c);
  ho::HostListCalls h;
  h.resource_barrier = [](ID3D12GraphicsCommandList*, std::span<const ho::Transition> t) {
    g_said.push_back(std::format("barrier {:#x}->{:#x}", t[0].before, t[0].after));
  };
  h.copy_buffer_region = [](ID3D12GraphicsCommandList*, ID3D12Resource*, u64, ID3D12Resource*, u64, u64 bytes) {
    g_said.push_back(std::format("copy {}", bytes));
  };
  ho::set_host_list_calls(h);
}

void put_back() {
  for (ID3D12Resource* r : g_kept) ho::scratch_calls().release(r);
  g_kept.clear();
  g_steps.clear();
  ho::set_scratch_calls(ho::ScratchCalls{});
  ho::set_host_list_calls(ho::HostListCalls{});
}

}  // namespace

TEST(gpu_host_scratch_spare) {
  ho::Spare<int> s;
  CK(!s.give(1, 10, 100).has_value() && !s.give(2, 20, 100).has_value() && !s.give(3, 10, 100).has_value());
  CK(s.bytes == 40);
  // Past the most it comes back.
  const std::optional<int> back = s.give(4, 70, 100);
  CK(back && *back == 4 && s.bytes == 40);
  // The one given last of the size.
  CK(s.take(10) == 3 && s.take(10) == 1 && !s.take(10).has_value() && s.bytes == 20);
  CK(s.take(20) == 2 && s.kept.empty() && s.bytes == 0);
}

TEST(gpu_host_scratch_placement) {
  install();
  g_card = false;
  const auto spare_before = ho::detail::spare_state();
  {
    ls::HostList l;
    l.list = reinterpret_cast<ID3D12GraphicsCommandList*>(usize{0x10});
    const auto a = l.scratch(100);
    const auto b = l.scratch_view(300);
    REQUIRE(a && b);
    // A first ask that fits takes a small chunk; 256-byte aligned, front to back.
    CK(l.scratch_kept() == ho::kScratchFirst);
    CK(b->offset == 256 && b->gpu == a->first + 256 && b->data == a->second + 256 && b->buffer != nullptr);
    // What no longer fits goes to the next chunk, 4 MiB.
    const auto c = l.scratch_view(ho::kScratchFirst);
    REQUIRE(c);
    CK(c->offset == 0 && c->buffer != b->buffer && l.scratch_kept() == ho::kScratchFirst + ho::kScratchChunk);
    // Over a chunk: a buffer of its own, held as an upload until the clear.
    const auto d = l.scratch(ho::kScratchChunk + 1);
    REQUIRE(d);
    CK(l.deferred.uploads.size() == 1 && l.deferred.upload_bytes == ho::kScratchChunk + 256);
    l.release();
    CK(l.scratch_kept() == 0 && l.deferred.uploads.empty() && l.scratch_.current == 0 && l.scratch_.used == 0);
    const auto spare_after = ho::detail::spare_state();
    CK(spare_after.first == spare_before.first + 2 &&
       spare_after.second == spare_before.second + ho::kScratchFirst + ho::kScratchChunk);
    // The next ask takes a kept chunk back.
    const u64 reused = ho::report_counters().alive[5].load();
    CK(l.scratch(1).has_value() && ho::report_counters().alive[5].load() == reused + 1);
  }
  // No stand-in chunk stays kept.
  ho::detail::clear_spare();
  CK(ho::detail::spare_state().first == 0);
  put_back();
}

TEST(gpu_host_scratch_budget_and_indirect) {
  install();
  g_list2 = true;
  {
    ls::HostList l;
    l.list = reinterpret_cast<ID3D12GraphicsCommandList*>(usize{0x10});
    const std::optional<u64> at = l.budget();
    REQUIRE(at && l.card_budget_ != nullptr && l.budget_.has_value());
    // The card's copy's address; zeroed in the list: common, written, then unordered access.
    CK(*at == box(l.card_budget_)->gpu);
    CK(g_said == std::vector<std::string>{"barrier 0x0->0x400", "wbi 10 0x24", "barrier 0x400->0x8"});
    // Asked again in the recording: nothing more.
    CK(l.budget() == at && g_said.size() == 3 && g_steps.size() == 1);
    g_said.clear();
    l.card_budget_out();
    CK(g_said == std::vector<std::string>{"barrier 0x8->0x800", "copy 40", "barrier 0x800->0x0"});
    // The step takes the notes the run left and zeroes the words.
    u32* words = reinterpret_cast<u32*>(l.budget_->second);
    const u64 groups = ho::scratch_counters().mesh_groups[1].load();
    const u64 all_spent = ho::scratch_counters().budget_spent[1].load();
    words[0] = u32{1} << 27;
    words[2] = 7;
    g_steps[0]();
    CK(ho::scratch_counters().mesh_groups[1].load() == groups + 7 &&
       ho::scratch_counters().budget_spent[1].load() == all_spent + 1 && words[0] == 0 && words[2] == 0);
    // Indirect slots follow each other; a bigger one grows the buffer and keeps the old one.
    const auto s1 = l.indirect_slot(1000);
    const auto s2 = l.indirect_slot(64 << 10);
    REQUIRE(s1 && s2);
    CK(s1->second == 0 && s2->second == 1000 && s1->first != s2->first && g_kept.size() == 1 &&
       g_kept[0] == s1->first);
    CK(l.indirect_args && l.indirect_args->second == (u64{128} << 10));
    ho::scratch_calls().release(s1->first);
    ho::scratch_calls().release(s2->first);
    // The clear: the budget is zeroed again at the next ask.
    l.release();
    g_said.clear();
    CK(l.budget().has_value() && g_said.size() == 3 && g_steps.size() == 2);
  }
  put_back();
}

// The budget's step goes through the list's own defer_host, which takes the list's deferred lock: budget() must not
// hold it then (a std::mutex locked twice on one thread throws).
TEST(gpu_host_scratch_budget_real_defer_host) {
  install();
  ho::ScratchCalls c = ho::scratch_calls();
  c.defer_host = [](const ls::HostList& list, std::function<void()> step) { list.defer_host(std::move(step)); };
  ho::set_scratch_calls(c);
  {
    ls::HostList l;
    l.list = reinterpret_cast<ID3D12GraphicsCommandList*>(usize{0x10});
    bool threw = false;
    std::optional<u64> at;
    try {
      at = l.budget();
    } catch (...) {
      threw = true;
    }
    CK(!threw && at.has_value());
    CK(l.deferred.copies.size() == 1);
    CK(l.budget() == at && l.deferred.copies.size() == 1);
  }
  put_back();
}
