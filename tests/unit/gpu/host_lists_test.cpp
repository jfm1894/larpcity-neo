// host.rs's lists of the host (host_lists.cpp, gpu-host-15a) on stand-in calls: a small list reused once its
// submission has finished (the finished ones' leases given back, the copies it named let go), a new one otherwise;
// a host list made owning its list (released with it) and one whose cast fails giving its list and lease back; the
// own pair's failures said and given back; the card's clock made once with four threads, and none where a fence
// fails; sync_list closing and keeping its list; the real table filled. Every table is put back.
#include "larp/gpu/host_lists.h"

#include <format>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_plan.h"
#include "larp/gpu/host_retire.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;
namespace sh = larp::gpu::shadow;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_said;
int g_next = 1;
bool g_fail_cast7 = false;
bool g_fail_fence = false;
bool g_fail_close = false;
bool g_fail_list = false;

struct Fake {
  std::string name;
  int refs = 1;
};
Fake* fake(const char* prefix) { return new Fake{std::format("{}{}", prefix, g_next++), 1}; }
Fake* of(const void* p) { return static_cast<Fake*>(const_cast<void*>(p)); }
void release(void* p) {
  if (p == nullptr) return;
  if (--of(p)->refs == 0) {
    g_said.push_back("free " + of(p)->name);
    delete of(p);
  }
}
struct Lease final : ls::HeldLease {
  explicit Lease(int n) : id(n) {}
  ~Lease() override { g_said.push_back(std::format("back {}", id)); }
  void closed() noexcept override { g_said.push_back(std::format("closed {}", id)); }
  int id;
};

ho::ListsCalls stand() {
  ho::ListsCalls c;
  c.create = [](usize, ID3D12Device*)
      -> std::expected<std::pair<std::unique_ptr<ls::HeldLease>, ID3D12GraphicsCommandList*>, ho::WinError> {
    auto* l = reinterpret_cast<ID3D12GraphicsCommandList*>(fake("L"));
    return std::pair<std::unique_ptr<ls::HeldLease>, ID3D12GraphicsCommandList*>(std::make_unique<Lease>(g_next++), l);
  };
  c.closed_list = [](usize, ID3D12Device*) -> std::expected<ID3D12GraphicsCommandList*, ho::WinError> {
    return reinterpret_cast<ID3D12GraphicsCommandList*>(fake("L"));
  };
  c.open = [](usize, ID3D12GraphicsCommandList*) -> std::expected<std::unique_ptr<ls::HeldLease>, ho::WinError> {
    return std::make_unique<Lease>(g_next++);
  };
  c.cast7 = [](ID3D12GraphicsCommandList* l) -> std::expected<ID3D12GraphicsCommandList7*, ho::WinError> {
    if (g_fail_cast7) return std::unexpected(ho::error_from_hresult(static_cast<i32>(0x8abc0001u)));
    ++of(l)->refs;
    return reinterpret_cast<ID3D12GraphicsCommandList7*>(l);
  };
  c.cast_command_list = [](ID3D12GraphicsCommandList* l) -> std::expected<ID3D12CommandList*, ho::WinError> {
    ++of(l)->refs;
    return reinterpret_cast<ID3D12CommandList*>(l);
  };
  c.create_allocator = [](ID3D12Device*) -> std::expected<ID3D12CommandAllocator*, ho::WinError> {
    return reinterpret_cast<ID3D12CommandAllocator*>(fake("A"));
  };
  c.create_list = [](ID3D12Device*, ID3D12CommandAllocator*) -> std::expected<ID3D12GraphicsCommandList*, ho::WinError> {
    if (g_fail_list) return std::unexpected(ho::error_from_hresult(static_cast<i32>(0x8abc0002u)));
    return reinterpret_cast<ID3D12GraphicsCommandList*>(fake("L"));
  };
  c.close = [](ID3D12GraphicsCommandList*) -> std::expected<void, ho::WinError> {
    if (g_fail_close) return std::unexpected(ho::error_from_hresult(static_cast<i32>(0x8abc0003u)));
    return {};
  };
  c.create_fence = [](ID3D12Device*) -> ID3D12Fence* {
    return g_fail_fence ? nullptr : reinterpret_cast<ID3D12Fence*>(fake("F"));
  };
  c.add_ref = [](void* p) { ++of(p)->refs; };
  c.release = &release;
  c.spawn = [](std::string name, std::function<void()>) -> std::optional<std::string> {
    g_said.push_back("spawn " + name);
    return std::nullopt;
  };
  c.layer = [](ID3D12GraphicsCommandList*, bool, const char*) { g_said.push_back("layer"); };
  c.layer_close = [](ID3D12GraphicsCommandList*) { g_said.push_back("layer_close"); };
  c.sync_on = [](ID3D12GraphicsCommandList*) { return true; };
  c.log = [](Level, std::string_view t) { g_said.push_back(std::string(t)); };
  return c;
}

bool said(const std::string& s) {
  for (const auto& x : g_said) {
    if (x == s) return true;
  }
  return false;
}

// Runs `body` with the stand-in tables, an empty pool and a fresh clock; puts everything back.
template <class F>
void with_stand(F&& body) {
  const ho::ListsCalls saved = ho::lists_calls();
  const ho::HostListCalls saved_list = ho::host_list_calls();
  const ho::PlanCalls saved_plan = ho::plan_calls();
  const u64 finished = ho::retirement().finished.load();
  ho::set_lists_calls(stand());
  ho::HostListCalls hl = saved_list;
  hl.release_list = [](ID3D12GraphicsCommandList* l) { release(l); };
  ho::set_host_list_calls(hl);
  ho::PlanCalls pc = saved_plan;
  pc.release = &release;
  ho::set_plan_calls(pc);
  ho::detail::reset_card_clock();
  g_said.clear();
  g_next = 1;
  g_fail_cast7 = g_fail_fence = g_fail_close = g_fail_list = false;
  ho::Host host;
  body(host);
  {
    ho::ListPools& p = ho::list_pools();
    std::vector<ho::SmallList> s = std::move(p.small_lists);
    std::vector<ho::CopyList> c = std::move(p.copy_lists);
    p.small_lists.clear();
    p.copy_lists.clear();
  }
  ho::detail::reset_card_clock();
  ho::retirement().finished.store(finished);
  ho::set_lists_calls(saved);
  ho::set_host_list_calls(saved_list);
  ho::set_plan_calls(saved_plan);
}

}  // namespace

TEST(gpu_host_lists_small_reused) {
  with_stand([](ho::Host& host) {
    ho::retirement().finished.store(3);
    auto first = ho::small_list(host);
    CK(first.has_value());
    ID3D12GraphicsCommandList* const list = first->list.get();
    auto copy = std::shared_ptr<sh::Shadow>(reinterpret_cast<sh::Shadow*>(usize{8}),
                                            [](sh::Shadow*) { g_said.push_back("copy let go"); });
    ho::keep_small(5, std::move(*first), {copy});
    copy.reset();
    // Its submission has not finished: a new list.
    auto second = ho::small_list(host);
    CK(second.has_value() && second->list.get() != list);
    ho::keep_small(2, std::move(*second), {});
    CK(ho::list_pools().small_lists.size() == 2);
    // Submission 2 finished: its list again, its lease given back first.
    g_said.clear();
    auto third = ho::small_list(host);
    CK(third.has_value() && third->list.get() != list);
    CK(!g_said.empty() && g_said.front().starts_with("back"));
    third.reset();
    // Now 5 finished: the first list, the copy it named let go.
    ho::retirement().finished.store(5);
    g_said.clear();
    auto fourth = ho::small_list(host);
    CK(fourth.has_value() && fourth->list.get() == list);
    CK(said("copy let go"));
    CK(ho::list_pools().small_lists.empty());
  });
}

TEST(gpu_host_lists_new_list) {
  with_stand([](ho::Host& host) {
    const u64 made = ho::report_counters().lists[0].load();
    auto open = ho::new_list(host);
    CK(open.has_value() && (*open)->owns_list && (*open)->dirty.load());
    CK((*open)->leases[ls::kLeaseList] != nullptr);
    const std::string name = of((*open)->list)->name;
    open->reset();
    CK(said("free " + name));
    auto closed = ho::new_closed_list(host);
    CK(closed.has_value() && !(*closed)->dirty.load());
    g_fail_cast7 = true;
    g_said.clear();
    auto failed = ho::new_list(host);
    CK(!failed.has_value());
    CK(g_said.size() == 2 && g_said[0].starts_with("free L") && g_said[1].starts_with("back"));
    CK(ho::report_counters().lists[0].load() == made + 3);
  });
}

TEST(gpu_host_lists_own_pair) {
  with_stand([](ho::Host& host) {
    auto pair = ho::own_pair(host);
    CK(pair.has_value());
    pair.reset();
    g_fail_list = true;
    g_said.clear();
    CK(!ho::own_pair(host).has_value());
    CK(g_said.size() == 2 && g_said[0].starts_with("free A"));
    CK(g_said[1].starts_with("copies in the card's memory: no allocator and list error="));
    g_fail_list = false;
    g_fail_close = true;
    g_said.clear();
    CK(!ho::own_pair(host).has_value());
    CK(g_said.size() == 3 && g_said[0].starts_with("free L") && g_said[1].starts_with("free A"));
  });
}

TEST(gpu_host_lists_card_clock) {
  with_stand([](ho::Host& host) {
    g_fail_fence = true;
    CK(ho::card_clock(host) == nullptr);
    g_fail_fence = false;
    CK(ho::card_clock(host) == nullptr);  // asked once
    ho::detail::reset_card_clock();
    g_said.clear();
    Fake* fences[2] = {fake("H"), fake("H")};
    host.fences = {fences[0], fences[1]};
    ho::CardClock* clock = ho::card_clock(host);
    CK(clock != nullptr && clock == ho::card_clock(host));
    CK(g_said.size() == 4 && said("spawn larp-card-clock-graphics") && said("spawn larp-card-clock-compute-held"));
    CK(fences[0]->refs == 2 && clock->host[1] == reinterpret_cast<ID3D12Fence*>(fences[1]));
    CK(clock->state.idle[0].has_value() && clock->state.idle[1].has_value());
    host.fences = {nullptr, nullptr};
  });
}

TEST(gpu_host_lists_sync_and_real) {
  with_stand([](ho::Host& host) {
    ID3D12CommandList* l = ho::sync_list(host, 4);
    CK(l != nullptr && of(l)->refs == 2);
    CK(said("layer") && said("layer_close"));
    CK(ho::list_pools().small_lists.size() == 1 && ho::list_pools().small_lists[0].number == 4);
    release(l);
    g_fail_close = true;
    CK(ho::sync_list(host, 6) == nullptr);
  });
  const ho::ListsCalls real = ho::real_lists_calls();
  CK(real.create != nullptr && real.open != nullptr && real.cast7 != nullptr && real.create_fence != nullptr);
  CK(real.spawn != nullptr && real.sync_on != nullptr && real.log != nullptr && real.release != nullptr);
}
