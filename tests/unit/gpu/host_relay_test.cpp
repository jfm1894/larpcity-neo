// host.rs's card work before and after a submission (gpu/host_relay.h): the Host entries of other steps unset, a
// submission's send-up, hash pass and compare on stand-in calls with its plan given back by card_done, the result
// area's low mark, and make_card_work on WARP with the real D3DCompile, root signatures and pipelines (the buffers and
// lists stand-ins). Every table is put back.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_relay.h"

#include <d3dcommon.h>
#include <dxgi1_4.h>

#include <array>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/host_batch.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace sh = larp::gpu::shadow;

namespace {

std::string g_log;
bool g_timing = false;

template <class T>
T* fake(usize v) {
  return reinterpret_cast<T*>(v);
}
sh::HostRef ref(usize v) { return sh::HostRef(reinterpret_cast<void*>(v), [](void*) {}); }

// The tables the tests change, saved and put back.
struct Saved {
  ho::RelayCalls relay = ho::relay_calls();
  ho::FlightCalls flights = ho::flight_calls();
  ho::PlanCalls plan = ho::plan_calls();
  ~Saved() {
    {
      ho::CardWorkSlot& slot = ho::card_work();
      const std::lock_guard lock(slot.mu);
      slot.work.reset();
    }
    ho::set_relay_calls(relay);
    ho::set_flight_calls(flights);
    ho::set_plan_calls(plan);
  }
};

void stand_flights_and_plan(bool timing) {
  g_timing = timing;
  ho::FlightCalls f;
  f.timing_on = [] { return g_timing; };
  ho::set_flight_calls(f);
  ho::PlanCalls p;
  p.release = [](void*) {};
  ho::set_plan_calls(p);
}

ho::RelayCalls recording() {
  ho::RelayCalls k;
  k.card_sent = [](ho::Host&, usize q) { g_log += "sent" + std::to_string(q) + ";"; };
  k.flights = [](ho::Host&, usize, u64, const std::function<void(std::span<const ho::FlightAt>, u64)>&) {
    return false;
  };
  k.allocator_reset = [](ID3D12CommandAllocator*) -> std::expected<void, ho::WinError> { return {}; };
  k.list_reset = [](ID3D12GraphicsCommandList*, ID3D12CommandAllocator*) -> std::expected<void, ho::WinError> {
    return {};
  };
  k.close = [](ID3D12GraphicsCommandList*) -> std::expected<void, ho::WinError> { return {}; };
  k.cast_list = [](ID3D12GraphicsCommandList* l) -> std::expected<ID3D12CommandList*, ho::WinError> {
    return reinterpret_cast<ID3D12CommandList*>(l);
  };
  k.layer = [](ID3D12GraphicsCommandList*, bool, const char*) {};
  k.layer_close = [](ID3D12GraphicsCommandList*) {};
  k.copy_buffer_region = [](ID3D12GraphicsCommandList*, ID3D12Resource*, u64, ID3D12Resource*, u64, u64 n) {
    g_log += "copy" + std::to_string(n) + ";";
  };
  k.transitions = [](ID3D12GraphicsCommandList*, std::span<const ho::Transition> b) {
    g_log += "barriers" + std::to_string(b.size()) + ";";
  };
  k.uav_barrier = [](ID3D12GraphicsCommandList*) { g_log += "uav;"; };
  k.set_root_signature = [](ID3D12GraphicsCommandList*, ID3D12RootSignature*) {};
  k.set_pipeline_state = [](ID3D12GraphicsCommandList*, ID3D12PipelineState*) {};
  k.set_srv = [](ID3D12GraphicsCommandList*, u32, u64) {};
  k.set_uav = [](ID3D12GraphicsCommandList*, u32, u64) {};
  k.set_constants = [](ID3D12GraphicsCommandList*, u32, u32 n, const u32* d, u32) {
    g_log += "k" + std::to_string(n) + ":" + std::to_string(d[5]) + ";";
  };
  k.dispatch = [](ID3D12GraphicsCommandList*, u32 x, u32, u32) { g_log += "dispatch" + std::to_string(x) + ";"; };
  k.execute = [](void* q, ID3D12CommandList*) { g_log += "execute" + std::to_string(reinterpret_cast<usize>(q)) + ";"; };
  k.gpu_address = [](ID3D12Resource* r) { return static_cast<u64>(reinterpret_cast<usize>(r)); };
  k.fail = [](std::string what) { g_log += "fail " + what + ";"; };
  k.name = [](ID3D12Resource*, std::string_view) {};
  return k;
}

ho::Prelude prelude(usize a, usize l) {
  return ho::Prelude{ho::Held<ID3D12CommandAllocator>(fake<ID3D12CommandAllocator>(a)),
                     ho::Held<ID3D12GraphicsCommandList>(fake<ID3D12GraphicsCommandList>(l))};
}

// A WARP device through the system's dxgi.dll and d3d12.dll (null: none).
ID3D12Device* warp_device() {
  static ID3D12Device* const device = []() -> ID3D12Device* {
    const HMODULE dxgi = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    const HMODULE d3d12 = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (dxgi == nullptr || d3d12 == nullptr) return nullptr;
    using Factory = HRESULT(WINAPI*)(REFIID, void**);
    using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
    const auto factory_fn = reinterpret_cast<Factory>(reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory1")));
    const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(d3d12, "D3D12CreateDevice")));
    if (factory_fn == nullptr || create == nullptr) return nullptr;
    IDXGIFactory4* factory = nullptr;
    if (FAILED(factory_fn(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))) || factory == nullptr) return nullptr;
    IDXGIAdapter* adapter = nullptr;
    const HRESULT hr = factory->EnumWarpAdapter(__uuidof(IDXGIAdapter), reinterpret_cast<void**>(&adapter));
    factory->Release();
    if (FAILED(hr) || adapter == nullptr) return nullptr;
    ID3D12Device* d = nullptr;
    const HRESULT made = create(adapter, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&d));
    adapter->Release();
    return SUCCEEDED(made) ? d : nullptr;
  }();
  return device;
}

ID3D12Device* g_warp = nullptr;
std::array<u32, 4> g_mapping{};

}  // namespace

TEST(gpu_host_relay_other_steps_unset) {
  const Saved saved;
  ho::set_relay_calls(ho::RelayCalls{});
  stand_flights_and_plan(false);
  ho::Host host;
  const ho::RelayCalls& k = ho::relay_calls();
  CHECK(!k.own_pair(host).has_value());
  bool called = false;
  CHECK(!k.flights(host, 1, 0, [&](std::span<const ho::FlightAt>, u64) { called = true; }));
  CHECK(!called);
  CHECK(!k.order(host, 0, 5, 2));
  k.card_sent(host, 0);
  k.behind_copies(host, 0);
  // No CARD_WORK and nothing declared, changed or copied: no plan.
  ho::RelayCalls r = recording();
  r.card_dirty = [](u64) { return std::vector<std::pair<sh::ShadowRef, std::vector<sh::Range>>>{}; };
  ho::set_relay_calls(r);
  ho::late_plan().card_copies.clear();
  CHECK(!ho::card_before(host, {}, true).has_value());
  CHECK(!ho::card_results_low());
}

TEST(gpu_host_relay_send_up_compare_and_done) {
  const Saved saved;
  stand_flights_and_plan(false);  // late
  ho::RelayCalls r = recording();
  auto shadow = std::make_shared<sh::Shadow>();
  shadow->buffer = ref(0x52);
  shadow->start = 0x10000;
  shadow->len = 0x30000;
  shadow->card = std::make_unique<sh::Card>();
  shadow->card->staging = ref(0x50);
  shadow->card->before = ref(0x51);
  shadow->card->size = 0x30000;
  static sh::ShadowRef s_copy;
  s_copy = shadow;
  r.card_dirty = [](u64) {
    return std::vector<std::pair<sh::ShadowRef, std::vector<sh::Range>>>{{s_copy, {{0x100, 0x200}}}};
  };
  ho::set_relay_calls(r);
  {
    ho::QueueOrder& q = ho::queue_order();
    const std::lock_guard lock(q.mu);
    q.count = 5;
  }
  {
    ho::CardWork w;
    w.sync.push_back(prelude(0x10, 0x11));
    w.check.push_back(prelude(0x20, 0x21));
    w.root = ho::Held<ID3D12RootSignature>(fake<ID3D12RootSignature>(0x30));
    w.pso = ho::Held<ID3D12PipelineState>(fake<ID3D12PipelineState>(0x31));
    w.differs = ho::Mapped{ho::Held<ID3D12Resource>(fake<ID3D12Resource>(0x40)), 0, u64{1} << 20};
    ho::CardWorkSlot& slot = ho::card_work();
    const std::lock_guard lock(slot.mu);
    slot.work = std::move(w);
  }
  ho::late_plan().card_copies.clear();
  ho::Host host;
  host.queues = {reinterpret_cast<void*>(usize{7}), reinterpret_cast<void*>(usize{8})};
  const u64 compares = ho::card_counters().card_passes[2].load();
  const std::vector<ho::Declared> back{{shadow, {{0x11000, 0x31000}}}};
  g_log.clear();
  std::optional<ho::CardPlan> plan = ho::card_before(host, back, true);
  host.queues = {};  // numbers, not the Host's to let go
  REQUIRE(plan.has_value());
  CHECK(g_log == "copy256;barriers1;k6:0;dispatch1;execute7;sent0;uav;k6:2;dispatch3;");
  CHECK(plan->sent_as == 6);
  REQUIRE(plan->ranges.size() == 1);
  CHECK(plan->ranges[0].compared && plan->ranges[0].at == 0 && plan->ranges[0].span.pieces == 3);
  CHECK(plan->check.get() == fake<ID3D12CommandList>(0x21));
  CHECK(plan->lists.size() == 2 && !plan->lists[0].first && plan->lists[1].first);
  CHECK(ho::card_counters().card_passes[2].load() == compares + 1);
  CHECK(host.sends_made.load());
  {
    ho::CardWorkSlot& slot = ho::card_work();
    const std::lock_guard lock(slot.mu);
    CHECK(slot.work->taken == 3 && slot.work->out == 1 && slot.work->sync.empty() && slot.work->check.empty());
  }
  ho::card_done(std::move(*plan));
  {
    ho::CardWorkSlot& slot = ho::card_work();
    const std::lock_guard lock(slot.mu);
    CHECK(slot.work->taken == 0 && slot.work->out == 0 && slot.work->sync.size() == 1 &&
          slot.work->check.size() == 1);
    slot.work->taken = 131'072;
  }
  CHECK(!ho::card_results_low());
  {
    ho::CardWorkSlot& slot = ho::card_work();
    const std::lock_guard lock(slot.mu);
    slot.work->taken = 131'073;
  }
  CHECK(ho::card_results_low());
  // No list to send up with: the host fails (a stand-in that returns: no plan).
  {
    ho::CardWorkSlot& slot = ho::card_work();
    const std::lock_guard lock(slot.mu);
    slot.work->sync.clear();
  }
  g_log.clear();
  CHECK(!ho::card_before(host, {}, false).has_value());
  CHECK(g_log == "fail no host list to bring host copies in the card's memory up to date;");
  s_copy.reset();
  shadow->card.reset();
}

TEST(gpu_host_relay_make_card_work_on_warp) {
  g_warp = warp_device();
  if (g_warp == nullptr) {
    std::printf("  (no WARP device: skipped)\n");
    return;
  }
  const Saved saved;
  for (const bool timing : {true, false}) {
    g_timing = timing;
    ho::FlightCalls f;
    f.timing_on = [] { return g_timing; };
    ho::set_flight_calls(f);
    ho::set_plan_calls(ho::PlanCalls{});  // the real Release
    ho::RelayCalls k;                       // the real D3DCompile, root signatures and pipelines
    k.own_pair = [](ho::Host&) -> std::optional<ho::Prelude> {
      ID3D12CommandAllocator* a = nullptr;
      ID3D12GraphicsCommandList* l = nullptr;
      if (FAILED(g_warp->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a)))) return std::nullopt;
      if (FAILED(g_warp->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, a, nullptr, IID_PPV_ARGS(&l)))) {
        a->Release();
        return std::nullopt;
      }
      l->Close();
      return ho::Prelude{ho::Held<ID3D12CommandAllocator>(a), ho::Held<ID3D12GraphicsCommandList>(l)};
    };
    k.shared_buffer = [](ho::Host&, gpu::hostmem::Pool, u64) -> std::optional<ho::MappedBuffer> {
      g_mapping.fill(0xaaaa'aaaau);
      return ho::MappedBuffer{nullptr, reinterpret_cast<u8*>(g_mapping.data())};
    };
    k.name = [](ID3D12Resource*, std::string_view) {};
    k.warn = [](std::string_view text) { std::printf("  warn: %.*s\n", static_cast<int>(text.size()), text.data()); };
    k.debug = [](std::string_view) {};
    ho::set_relay_calls(k);
    ho::Host host;
    host.device = g_warp;
    auto made = ho::make_card_work(host);
    host.device = nullptr;  // not the Host's to let go
    REQUIRE(made.has_value());
    CHECK(made->root.get() != nullptr && made->pso.get() != nullptr);
    CHECK(made->sync.size() == 1 && made->check.size() == 1 && made->fetch.second.get() != nullptr);
    CHECK(made->differs.size == (u64{1} << 20));
    if (timing) {
      CHECK(!made->inflight.has_value());
    } else {
      REQUIRE(made->inflight.has_value());
      CHECK(made->inflight->root.get() != nullptr && made->inflight->pso.get() != nullptr);
      CHECK(made->inflight->fetched.size == 1024 && made->inflight->table.size == 4 + (u64{1} << 20));
      CHECK(g_mapping[0] == 0);
    }
  }
}
