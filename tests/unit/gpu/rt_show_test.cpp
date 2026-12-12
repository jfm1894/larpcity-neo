// rt.rs's binding side (gpu/rt_show.h, rt-5b): hashes read as Rust's from_str_radix(16) reads them, structure()
// dropped before Ready and the empty top level after, a top level's first build shown at its Remake, and
// install_show() filling only its entries. On stand-ins; every table and the slots are put back. The refdiff mode
// gpu-rt-show runs these against the Rust's lines.
#include "larp/gpu/rt_show.h"

#include <functional>
#include <vector>

#include "check.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/draw.h"

using namespace larp;
namespace rt = larp::gpu::rt;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

rt::HostRef res(u64 id) { return rt::HostRef(std::shared_ptr<void>(), reinterpret_cast<void*>(id)); }

rt::Ready g_ready;
bool g_made = false;
std::vector<std::move_only_function<void()>> g_later;
std::vector<u64> g_remade;

struct Fresh {
  rt::MapCalls saved_map = rt::map_calls();
  rt::ShowCalls saved_show = rt::show_calls();
  Fresh() {
    rt::MapCalls m;
    m.made = []() -> const rt::Ready* { return g_made ? &g_ready : nullptr; };
    rt::set_map_calls(m);
    rt::ShowCalls s;
    s.program = [](u64 hash) -> std::optional<usize> { return hash == 0x1a ? std::optional<usize>(3) : std::nullopt; };
    s.defer_host = [](const larp::gpu::list::HostList*, std::move_only_function<void()> w) {
      g_later.push_back(std::move(w));
    };
    s.make_view = [](u64, usize) { return true; };
    s.structure_view_at = [](u64) -> std::optional<u64> { return 0x100; };
    s.remake = [](u64 handle) { g_remade.push_back(handle); };
    s.retire_remake = [](rt::Remake) {};
    rt::set_show_calls(s);
    clear();
  }
  ~Fresh() {
    clear();
    rt::set_map_calls(saved_map);
    rt::set_show_calls(saved_show);
  }
  static void clear() {
    g_later.clear();
    g_remade.clear();
    const std::scoped_lock held(rt::heap_slots_lock());
    rt::heap_slots_now().reset();
  }
};

}  // namespace

TEST(gpu_rt_show_hex_as_from_str_radix) {
  CK(rt::hex("1a") == std::optional<u64>(0x1a) && rt::hex("+1A") == std::optional<u64>(0x1a));
  CK(!rt::hex("").has_value() && !rt::hex("+").has_value() && !rt::hex("zz").has_value() && !rt::hex("-1").has_value());
  CK(rt::hex("ffffffffffffffff") == std::optional<u64>(~u64{0}) && !rt::hex("10000000000000000").has_value());
}

TEST(gpu_rt_show_structure_dropped_then_empty) {
  const Fresh f;
  g_ready.copies.gpu = 0x4000;
  g_ready.empty_gpu = 0xA000;
  g_made = false;
  const u64 dropped = rt::p(3, rt::kPDropped).load();
  CK(!rt::structure(nullptr, 0x100, "1a", 0).has_value() && rt::p(3, rt::kPDropped).load() == dropped + 1);
  g_made = true;
  const u64 empty = rt::p(3, rt::kPBoundEmpty).load();
  const auto t = rt::structure(nullptr, std::nullopt, "1a", 0);
  CK(t == std::optional<std::pair<u64, u64>>({0xA000, 0x4000}) && rt::p(3, rt::kPBoundEmpty).load() == empty + 1);
  CK(rt::pool() == std::optional<u64>(0x4000));
}

TEST(gpu_rt_show_first_build_shown_at_its_remake) {
  const Fresh f;
  g_made = true;
  g_ready.empty = res(40);
  g_ready.empty_gpu = 0xA000;
  CK(rt::show(0x501, 0x100, 0x8000).get() == reinterpret_cast<void*>(40));
  rt::shown_built(nullptr, 0x100, res(7), 0x7000, nullptr, nullptr);
  CK(g_later.size() == 1);
  const u64 run = rt::h(rt::kHRun).load();
  g_later[0]();
  CK(rt::h(rt::kHRun).load() == run + 1 && g_remade == std::vector<u64>{0x501});
  CK(rt::show(0x502, 0x100, 0x8020).get() == reinterpret_cast<void*>(7));
}

TEST(gpu_rt_show_install_fills_its_entries) {
  const larp::gpu::draw::DrawHooks saved_draw = larp::gpu::draw::draw_hooks();
  const larp::gpu::descriptor::host::HostHooks saved_host = larp::gpu::descriptor::host::host_hooks();
  larp::gpu::draw::DrawHooks d;
  d.cardzones_draws_by_pipeline = [] { return true; };
  larp::gpu::draw::set_draw_hooks(d);
  rt::install_show();
  const larp::gpu::draw::DrawHooks& now = larp::gpu::draw::draw_hooks();
  CK(now.rt_walks_bound != nullptr && now.rt_heap_structures != nullptr && now.rt_walks_unbuilt != nullptr);
  CK(now.rt_structure != nullptr && now.rt_pool != nullptr && now.rt_counters != nullptr);
  CK(now.cardzones_draws_by_pipeline == d.cardzones_draws_by_pipeline);
  CK(larp::gpu::descriptor::host::host_hooks().rt_show != nullptr);
  larp::gpu::draw::set_draw_hooks(saved_draw);
  larp::gpu::descriptor::host::set_host_hooks(saved_host);
}
