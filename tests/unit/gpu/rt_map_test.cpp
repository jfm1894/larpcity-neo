// rt.rs's map (gpu/rt_map.h, rt-5a): BOTTOMS changes only where what the instance pass reads changes, live()'s
// table, offsets and holds (buffers once, in pointer order) kept while no bottom level changed, compacted sizes as
// the card writes them, end_at's counts and the heap slot's record it retires, and install_map() filling only its
// entries. On stand-ins; every table and the map are put back. The refdiff mode gpu-rt-map runs these against the
// Rust's lines.
#include "larp/gpu/rt_map.h"

#include <array>
#include <vector>

#include "check.h"
#include "larp/gpu/list.h"
#include "larp/gpu/pager.h"

using namespace larp;
namespace rt = larp::gpu::rt;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

rt::HostRef res(u64 id) { return rt::HostRef(std::shared_ptr<void>(), reinterpret_cast<void*>(id)); }

rt::Structure bottom_at(u64 id, u64 gpu) {
  rt::Structure s;
  s.resource = res(id);
  s.gpu = gpu;
  s.size = 256;
  return s;
}

std::vector<u64> g_retired;

// The map, the kept Live and the heap slots emptied, the calls set to `c`; put back by the destructor.
struct Fresh {
  rt::MapCalls saved = rt::map_calls();
  explicit Fresh(const rt::MapCalls& c) {
    rt::set_map_calls(c);
    clear();
  }
  ~Fresh() {
    clear();
    rt::set_map_calls(saved);
  }
  static void clear() {
    rt::with_map([](std::optional<rt::Map>& m) { m.reset(); });
    rt::live_forget();
    const std::scoped_lock held(rt::heap_slots_lock());
    rt::heap_slots_now().reset();
  }
};

}  // namespace

TEST(gpu_rt_map_bottoms_change_with_the_bottom_levels) {
  const Fresh f{rt::MapCalls{}};
  rt::Map m;
  const u64 b0 = rt::bottoms().load();
  rt::put(m, 0x100, bottom_at(1, 0x1000));
  CK(rt::bottoms().load() == b0 + 1);
  rt::Structure again = bottom_at(1, 0x1000);
  again.size = 512;
  rt::put(m, 0x100, std::move(again));
  CK(rt::bottoms().load() == b0 + 1);
  rt::Structure top = bottom_at(2, 0x2000);
  top.top = true;
  rt::put(m, 0x200, std::move(top));
  CK(rt::bottoms().load() == b0 + 1);
  CK(rt::gone(m, 0x200).has_value() && rt::bottoms().load() == b0 + 1);
  CK(rt::gone(m, 0x100).has_value() && rt::bottoms().load() == b0 + 2);
  CK(!rt::gone(m, 0x100).has_value());
}

TEST(gpu_rt_map_live_dedups_buffers_and_is_kept) {
  const Fresh f{rt::MapCalls{}};
  rt::with_map([](std::optional<rt::Map>& m) {
    m.emplace();
    rt::Structure a = bottom_at(7, 0x7000);
    a.range = std::make_shared<rt::Range>(48, 0, 0, false);
    rt::put(*m, 0x100, std::move(a));
    rt::put(*m, 0x200, bottom_at(3, 0x3000));
    rt::put(*m, 0x300, bottom_at(7, 0x7100));
  });
  const u64 made = rt::tables().load();
  const std::shared_ptr<rt::Live> l = rt::live();
  CK(l->table == std::vector<u64>{0x100, 0x7000, 0x200, 0x3000, 0x300, 0x7100});
  CK(l->offsets == std::vector<u32>{48, rt::kNone, rt::kNone});
  CK(l->holds->buffers.size() == 2 && l->holds->buffers[0].get() == reinterpret_cast<void*>(3));
  CK(l->ranges->size() == 1 && rt::tables().load() == made + 1);
  CK(rt::live() == l && rt::tables().load() == made + 1);
  rt::with_map([](std::optional<rt::Map>& m) { (void)rt::gone(*m, 0x200); });
  CK(rt::live() != l && rt::tables().load() == made + 2);
}

TEST(gpu_rt_map_compacted_size_as_written) {
  std::array<u64, 4> q{};
  auto post = std::make_shared<rt::PostBuild>(rt::PostBuild{nullptr, reinterpret_cast<u8*>(q.data())});
  rt::Structure s = bottom_at(1, 0x1000);
  s.size = 0x400;
  s.compacted = rt::PostSlot{post, 1};
  s.updated = rt::PostSlot{post, 2};
  CK(!s.compacted_size().has_value() && !s.resized());
  q[1] = 0x300;
  CK(s.compacted_size() == std::optional<u64>(0x300) && !s.resized());
  q[2] = 0x500;
  CK(!s.compacted_size().has_value() && s.resized());
  q[2] = 0x300;
  CK(s.compacted_size() == std::optional<u64>(0x300) && !s.resized());
}

TEST(gpu_rt_map_end_at_counts_and_retires_the_slot) {
  rt::MapCalls c;
  c.retire_shown = [](rt::Shown s) { g_retired.push_back(s.gpu); };
  const Fresh f{c};
  g_retired.clear();
  rt::with_map([](std::optional<rt::Map>& m) { rt::put(m.emplace(), 0x100, bottom_at(1, 0x1000)); });
  {
    const std::scoped_lock held(rt::heap_slots_lock());
    rt::heap_slots_now().emplace().built.insert_or_assign(0x100, rt::Shown{res(2), 0x2000, nullptr, nullptr});
  }
  const u64 freed = rt::c(rt::kCFreed).load();
  const u64 other = rt::c(rt::kCFreedOther).load();
  rt::end_at(0x100);
  CK(rt::c(rt::kCFreed).load() == freed + 1 && g_retired == std::vector<u64>{0x2000});
  rt::end_at(0x100);
  CK(rt::c(rt::kCFreedOther).load() == other + 1 && g_retired.size() == 1);
}

TEST(gpu_rt_map_install_fills_its_entries) {
  const rt::PoolCalls saved_pool = rt::pool_calls();
  const larp::gpu::list::ListHooks saved_list = larp::gpu::list::list_hooks();
  const larp::gpu::pager::PagerHooks saved_pager = larp::gpu::pager::pager_hooks();
  rt::PoolCalls p;
  p.in_arena = [](u64) { return true; };
  rt::set_pool_calls(p);
  larp::gpu::pager::PagerHooks g;
  g.rt_window_opened = [](u64, u64) {};
  larp::gpu::pager::set_pager_hooks(g);
  rt::install_map();
  CK(rt::pool_calls().end_at != nullptr && rt::pool_calls().ended_in != nullptr && rt::pool_calls().gone_at != nullptr);
  CK(rt::pool_calls().in_arena == p.in_arena && rt::pool_calls().arrays_end == nullptr);
  CK(larp::gpu::list::list_hooks().rt_size_copied != nullptr);
  CK(larp::gpu::pager::pager_hooks().rt_released != nullptr &&
     larp::gpu::pager::pager_hooks().rt_window_opened == g.rt_window_opened);
  rt::set_pool_calls(saved_pool);
  larp::gpu::list::set_list_hooks(saved_list);
  larp::gpu::pager::set_pager_hooks(saved_pager);
}
