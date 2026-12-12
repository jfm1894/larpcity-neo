// copyback.rs (copyback.cpp, gpu-mods-c-7): install() sets resource.rs's copyback entries and shadow's lookup
// entries of readbacks.rs and keeps the tables' others; HostList::record_behind (host_list.cpp) on stand-ins: the
// list behind asked once, opened on a lease, laid out in a cardzones layer, recorded, closed, its lease closed, and
// released at the drop; none without a list, and the layer's failure where it does not record; behind() with no
// copies and with host's defer_texture_backs unset. The module is refdiffed as gpu-copyback. Every table changed is
// put back.
#include "larp/gpu/copyback.h"

#include <format>
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

using namespace larp;
namespace cb = larp::gpu::copyback;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_said;
bool g_none = false;
bool g_close_fails = false;
char g_lists[3];

ID3D12GraphicsCommandList* lp(usize i) { return reinterpret_cast<ID3D12GraphicsCommandList*>(&g_lists[i]); }
usize lid(const ID3D12GraphicsCommandList* l) {
  return static_cast<usize>(reinterpret_cast<const char*>(l) - &g_lists[0]);
}

class Lease final : public ls::HeldLease {
 public:
  ~Lease() override { g_said.push_back("given back"); }
  void closed() noexcept override { g_said.push_back("closed"); }
};

ho::HostListCalls list_stand_ins() {
  ho::HostListCalls c;
  c.close = [](ID3D12GraphicsCommandList* l) -> std::optional<std::string> {
    g_said.push_back(std::format("l{} close", lid(l)));
    if (g_close_fails) return "bad";
    return std::nullopt;
  };
  c.release_list = [](ID3D12GraphicsCommandList* l) { g_said.push_back(std::format("l{} release", lid(l))); };
  c.open_allocator = [](ID3D12GraphicsCommandList* l) -> std::expected<std::unique_ptr<ls::HeldLease>, std::string> {
    g_said.push_back(std::format("l{} open", lid(l)));
    return std::make_unique<Lease>();
  };
  c.fail = [](std::string what) { g_said.push_back("fail " + what); };
  c.cardzones_layer = [](ID3D12GraphicsCommandList* l, bool ahead, const char* name) {
    g_said.push_back(std::format("l{} layer {} {}", lid(l), ahead, name));
  };
  c.cardzones_layer_close = [](ID3D12GraphicsCommandList* l) { g_said.push_back(std::format("l{} layer end", lid(l))); };
  c.prelude_list = []() -> ID3D12GraphicsCommandList* {
    g_said.push_back("asked");
    return g_none ? nullptr : lp(2);
  };
  return c;
}

using Said = std::vector<std::string>;

}  // namespace

TEST(gpu_copyback_install_fills_its_entries) {
  const gpu::resource::ResourceHooks resource_saved = gpu::resource::resource_hooks();
  const gpu::shadow::LookupHooks lookup_saved = gpu::shadow::lookup_hooks();
  {
    gpu::resource::ResourceHooks r = resource_saved;
    r.copyback_buffers_forget = nullptr;
    r.copyback_mapped = nullptr;
    r.texture_forget = [](usize) {};
    gpu::resource::set_resource_hooks(r);
    gpu::shadow::LookupHooks l = lookup_saved;
    l.readback_of = nullptr;
    l.readback_copy_made = nullptr;
    l.readback_sent_up = nullptr;
    l.owned = [](usize, usize) { return true; };
    gpu::shadow::set_lookup_hooks(l);
  }
  const auto texture_forget = gpu::resource::resource_hooks().texture_forget;
  const auto owned = gpu::shadow::lookup_hooks().owned;
  cb::install();
  const gpu::resource::ResourceHooks& r = gpu::resource::resource_hooks();
  CK(r.copyback_buffers_forget != nullptr);
  CK(r.copyback_mapped != nullptr);
  CK(r.texture_forget == texture_forget);  // the others kept
  const gpu::shadow::LookupHooks& l = gpu::shadow::lookup_hooks();
  CK(l.readback_of != nullptr);
  CK(l.readback_copy_made != nullptr);
  CK(l.readback_sent_up != nullptr);
  CK(l.owned == owned);
  // A Map with no lock is not answered (counted), through the hook.
  const u64 no_lock = cb::map_ever(3);
  CK(r.copyback_mapped(nullptr, nullptr, nullptr) == nullptr);
  CK(cb::map_ever(3) == no_lock + 1);
  // No readback object over a range nobody created.
  CK(l.readback_of(0x7654'0000, 0x40) == nullptr);
  gpu::resource::set_resource_hooks(resource_saved);
  gpu::shadow::set_lookup_hooks(lookup_saved);
}

TEST(gpu_copyback_record_behind) {
  const ho::HostListCalls saved = ho::host_list_calls();
  ho::set_host_list_calls(list_stand_ins());
  g_said.clear();
  g_none = g_close_fails = false;
  {
    ls::HostList list;
    usize recorded = 99;
    CK(list.record_behind([&](ID3D12GraphicsCommandList* l) { recorded = lid(l); }) == lp(2));
    CK(recorded == 2);
    CK(g_said == Said{"asked", "l2 open", "l2 layer false layer: copies back behind the lists", "l2 layer end",
                      "l2 close", "closed"});
    g_said.clear();
    // Asked once: the second recording gives the first lease back first.
    CK(list.record_behind([](ID3D12GraphicsCommandList*) {}) == lp(2));
    CK(g_said == Said{"given back", "l2 open", "l2 layer false layer: copies back behind the lists", "l2 layer end",
                      "l2 close", "closed"});
    g_said.clear();
    g_close_fails = true;
    CK(list.record_behind([](ID3D12GraphicsCommandList*) {}) == nullptr);
    CK(g_said == Said{"given back", "l2 open", "l2 layer false layer: copies back behind the lists", "l2 layer end",
                      "l2 close", "fail a host list of texture copies back did not record (bad)"});
    g_said.clear();
  }
  CK(g_said == Said{"l2 release", "given back"});  // the list behind's reference, then its lease, at the drop
  g_said.clear();
  g_none = true;
  g_close_fails = false;
  {
    ls::HostList list;
    bool ran = false;
    CK(list.record_behind([&](ID3D12GraphicsCommandList*) { ran = true; }) == nullptr);
    CK(!ran);
    CK(list.record_behind([&](ID3D12GraphicsCommandList*) { ran = true; }) == nullptr);
    CK(g_said == Said{"asked"});  // none: asked once, nothing recorded
  }
  ho::set_host_list_calls(saved);
}

TEST(gpu_copyback_behind_nothing_to_copy) {
  const cb::CopiesCalls saved = cb::copies_calls();
  cb::CopiesCalls c;
  c.written = [](std::span<const ls::HostList* const>) { return std::vector<cb::Work>{}; };
  c.copies = [](std::span<const ls::HostList* const>, u64) { return std::vector<cb::readbacks::Copy>{}; };
  c.frame_current = []() -> u64 {
    g_said.push_back("frame");
    return 0;
  };
  cb::set_copies_calls(c);
  g_said.clear();
  std::vector<usize> moved{7};
  CK(cb::behind({}, 1, moved) == nullptr);  // no runs
  const ls::HostList* runs[1] = {reinterpret_cast<const ls::HostList*>(&g_lists[0])};
  CK(cb::behind(runs, 2, moved) == nullptr);  // nothing written: no list asked, no frame read
  CK(g_said.empty());
  CK(moved == std::vector<usize>{7});
  CK(cb::copies_calls().defer_texture_backs == nullptr);  // host's (gpu-host-9b2)
  cb::ran({});
  cb::set_copies_calls(saved);
}
