// host.rs's HostList opened, closed and given back (host_list.cpp, gpu-host-8b) on stand-ins: the allocators' leases
// taken, closed and given back, the open PIX events ended at the close, a list or allocator that fails is the layer's
// failure; the prelude of the fills done on the card; the markers noted with device-removed data and PIX's text
// (NULs left out, cut at 1,024 units). The Rust tests pix_depth only. Every test puts back what it changed.
#include "larp/gpu/host_list.h"

#include <format>
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/shadow_copy.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_said;
bool g_dred = false;
bool g_open_fails = false;
bool g_close_fails = false;
char g_lists[2];

ID3D12GraphicsCommandList* lp(usize i) { return reinterpret_cast<ID3D12GraphicsCommandList*>(&g_lists[i]); }
usize lid(const ID3D12GraphicsCommandList* l) {
  return static_cast<usize>(reinterpret_cast<const char*>(l) - &g_lists[0]);
}

class Lease final : public ls::HeldLease {
 public:
  ~Lease() override { g_said.push_back("given back"); }
  void closed() noexcept override { g_said.push_back("closed"); }
};

void stand_ins() {
  g_said.clear();
  g_dred = g_open_fails = g_close_fails = false;
  ho::HostListCalls c;
  c.opt_list_reuse = [] { return true; };
  c.resource_barrier = [](ID3D12GraphicsCommandList* l, std::span<const ho::Transition> t) {
    g_said.push_back(std::format("l{} barrier {}", lid(l), t.size()));
  };
  c.end_event = [](ID3D12GraphicsCommandList* l) { g_said.push_back(std::format("l{} end", lid(l))); };
  c.close = [](ID3D12GraphicsCommandList* l) -> std::optional<std::string> {
    g_said.push_back(std::format("l{} close", lid(l)));
    if (g_close_fails) return "bad";
    return std::nullopt;
  };
  c.set_marker = [](ID3D12GraphicsCommandList*, u32, const u16* text, u32 bytes) {
    std::string s = std::format("marker {}", bytes);
    if (bytes >= 4) s += std::format(" {:x}", text[bytes / 2 - 2]);
    g_said.push_back(s);
  };
  c.begin_event = [](ID3D12GraphicsCommandList*, u32, const u16*, u32) { g_said.push_back("begin"); };
  c.uav_barrier = [](ID3D12GraphicsCommandList* l) { g_said.push_back(std::format("l{} uav", lid(l))); };
  c.copy_buffer_region = [](ID3D12GraphicsCommandList* l, ID3D12Resource*, u64 at, ID3D12Resource*, u64, u64 n) {
    g_said.push_back(std::format("l{} copy {} {}", lid(l), at, n));
  };
  c.release_list = [](ID3D12GraphicsCommandList*) {};
  c.open_allocator = [](ID3D12GraphicsCommandList* l) -> std::expected<std::unique_ptr<ls::HeldLease>, std::string> {
    g_said.push_back(std::format("l{} open", lid(l)));
    if (g_open_fails) return std::unexpected(std::string("no"));
    return std::make_unique<Lease>();
  };
  c.fail = [](std::string what) { g_said.push_back("fail " + what); };
  c.dred_on = [] { return g_dred; };
  c.deferred_clear = [](const ls::HostList&) { g_said.push_back("clear"); };
  c.prelude_list = [] { return lp(1); };
  ho::set_host_list_calls(c);
}

void put_back() { ho::set_host_list_calls(ho::HostListCalls{}); }

using Said = std::vector<std::string>;

}  // namespace

TEST(gpu_host_list_open_close_release) {
  stand_ins();
  {
    ls::HostList list;
    list.list = lp(0);
    CK(list.released());
    list.reset();  // clean and reused: not cleared, opened
    CK(g_said == Said{"l0 open"});
    CK(list.dirty.load() && !list.released());
    list.pix_begin_event("a");
    list.pix_begin_event("b");
    list.pix_end_event();
    CK(list.pix_depth() == 1);
    g_said.clear();
    list.close();
    CK(g_said == Said{"l0 end", "l0 close", "closed"});
    CK(list.pix_depth() == 0);
    g_said.clear();
    list.pix_end_event();  // none open: nothing recorded
    list.reset();          // dirty: cleared, the lease given back before the next is taken
    CK(g_said == Said{"clear", "given back", "l0 open"});
    const u64 id = list.id();
    CK(id != 0);
    g_said.clear();
    list.release();
    CK(g_said == Said{"clear", "given back"});
    CK(list.released() && list.id() > id && !list.dirty.load());
    g_said.clear();
  }
  CK(g_said.empty());  // nothing left to give back
  put_back();
}

TEST(gpu_host_list_failures) {
  stand_ins();
  ls::HostList list;
  list.list = lp(0);
  g_open_fails = true;
  list.open();
  CK(g_said == Said{"l0 open", "fail a host command list did not reset (no)"});
  CK(list.released() && !list.dirty.load());
  g_open_fails = false;
  list.open();
  g_close_fails = true;
  g_said.clear();
  list.close();  // the lease is not told of a close that failed
  CK(g_said == Said{"l0 close", "fail a host command list did not close (bad): a command recorded into it was invalid"});
  g_said.clear();
  ls::PreludeNotes noted;
  CK(list.prelude(noted) == nullptr);  // no fills: no prelude, nothing asked
  CK(g_said.empty() && noted.read.empty());
  put_back();
}

TEST(gpu_host_list_prelude_and_markers) {
  stand_ins();
  {
    ls::HostList list;
    list.list = lp(0);
    auto copy = std::make_shared<gpu::shadow::Shadow>();
    auto* const chunk = reinterpret_cast<ID3D12Resource*>(usize{0x100});
    list.card_fills.push_back(ls::CardFill{chunk, 16, copy, 0, 64});
    list.card_fills.push_back(ls::CardFill{chunk, 80, copy, 64, 32});
    ls::PreludeNotes noted;
    CK(list.prelude(noted) == lp(1));
    CK(g_said == Said{"l1 open", "l1 uav", "l1 copy 16 64", "l1 copy 80 32", "l1 barrier 1", "l1 close", "closed"});
    CK(noted.read.size() == 2 && noted.read[0] == reinterpret_cast<usize>(copy.get()));
    CK(list.card_fills.empty());
    g_said.clear();
    // Without device-removed data nothing is noted; PIX's text has its NULs left out.
    list.note_program([](const void*) { return std::string("draw"); }, nullptr);
    list.pix_set_marker(std::string("x\0y", 3));
    CK(g_said == Said{"marker 6 79"} && list.notes.empty());
    g_said.clear();
    g_dred = true;
    list.note_program([](const void*) { return std::string("draw"); }, nullptr);
    list.pix_set_marker(std::string(2000, 'a'));  // "pix: " and 1,019 of the a's, then the NUL
    CK(g_said == Said{"marker 10 77", "marker 2050 61"});
    CK(list.notes.size() == 2 && list.notes[0].first == "draw" && list.notes[1].first.size() == 2005);
    g_said.clear();
  }
  CK(g_said == Said{"given back"});  // the prelude's lease, at the drop
  put_back();
}
