// host.rs's texture sends ahead of a submission (host_texsends.cpp, gpu-host-15b2) on stand-in calls: the mip handles'
// upload and card copy in one list, each texture moved once to the copy state it needs and back to its resting
// state, the handle's slots made again behind them; a drain's uploads of one texture twice moving it once each way,
// its upload buffers retired and the released texture's slot lingered and made null once its submission finished;
// object uploads bracketed once per texture; no list said through fail (a stand-in that returns); card_ready made
// once; the real table filled and fill_texsends_hooks setting shadow's card_ready. Every table is put back.
#include "larp/gpu/host_texsends.h"

#include <windows.h>
#include <unknwn.h>

#include <format>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/shadow_lookup.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;
namespace te = larp::gpu::texevents;
namespace mips = larp::gpu::mips;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_said;
int g_next = 1;
bool g_no_list = false;
int g_card_works = 0;
std::vector<std::unique_ptr<std::string>> g_lists;
std::vector<mips::Op> g_ops;
std::optional<te::Drained> g_drained;
std::vector<std::pair<u64, ho::HostedRef>> g_lingered;
std::vector<te::ObjectUpload> g_objects;

void say(std::string s) { g_said.push_back(std::move(s)); }
const std::string& name(const void* p) { return *static_cast<const std::string*>(p); }

struct Lease final : ls::HeldLease {
  void closed() noexcept override {}
};

// Textures and buffers: names. A registry texture: its texture, whether it had a drain, its resting state.
std::string g_t1 = "T1", g_t2 = "T2";
ID3D12Resource* res(std::string& s) { return reinterpret_cast<ID3D12Resource*>(&s); }
// Upload buffers: counted COM fakes (ResourceRef adds and releases references), never let go.
struct Buf final : IUnknown {
  explicit Buf(const char* n) : name(n) {}
  std::string name;
  ULONG refs = 1;
  HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void** out) override {
    *out = nullptr;
    return E_NOINTERFACE;
  }
  ULONG STDMETHODCALLTYPE AddRef() override { return ++refs; }
  ULONG STDMETHODCALLTYPE Release() override { return --refs; }
};
Buf g_b1("B1"), g_b2("B2");
ID3D12Resource* buf(Buf& b) {
  b.AddRef();
  return reinterpret_cast<ID3D12Resource*>(static_cast<IUnknown*>(&b));
}
const std::string& bname(const void* p) {
  return static_cast<Buf*>(static_cast<IUnknown*>(const_cast<void*>(p)))->name;
}
struct FakeHosted {
  std::string* tex;
  bool ready;
  u32 rest;
};
FakeHosted g_h1{&g_t1, false, 0xc0}, g_h2{&g_t2, true, 0xc0};
ho::HostedRef hosted(FakeHosted& f) {
  return ho::HostedRef(reinterpret_cast<te::Hosted*>(&f), [](te::Hosted*) {});
}
FakeHosted* of(const ho::HostedRef& h) { return reinterpret_cast<FakeHosted*>(h.get()); }
std::string hname(const ho::HostedRef& h) { return *of(h)->tex; }

ho::ListsCalls lists() {
  ho::ListsCalls c;
  c.closed_list = [](usize, ID3D12Device*) -> std::expected<ID3D12GraphicsCommandList*, ho::WinError> {
    if (g_no_list) return std::unexpected(ho::error_from_hresult(static_cast<i32>(0x80004005u)));
    g_lists.push_back(std::make_unique<std::string>(std::format("L{}", g_next++)));
    return reinterpret_cast<ID3D12GraphicsCommandList*>(g_lists.back().get());
  };
  c.open = [](usize, ID3D12GraphicsCommandList*) -> std::expected<std::unique_ptr<ls::HeldLease>, ho::WinError> {
    return std::make_unique<Lease>();
  };
  c.cast_command_list = [](ID3D12GraphicsCommandList* l) -> std::expected<ID3D12CommandList*, ho::WinError> {
    return reinterpret_cast<ID3D12CommandList*>(l);
  };
  c.close = [](ID3D12GraphicsCommandList*) -> std::expected<void, ho::WinError> { return {}; };
  c.create_fence = [](ID3D12Device*) -> ID3D12Fence* { return nullptr; };
  c.layer = [](ID3D12GraphicsCommandList*, bool, const char*) {};
  c.layer_close = [](ID3D12GraphicsCommandList*) {};
  c.made_at = [](const char*, u64) {};
  c.release = [](void*) {};
  c.add_ref = [](void*) {};
  c.log = [](Level, std::string_view t) { say(std::format("log {}", t)); };
  return c;
}

ho::SendCalls sends() {
  ho::SendCalls c;
  c.graphics_send = [](ho::Host&, usize kind, const std::function<bool(const ho::Touch&)>&) {
    say(std::format("graphics_send {}", kind));
  };
  c.execute = [](void* queue, ID3D12CommandList* l) { say(std::format("execute {} {}", name(queue), name(l))); };
  c.now = [] { return u64{0}; };
  c.fail = [](std::string what) { say("fail " + what); };
  return c;
}

ho::TexSendCalls texsends() {
  ho::TexSendCalls c;
  c.mips_submission = [] {};
  c.mips_take = [] { return std::exchange(g_ops, {}); };
  c.mips_sent = [](u64 handle) { say(std::format("mips sent {}", handle)); };
  c.mips_remade = [](u64) {};
  c.tex_take = [] { return std::exchange(g_drained, std::nullopt); };
  c.tex_due = [] { return std::vector<u64>{}; };
  c.lingered = [](u64 finished) {
    say(std::format("lingered {}", finished));
    return std::exchange(g_lingered, {});
  };
  c.linger = [](u64 handle, ho::HostedRef h, u64 number) {
    say(std::format("linger {} {} {}", handle, hname(h), number));
    g_lingered.emplace_back(handle, std::move(h));
  };
  c.tex_nulled = [] { say("nulled"); };
  c.shader_read = []() -> u32 { return 0xc0; };
  c.take_objects = [] { return std::exchange(g_objects, {}); };
  c.handle_sent = [](u64 handle, const ho::HostedRef& h) { say(std::format("handle_sent {} {}", handle, hname(h))); };
  c.slots_showing = [](u64 handle) { return std::vector<u64>{handle + 1}; };
  c.hosted_texture = [](const ho::HostedRef& h) { return res(*of(h)->tex); };
  c.hosted_made = [](const ho::HostedRef& h) { return res(*of(h)->tex); };
  c.hosted_ready = [](const ho::HostedRef& h) { return of(h)->ready; };
  c.hosted_rest = [](const ho::HostedRef& h) { return of(h)->rest; };
  c.hosted_drained = [](const ho::HostedRef& h) { of(h)->ready = true; };
  c.hosted_set_sent = [](const ho::HostedRef& h, u64 number) { say(std::format("sent {} {}", hname(h), number)); };
  c.upload_copies = [](const te::Upload&) -> std::optional<std::vector<std::pair<u32, ho::Footprint>>> {
    return std::vector<std::pair<u32, ho::Footprint>>{{0, ho::Footprint{}}};
  };
  c.mirror_now = [](u64 handle) { say(std::format("mirror {}", handle)); };
  c.unmake_shown = [](u64 handle, ID3D12Resource* t) {
    say(std::format("unmake {} {}", handle, name(t)));
    return true;
  };
  c.remake = [](u64 slot) { say(std::format("remake {}", slot)); };
  c.slot_nulled = [](u64) {};
  c.host_texture = [](const larp::gpu::resource::HostTexture&) { return res(g_t1); };
  c.bracket = [](const larp::gpu::resource::HostTexture&) {
    say("bracket");
    return std::pair<std::vector<larp::gpu::barriers::Texture>, std::vector<larp::gpu::barriers::Texture>>{
        std::vector<larp::gpu::barriers::Texture>(1), std::vector<larp::gpu::barriers::Texture>(1)};
  };
  c.record_textures = [](ID3D12GraphicsCommandList* l, std::span<const larp::gpu::barriers::Texture> b) {
    say(std::format("record {} {}", name(l), b.size()));
  };
  c.transitions = [](ID3D12GraphicsCommandList* l, std::span<const ho::Transition> b) {
    std::string s = "barriers " + name(l);
    for (const ho::Transition& t : b) s += std::format(" {}:{:x}>{:x}", name(t.resource), t.before, t.after);
    say(s);
  };
  c.copy_from_buffer = [](ID3D12GraphicsCommandList* l, ID3D12Resource* t, u32 sub, ID3D12Resource* b,
                          const ho::Footprint&) { say(std::format("copy {} {}[{}] <- {}", name(l), name(t), sub, bname(b))); };
  c.copy_texture = [](ID3D12GraphicsCommandList* l, ID3D12Resource* to, u32 to_sub, ID3D12Resource* from,
                      u32 from_sub) {
    say(std::format("copy {} {}[{}] <- {}[{}]", name(l), name(to), to_sub, name(from), from_sub));
  };
  c.retire_buffer = [](te::ResourceRef b) {
    say(std::format("retire {}", bname(b.get())));
  };
  c.retire_host = [](std::shared_ptr<larp::gpu::resource::HostTexture>) { say("retire host"); };
  c.make_card_work = [](ho::Host&) -> std::expected<ho::CardWork, ho::WinError> {
    ++g_card_works;
    return ho::CardWork{};
  };
  return c;
}

std::string g_graphics = "G", g_compute = "K";

// Runs `body` on the stand-ins with a host of names; the pools, the clock and the tables put back after.
template <class F>
void with_stand_ins(F&& body) {
  const ho::ListsCalls saved_lists = ho::lists_calls();
  const ho::SendCalls saved_sends = ho::send_calls();
  const ho::TexSendCalls saved_tex = ho::texsend_calls();
  ho::set_lists_calls(lists());
  ho::set_send_calls(sends());
  ho::set_texsend_calls(texsends());
  ho::detail::reset_card_clock();
  g_said.clear();
  g_next = 1;
  ho::Host host;
  host.queues = {&g_graphics, &g_compute};
  body(host);
  host.queues = {nullptr, nullptr};
  {
    ho::ListPools& p = ho::list_pools();
    std::vector<ho::SmallList> kept = std::move(p.small_lists);
    p.small_lists.clear();
  }
  ho::detail::reset_card_clock();
  ho::set_lists_calls(saved_lists);
  ho::set_send_calls(saved_sends);
  ho::set_texsend_calls(saved_tex);
  g_lists.clear();
}

}  // namespace

TEST(gpu_host_texsends_mips_one_list) {
  g_no_list = false;
  g_h1.ready = false;
  g_h2.ready = true;
  with_stand_ins([](ho::Host& host) {
    mips::Op up;
    up.kind = mips::Op::Kind::Upload;
    up.into = hosted(g_h1);
    up.buffer = te::ResourceRef::adopt(buf(g_b1));
    up.copies = {{2, ho::Footprint{}}};
    mips::Op copy;
    copy.kind = mips::Op::Kind::Copy;
    copy.from = hosted(g_h1);
    copy.into = hosted(g_h2);
    copy.subresources = {{0, 1}};
    mips::Op shows;
    shows.kind = mips::Op::Kind::Shows;
    shows.handle = 7;
    shows.into = hosted(g_h2);
    g_ops.push_back(std::move(up));
    g_ops.push_back(std::move(copy));
    g_ops.push_back(std::move(shows));
    ho::mips_send(host, 4);
    const std::vector<std::string> want{"graphics_send 2", "copy L1 T1[2] <- B1", "barriers L1 T1:400>800 T2:c0>400",
                                       "copy L1 T2[1] <- T1[0]", "barriers L1 T1:800>c0 T2:400>c0", "execute G L1",
                                       "sent T2 4", "handle_sent 7 T2", "mips sent 7", "retire B1", "remake 8"};
    CK(g_said == want);
    CK(g_h1.ready && ho::list_pools().small_lists.size() == 1 && ho::list_pools().small_lists[0].number == 4);
  });
}

TEST(gpu_host_texsends_drain_and_linger) {
  g_no_list = false;
  g_h1.ready = true;
  with_stand_ins([](ho::Host& host) {
    te::Drained d;
    d.unbind.emplace_back(9, hosted(g_h2));
    for (int i = 0; i < 2; ++i) {
      te::Upload u;
      u.hosted = hosted(g_h1);
      u.from = te::ResourceRef::adopt(buf(i == 0 ? g_b1 : g_b2));
      d.uploads.push_back(std::move(u));
    }
    d.mirrors = {11};
    g_drained = std::move(d);
    ho::retirement().finished.store(0);
    ho::texture_send(host, 3);
    const std::vector<std::string> want{"linger 9 T2 3",     "graphics_send 1", "barriers L1 T1:c0>400",
                                       "copy L1 T1[0] <- B1", "copy L1 T1[0] <- B2", "barriers L1 T1:400>c0",
                                       "execute G L1",       "sent T1 3",       "retire B1",
                                       "retire B2",          "mirror 11",       "lingered 0",
                                       "unmake 9 T2",        "nulled"};
    CK(g_said == want);
  });
}

TEST(gpu_host_texsends_objects_and_no_list) {
  with_stand_ins([](ho::Host& host) {
    // Two uploads into one host copy: bracketed once. (A fake host copy: never read but through the stand-ins.)
    static int fake_host = 0;
    auto host_copy = std::shared_ptr<larp::gpu::resource::HostTexture>(
        reinterpret_cast<larp::gpu::resource::HostTexture*>(&fake_host), [](larp::gpu::resource::HostTexture*) {});
    for (int i = 0; i < 2; ++i) {
      te::ObjectUpload u;
      u.host = host_copy;
      u.buffer = te::ResourceRef::adopt(buf(i == 0 ? g_b1 : g_b2));
      u.copies = {{static_cast<u32>(i), ho::Footprint{}}};
      g_objects.push_back(std::move(u));
    }
    ho::object_send(host, 6);
    const std::vector<std::string> want{"graphics_send 3", "bracket",        "record L1 1", "copy L1 T1[0] <- B1",
                                       "copy L1 T1[1] <- B2", "record L1 1", "execute G L1", "retire B1",
                                       "retire host",      "retire B2",      "retire host"};
    CK(g_said == want);
    g_said.clear();
    g_no_list = true;
    mips::Op shows;
    shows.kind = mips::Op::Kind::Shows;
    shows.handle = 1;
    shows.into = hosted(g_h1);
    g_ops.push_back(std::move(shows));
    ho::mips_send(host, 2);
    CK(g_said.size() == 3 && g_said[2] == "fail no host list for the mip handles' copies");
    g_no_list = false;
  });
}

TEST(gpu_host_texsends_card_ready_once) {
  with_stand_ins([](ho::Host& host) {
    ho::detail::reset_card_ready();
    g_card_works = 0;
    CK(ho::card_ready(host) && ho::card_ready(host) && g_card_works == 1);
    CK(ho::card_work_there());
    {
      ho::CardWorkSlot& slot = ho::card_work();
      std::lock_guard lock(slot.mu);
      slot.work.reset();
    }
    ho::detail::reset_card_ready();
  });
}

TEST(gpu_host_texsends_real_and_hooks) {
  const ho::TexSendCalls r = ho::real_texsend_calls();
  CK(r.tex_take != nullptr && r.mips_take != nullptr && r.take_objects != nullptr && r.hosted_texture != nullptr &&
     r.bracket != nullptr && r.transitions != nullptr && r.copy_from_buffer != nullptr && r.retire_buffer != nullptr &&
     r.make_card_work != nullptr && r.slot_nulled != nullptr);
  const auto saved = larp::gpu::shadow::lookup_hooks();
  ho::fill_texsends_hooks();
  CK(larp::gpu::shadow::lookup_hooks().card_ready != nullptr);
  larp::gpu::shadow::set_lookup_hooks(saved);
}
