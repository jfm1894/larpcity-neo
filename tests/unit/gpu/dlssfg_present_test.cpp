// dlssfg.rs part 3d2 on stand-ins: present off with nothing of ours left, plain, without inputs or without a camera
// of the dispatch is presented as it is (counted; the camera's line said once); with inputs, FSR's generation runs
// (configure, prepare, generate) and the generated picture and the title's wait at even steps; a failing generation
// is counted and said once, and the title's picture is shown from ours. The calls tables (dlssfg's and fsrfg's)
// saved and restored.
#include <d3d12.h>

#include <array>
#include <chrono>
#include <cstring>
#include <expected>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/ffx.h"
#include "larp/gpu/fsrfg.h"
#include "larp/gpu/resource.h"

using namespace larp;
namespace fg = larp::gpu::dlssfg;
namespace ffx = larp::gpu::ffx;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_said;
std::vector<u64> g_ffx;  // the runtime's calls by kind
u32 g_ffx_answer = ffx::kOk;
u32 g_next = 100;
u64 g_clock = 0;
u32 g_hudless = 0;
u32 g_generated = 0;

template <class T = void>
T* ptr(usize i) {
  return reinterpret_cast<T*>(i);
}
std::string n(const void* p) { return std::to_string(reinterpret_cast<usize>(p)); }

// A title texture's host copy standing for one (only its `texture` is read): storage with the texture written where
// the class keeps it (its first member); never destroyed.
const gpu::resource::HostTexture& host_texture(usize id) {
  static auto* all = new std::map<usize, void*>();
  void*& at = (*all)[id];
  if (at == nullptr) {
    at = ::operator new(sizeof(gpu::resource::HostTexture), std::align_val_t{alignof(gpu::resource::HostTexture)});
    std::memset(at, 0, sizeof(gpu::resource::HostTexture));
    ID3D12Resource* const t = ptr<ID3D12Resource>(id);
    std::memcpy(at, &t, sizeof t);
  }
  return *static_cast<const gpu::resource::HostTexture*>(at);
}

u32 __cdecl ffx_create(ffx::Context* c, ffx::Header*, const void*) {
  *c = ptr<void>(0xF5C);
  return ffx::kOk;
}
u32 __cdecl ffx_destroy(ffx::Context*, const void*) { return ffx::kOk; }
u32 __cdecl ffx_configure(ffx::Context*, const ffx::Header* d) {
  g_ffx.push_back(d->kind);
  return ffx::kOk;
}
u32 __cdecl ffx_query(ffx::Context*, ffx::Header*) { return 1; }
u32 __cdecl ffx_dispatch(ffx::Context*, const ffx::Header* d) {
  g_ffx.push_back(d->kind);
  return d->kind == ffx::kDispatchFramegeneration ? g_ffx_answer : ffx::kOk;
}
const ffx::Api g_api{ffx_create, ffx_destroy, ffx_configure, ffx_query, ffx_dispatch};

struct Calls {
  fg::DlssfgCalls before = fg::dlssfg_calls();
  gpu::fsrfg::FsrfgCalls fsr_before = gpu::fsrfg::fsrfg_calls();
  Calls() {
    g_said.clear();
    g_ffx.clear();
    g_ffx_answer = ffx::kOk;
    g_next = 100;
    g_clock = 0;
    g_hudless = 0;
    g_generated = 0;
    fg::DlssfgCalls c;
    c.log = [](int level, const std::string& text) { g_said.push_back(std::to_string(level) + " " + text); };
    c.env = [](const char*) -> std::optional<std::string> { return std::nullopt; };
    c.create_texture = [](const D3D12_RESOURCE_DESC*, i32) -> std::optional<std::expected<ID3D12Resource*, std::string>> {
      return ptr<ID3D12Resource>(g_next++);
    };
    c.desc = [](ID3D12Resource*, D3D12_RESOURCE_DESC* out) { *out = D3D12_RESOURCE_DESC{}; };
    c.release = [](ID3D12Resource*) {};
    c.release_object = [](void* o) { g_said.push_back("obj " + n(o)); };
    c.create_fence = []() -> void* { return ptr(7); };
    c.fence_completed = [](void*) -> u64 { return 0; };
    c.create_allocator = []() -> std::expected<ID3D12CommandAllocator*, std::string> {
      return ptr<ID3D12CommandAllocator>(g_next++);
    };
    c.create_list = [](ID3D12CommandAllocator*) -> std::expected<ID3D12GraphicsCommandList*, std::string> {
      return ptr<ID3D12GraphicsCommandList>(g_next++);
    };
    c.close_list = [](ID3D12GraphicsCommandList*) -> std::expected<void, std::string> { return {}; };
    c.reset_allocator = [](ID3D12CommandAllocator*) -> std::expected<void, std::string> { return {}; };
    c.reset_list = [](ID3D12GraphicsCommandList*, ID3D12CommandAllocator*) -> std::expected<void, std::string> {
      return {};
    };
    c.run_own = [](ID3D12GraphicsCommandList*, void*, u64) -> std::expected<void, std::string> { return {}; };
    c.back_buffer = [](void*) -> std::expected<ID3D12Resource*, std::string> { return ptr<ID3D12Resource>(9); };
    c.present = [](void* sc, u32) -> i32 {
      g_said.push_back("present " + n(sc));
      return 0;
    };
    c.card_times = [] { return false; };
    c.zones_begin = [](gpu::cardzones::OwnerLanded&, ID3D12GraphicsCommandList*, const char*) {};
    c.zones_close = [](gpu::cardzones::OwnerLanded&, ID3D12GraphicsCommandList*) {};
    c.zones_not_sent = [](gpu::cardzones::OwnerLanded&) {};
    c.zones_landed = [](gpu::cardzones::OwnerLanded&) {};
    c.zones_mark = [](gpu::cardzones::OwnerLanded&, ID3D12GraphicsCommandList*, const char*) {};
    c.now = [] { return fg::Instant(fg::Nanos(static_cast<i64>(g_clock))); };
    c.sleep = [](std::chrono::nanoseconds d) { g_clock += static_cast<u64>(d.count()); };
    c.start_pacer = [] {};
    c.has_host = [] { return true; };
    c.hudless_presented = [](ID3D12Resource*) -> ID3D12Resource* {
      ++g_hudless;
      return nullptr;
    };
    c.frames_generated = [] { ++g_generated; };
    fg::set_dlssfg_calls(c);
    gpu::fsrfg::FsrfgCalls f;
    f.api = [](ffx::Library) -> const ffx::Api* { return &g_api; };
    f.backend = []() -> std::optional<ffx::BackendDx12> { return ffx::BackendDx12{}; };
    f.provider = [](ffx::Library, ffx::Context*) -> std::optional<std::string> { return std::nullopt; };
    f.resource = [](ID3D12Resource* t, u32 state) {
      ffx::Resource r;
      r.resource = t;
      r.state = state;
      return r;
    };
    f.log = [](int, const std::string&) {};
    gpu::fsrfg::set_fsrfg_calls(f);
    fg::detail::reset_for_tests();
    fg::detail::reset_presenting_for_tests();
  }
  ~Calls() {
    fg::detail::reset_presenting_for_tests();
    fg::detail::reset_for_tests();
    fg::detail::InputState& in = fg::detail::inputs_state();
    {
      std::lock_guard held(in.submitted_lock);
      in.submitted.reset();
    }
    fg::set_dlssfg_calls(before);
    gpu::fsrfg::set_fsrfg_calls(fsr_before);
  }
  Calls(const Calls&) = delete;
  Calls& operator=(const Calls&) = delete;
};

// FSR offered and asked for, one generated to each frame.
void fsr_wanted() {
  fg::detail::State& s = fg::detail::state();
  s.offered[fg::index(fg::Generator::Fsr)].set(3u);
  s.asked_generator.store(2);
  s.asked.store(1);
}

// Inputs whose camera is the dispatch's (or none), submitted.
void submit(bool camera) {
  auto copies = std::make_shared<fg::InputCopies>();
  copies->depth = ptr<ID3D12Resource>(60);
  copies->vectors = ptr<ID3D12Resource>(61);
  fg::Inputs i;
  i.copies = std::move(copies);
  i.render = {32, 32};
  i.vectors_size = {32, 32};
  i.planes = {0.1f, 1000.0f};
  i.fov = static_cast<f32>(60.0 * (std::numbers::pi / 180.0));
  if (camera) {
    fg::Camera c;
    c.matrix = {{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}};
    c.near_plane = 0.1f;
    c.far_plane = 1000.0f;
    c.fov_degrees = 60.0f;
    c.aspect = 1.0f;
    i.camera = c;
  }
  fg::detail::InputState& in = fg::detail::inputs_state();
  std::lock_guard held(in.submitted_lock);
  in.submitted = std::move(i);
}

bool present(bool plain = false) {
  return fg::present(ptr(5), host_texture(501), {}, {64, 64}, {64, 64}, 28, plain);
}

}  // namespace

TEST(dlssfg_present_off_plain_without_inputs_or_camera_is_presented_as_it_is) {
  Calls calls;
  fg::detail::PresentingState& s = fg::detail::presenting_state();
  // Off, nothing of ours left: the colour without the interface is taken all the same.
  CK(!present() && g_hudless == 1 && !s.presenting.has_value());
  fsr_wanted();
  CK(!present(true) && s.presenting.has_value() && s.stepped_aside.load() == 1 && s.title_frames.load() == 1);
  CK(!present() && s.no_inputs.load() == 1);
  g_said.clear();
  submit(false);
  CK(!present());
  submit(false);
  CK(!present());
  CK(s.no_camera.load() == 2 && s.title_frames.load() == 4);
  // Said once: the camera's line.
  CK(g_said.size() == 1 && g_said[0].starts_with("2 frame generation: the title's viewport record is not the camera") &&
     g_said[0].ends_with(" camera=None planes=[0.1, 1000.0] fov=1.0471976"));
  std::lock_guard held(s.lock);
  CK(s.presenting->anew && !s.presenting->earlier.has_value());
}

TEST(dlssfg_present_generates_with_fsr_and_queues_what_waits) {
  Calls calls;
  fsr_wanted();
  fg::detail::PresentingState& s = fg::detail::presenting_state();
  CK(!present());  // switched on: no inputs yet
  g_clock = 16'000'000;
  submit(true);
  g_ffx.clear();
  CK(present());
  // The context's configuration, AMD's preparation and the generation.
  CK(g_ffx.size() == 3 && g_ffx[0] == ffx::kConfigureFramegeneration &&
     g_ffx[1] == ffx::kDispatchFramegenerationPrepareV2 && g_ffx[2] == ffx::kDispatchFramegeneration);
  CK(s.generated[fg::index(fg::Generator::Fsr)].load() == 1 && s.resets.load() == 1 && g_generated == 1);
  CK(fg::features_made(fg::Generator::Fsr) >= 1);
  std::lock_guard held(s.lock);
  const fg::Presenting& p = *s.presenting;
  CK(!p.anew && p.failures == 0 && p.earlier.has_value() && p.feature != nullptr);
  // The title's own waits half its frame time (the interval, 16 ms then smoothed) after this present.
  CK(p.waiting.size() == 1 && p.waiting[0].second.kept &&
     p.waiting[0].first == fg::Instant(fg::Nanos(16'000'000)) + p.interval / 2);
}

TEST(dlssfg_present_failing_generation_is_counted_and_said_once) {
  Calls calls;
  fsr_wanted();
  fg::detail::PresentingState& s = fg::detail::presenting_state();
  CK(!present());
  g_ffx_answer = 0x8000'0002u;
  g_said.clear();
  for (u32 k = 0; k < 2; ++k) {
    g_clock += 16'000'000;
    submit(true);
    // Shown from ours: the title's picture is in it.
    CK(present());
  }
  CK(s.failed[fg::index(fg::Generator::Fsr)].load() == 2 && s.generated[fg::index(fg::Generator::Fsr)].load() == 0);
  usize errors = 0;
  for (const std::string& l : g_said) {
    if (l.starts_with("3 FSR frame generation: the generation returned FidelityFX 2147483650; the frame is presented as it is")) {
      ++errors;
    }
  }
  CK(errors == 1 && g_generated == 0);
  std::lock_guard held(s.lock);
  CK(s.presenting->failures == 2 && s.presenting->anew && !s.presenting->earlier.has_value());
}
