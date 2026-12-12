// fsr.rs: the Rust's own tests (the two variables' parsers), the version chain, the legacy states, and a context made,
// dispatched into a list that holds it and destroyed once the last share goes, on stand-in runtime entry points; the
// calls table saved and restored.
#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/fsr.h"

using namespace larp;
namespace fs = larp::gpu::fsr;
namespace fx = larp::gpu::ffx;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

int g_destroyed = 0;
u32 g_flags_made = 0;
std::vector<std::shared_ptr<void>> g_held;

u32 __cdecl t_create(fx::Context* context, fx::Header* header, const void*) {
  g_flags_made = reinterpret_cast<const fs::CreateUpscale*>(header)->flags;
  *context = reinterpret_cast<fx::Context>(0x1234);
  return fx::kOk;
}
u32 __cdecl t_destroy(fx::Context* context, const void*) {
  g_destroyed += *context == reinterpret_cast<fx::Context>(0x1234) ? 1 : 100;
  return fx::kOk;
}
u32 __cdecl t_configure(fx::Context*, const fx::Header*) { return fx::kOk; }
u32 __cdecl t_query(fx::Context*, fx::Header* header) { return header->next == nullptr ? fx::kOk : fx::kError; }
u32 __cdecl t_dispatch(fx::Context*, const fx::Header* header) {
  const auto* d = reinterpret_cast<const fs::DispatchUpscale*>(header);
  return d->command_list == reinterpret_cast<void*>(0xC0) && d->resources[6].state == fx::kStateUnorderedAccess
             ? fx::kOk
             : fx::kError;
}
const fx::Api kApi{t_create, t_destroy, t_configure, t_query, t_dispatch};

struct Calls {
  fs::FsrCalls before = fs::fsr_calls();
  Calls() {
    fs::FsrCalls c;
    c.env = [](const char* name) -> std::optional<std::string> {
      if (std::string_view(name) == "LARP_FSR_AUTO_EXPOSURE") return std::string("off");
      return std::nullopt;
    };
    c.api = [](fx::Library) -> const fx::Api* { return &kApi; };
    c.backend = []() -> std::optional<fx::BackendDx12> { return fx::BackendDx12{}; };
    c.provider = [](fx::Library, fx::Context*) -> std::optional<std::string> { return std::string("FSR 3.1.4"); };
    c.resource = [](ID3D12Resource* h, u32 state) {
      fx::Resource r;
      r.resource = h;
      r.state = state;
      return r;
    };
    c.with_state = [](gpu::object::This, const fs::StateBody& body) {
      body(reinterpret_cast<const gpu::list::HostList*>(0x10), nullptr);
    };
    c.input_resource = [](const gpu::list::HostList*, gpu::object::This r) {
      return reinterpret_cast<ID3D12Resource*>(const_cast<gpu::object::Object*>(r));
    };
    c.output_resource = c.input_resource;
    c.command_list = [](const gpu::list::HostList*) { return reinterpret_cast<void*>(0xC0); };
    c.hold = [](const gpu::list::HostList*, std::shared_ptr<void> thing) { g_held.push_back(std::move(thing)); };
    c.log = [](int, const std::string&) {};
    fs::set_fsr_calls(c);
    fs::detail::reset_for_tests();
  }
  ~Calls() {
    g_held.clear();
    fs::detail::reset_for_tests();
    fs::set_fsr_calls(before);
  }
};

}  // namespace

TEST(fsr_auto_exposure_override_only_disables_explicitly) {
  CK(!fs::parse_without_auto_exposure(std::nullopt));
  CK(!fs::parse_without_auto_exposure("1"));
  CK(!fs::parse_without_auto_exposure("on"));
  CK(!fs::parse_without_auto_exposure(" true "));
  CK(fs::parse_without_auto_exposure("0"));
  CK(fs::parse_without_auto_exposure(" off "));
  CK(fs::parse_without_auto_exposure("FALSE"));
  CK(fs::parse_without_auto_exposure("no"));
}

TEST(fsr_pre_exposure_override_accepts_only_positive_finite_floats) {
  CK(fs::parse_pre_exposure(std::nullopt) == std::nullopt);
  CK(fs::parse_pre_exposure("0.25") == std::optional<f32>(0.25f));
  CK(fs::parse_pre_exposure(" 1.0 ") == std::optional<f32>(1.0f));
  CK(fs::parse_pre_exposure("+0.5") == std::optional<f32>(0.5f));
  CK(fs::parse_pre_exposure("0") == std::nullopt);
  CK(fs::parse_pre_exposure("-0.25") == std::nullopt);
  CK(fs::parse_pre_exposure("NaN") == std::nullopt);
  CK(fs::parse_pre_exposure("inf") == std::nullopt);
  CK(fs::parse_pre_exposure("invalid") == std::nullopt);
  CK(fs::parse_pre_exposure("+-1") == std::nullopt);
  CK(fs::parse_pre_exposure("1e") == std::nullopt);
}

TEST(fsr_title_version_and_legacy_states) {
  fs::UpscaleVersion v;
  v.header.kind = fx::kCreateUpscaleVersion;
  v.version = (1u << 22) | (2u << 12) | 3u;
  fx::BackendDx12 b;
  b.header.kind = fx::kCreateBackendDx12;
  b.header.next = &v.header;
  fs::CreateUpscale c;
  c.header.kind = fx::kCreateUpscale;
  c.header.next = &b.header;
  CK(fs::detail::title_version(reinterpret_cast<const u8*>(&c)) == std::optional<u32>(v.version));
  b.header.next = nullptr;
  CK(fs::detail::title_version(reinterpret_cast<const u8*>(&c)) == std::nullopt);
  CK(fs::detail::legacy_state(fx::kStateUnorderedAccess | fx::kStateComputeRead) == 0x48);
  CK(fs::detail::legacy_state(1u << 0) == 0);
  CK(fs::detail::legacy_state((1u << 8) | (1u << 9)) == 0x14);
}

TEST(fsr_context_made_dispatched_held_and_destroyed_after_its_last_share) {
  Calls calls;
  g_destroyed = 0;
  fs::CreateUpscale title;
  title.header.kind = fx::kCreateUpscale;
  title.flags = fs::kAutoExposure | fs::kDepthInverted;
  {
    auto [ctx, result] = fs::create(fx::Library::Amd, reinterpret_cast<const u8*>(&title));
    CK(result == fx::kOk);
    CK(ctx.runtime != nullptr);
    // LARP_FSR_AUTO_EXPOSURE=off takes the flag away on AMD's runtime.
    CK(g_flags_made == fs::kDepthInverted);
    CK(fs::version(fx::Library::Amd) == std::optional<std::string>("FSR 3.1.4"));
    std::array<u64, 5> q{fx::kQueryUpscaleJitterPhaseCount, 0x99, 0, 0, 0};
    CK(fs::query(ctx, reinterpret_cast<u8*>(q.data())) == std::optional<u32>(fx::kOk));
    q[0] = 0x77;
    CK(fs::query(ctx, reinterpret_cast<u8*>(q.data())) == std::nullopt);
    fs::DispatchUpscale d;
    d.header.kind = fx::kDispatchUpscale;
    for (usize i = 0; i < 7; ++i) d.resources[i].resource = reinterpret_cast<void*>(0x100 * (i + 1));
    d.resources[6].state = fx::kStateUnorderedAccess;
    CK(fs::dispatch(ctx, 0, reinterpret_cast<const u8*>(&d), nullptr) == fx::kOk);
    CK(g_held.size() == 1);
  }
  // The title's share went; the list's holds the context until it has run.
  CK(g_destroyed == 0);
  g_held.clear();
  CK(g_destroyed == 1);
  const fs::detail::Counts c = fs::detail::counts();
  CK(c.created >= 1 && c.destroyed >= 1 && c.evaluated >= 1);
}
