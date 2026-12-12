// fsrfg.rs: the creation flags, and a context made (its chain of descriptions, provider and memory), three frames
// generated (configuration, preparation and generation naming one frame number; DittoSR's first preparation) and
// destroyed with its last copy, on stand-in runtime entry points; the calls table and ffx's api put back.
#include <array>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/fsrfg.h"

using namespace larp;
namespace fg = larp::gpu::fsrfg;
namespace fx = larp::gpu::ffx;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_calls;
fx::Context const kHandle = reinterpret_cast<fx::Context>(0x5150);

u32 __cdecl t_create(fx::Context* context, fx::Header* header, const void* alloc) {
  std::string chain;
  for (fx::Header* p = header; p != nullptr; p = p->next) chain += std::to_string(p->kind) + ",";
  const auto* d = reinterpret_cast<const fg::detail::CreateDesc*>(header);
  g_calls.push_back("create " + chain + " " + std::to_string(d->flags) + " " + std::to_string(d->display[0]) + " " +
                    std::to_string(d->format) + (alloc == nullptr ? "" : " alloc"));
  *context = kHandle;
  return fx::kOk;
}
u32 __cdecl t_destroy(fx::Context* context, const void*) {
  g_calls.push_back(*context == kHandle ? "destroy" : "destroy?");
  return 5;
}
u32 __cdecl t_configure(fx::Context*, const fx::Header* header) {
  const auto* d = reinterpret_cast<const fg::detail::Configure*>(header);
  g_calls.push_back("configure " + std::to_string(d->frame) + " " + std::to_string(d->flags) + " " +
                    std::to_string(d->rect[2]));
  return fx::kOk;
}
u32 __cdecl t_query(fx::Context*, fx::Header* header) {
  if (header->kind == fx::kQueryGetProviderVersion) {
    reinterpret_cast<fx::ProviderVersion*>(header)->name = "FSR 4.0.2";
    return fx::kOk;
  }
  reinterpret_cast<fg::detail::MemoryQuery*>(header)->usage->total = 3u << 20;
  return fx::kOk;
}
u32 __cdecl t_dispatch(fx::Context*, const fx::Header* header) {
  if (header->kind == fx::kDispatchFramegeneration) {
    const auto* d = reinterpret_cast<const fg::detail::Generate*>(header);
    g_calls.push_back("generate " + std::to_string(d->frame) + " " + std::to_string(d->transfer) + " " +
                      std::to_string(d->outputs[0].state));
    return d->frame == 2 ? 7u : fx::kOk;
  }
  const auto* d = reinterpret_cast<const fg::detail::Prepare*>(header);
  g_calls.push_back("prepare " + std::to_string(header->kind) + " " + std::to_string(d->frame) + " " +
                    std::to_string(d->vectors_scale[0]));
  return fx::kOk;
}
const fx::Api kApi{t_create, t_destroy, t_configure, t_query, t_dispatch};

const fx::Api* t_api(fx::Library) { return &kApi; }
std::optional<fx::BackendDx12> t_backend() {
  return fx::BackendDx12{fx::Header{fx::kCreateBackendDx12, nullptr}, reinterpret_cast<void*>(0xD0)};
}
fx::Resource t_resource(ID3D12Resource* texture, u32 state) {
  fx::Resource r;
  r.resource = texture;
  r.state = state;
  return r;
}
std::vector<std::string> g_lines;
void t_log(int level, const std::string& text) { g_lines.push_back(std::to_string(level) + " " + text); }

}  // namespace

TEST(fsrfg_flags_of_inputs_and_picture) {
  CK(fg::flags(false, false, false, 28) == 0);
  CK(fg::flags(true, false, false, 28) == fg::kDepthInverted);
  CK(fg::flags(false, true, true, 28) == (fg::kMotionVectorsJittered | fg::kMotionVectorsAtOutput));
  CK(fg::flags(false, false, false, 10) == fg::kHighDynamicRange);
  CK(fg::flags(true, true, true, 10) == 0x2e);
}

TEST(fsrfg_context_made_generates_numbered_frames_and_is_destroyed_with_its_last_copy) {
  const fg::FsrfgCalls before = fg::fsrfg_calls();
  fg::FsrfgCalls c;
  c.api = t_api;
  c.backend = t_backend;
  c.resource = t_resource;
  c.provider = [](fx::Library, fx::Context* context) -> std::optional<std::string> {
    return *context == kHandle ? std::optional<std::string>("FSR 4.0.2") : std::nullopt;
  };
  c.log = t_log;
  fg::set_fsrfg_calls(c);
  g_calls.clear();
  g_lines.clear();
  {
    std::expected<fg::Context, std::string> made = fg::Context::make(fx::Library::Amd, {1920, 1080}, 10, {960, 540}, 8);
    CK(made.has_value());
    CK(made->provider == "FSR 4.0.2");
    CK(made->memory == (3u << 20));
    CK(made->library() == fx::Library::Amd);
    CK(g_calls.size() == 1);
    CK(g_calls[0] == "create 131073,131086,2, 8 1920 4");
    fg::Frame f;
    f.size = {1920, 1080};
    f.format = 10;
    f.vectors_scale = {0.0f, 2.0f};
    f.output = reinterpret_cast<ID3D12Resource*>(0x40);
    CK(made->generate(reinterpret_cast<ID3D12GraphicsCommandList*>(0x80), f).has_value());
    CK(made->generate(reinterpret_cast<ID3D12GraphicsCommandList*>(0x80), f).has_value());
    const std::expected<void, std::string> third = made->generate(reinterpret_cast<ID3D12GraphicsCommandList*>(0x80), f);
    CK(!third.has_value() && third.error() == "the generation returned FidelityFX 7");
    CK(made->next_frame() == 3);
    CK(g_calls[1] == "configure 0 8 1920");
    CK(g_calls[2] == "prepare 131084 0 1.000000");
    CK(g_calls[3] == "generate 0 2 2");
    CK(g_calls[9] == "generate 2 2 2");
    fg::Context copy = *made;
    made = std::unexpected(std::string("gone"));
    CK(g_calls.size() == 10);
  }
  CK(g_calls.size() == 11 && g_calls[10] == "destroy");
  CK(g_lines.size() == 1 && g_lines[0] == "2 frame generation: the context could not be destroyed result=5 generator=FSR");
  g_calls.clear();
  {
    std::expected<fg::Context, std::string> ditto = fg::Context::make(fx::Library::Ditto, {64, 64}, 28, {64, 64}, 0);
    CK(ditto.has_value());
    fg::Frame f;
    CK(ditto->generate(nullptr, f).has_value());
    CK(g_calls[2] == "prepare " + std::to_string(fx::kDispatchFramegenerationPrepare) + " 0 1.000000");
    CK(g_calls[3] == "generate 0 0 2");
  }
  c.api = [](fx::Library) -> const fx::Api* { return nullptr; };
  fg::set_fsrfg_calls(c);
  CK(fg::Context::make(fx::Library::Amd, {1, 1}, 28, {1, 1}, 0).error() == "no FidelityFX runtime");
  c.api = t_api;
  c.backend = []() -> std::optional<fx::BackendDx12> { return std::nullopt; };
  fg::set_fsrfg_calls(c);
  CK(fg::Context::make(fx::Library::Amd, {1, 1}, 28, {1, 1}, 0).error() == "no host device");
  fg::set_fsrfg_calls(before);
}
