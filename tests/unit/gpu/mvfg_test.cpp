// mvfg.rs: the read and write formats, the embedded shader, a context made and three generations recorded on stand-in
// D3D12 entries (the shared objects made once; no frame before, then the passes; the frame copied as the frame
// before; its textures let go with its last copy), interface, and install()'s wiring; the calls table put back.
#include <d3d12.h>

#include <array>
#include <map>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/mvfg.h"

using namespace larp;
namespace mv = larp::gpu::mvfg;
namespace ho = larp::gpu::host;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

usize g_next = 1;
std::map<usize, D3D12_RESOURCE_DESC> g_descs;
int g_released = 0, g_compiled = 0, g_dispatches = 0, g_copies = 0, g_pipelines_set = 0;
std::vector<u32> g_dispatch_x;

void* made() { return reinterpret_cast<void*>((g_next++) << 4); }

mv::MvfgCalls stand_ins() {
  mv::MvfgCalls c;
  c.env = [](const char*) -> std::optional<std::string> { return std::string(" nogap ,mvflip"); };
  c.log = [](int, const std::string&) {};
  c.host_device = []() { return reinterpret_cast<ID3D12Device*>(0x10); };
  c.serialize_root_signature = [](const D3D12_ROOT_SIGNATURE_DESC*)
      -> std::expected<std::optional<std::vector<u8>>, ho::WinError> { return std::vector<u8>{1, 2, 3}; };
  c.create_root_signature = [](ID3D12Device*, u32, const u8*, usize)
      -> std::expected<ID3D12RootSignature*, ho::WinError> { return static_cast<ID3D12RootSignature*>(made()); };
  c.create_descriptor_heap = [](ID3D12Device*, const D3D12_DESCRIPTOR_HEAP_DESC* d)
      -> std::expected<ID3D12DescriptorHeap*, ho::WinError> {
    if (d->NumDescriptors != 16 * 96) return std::unexpected(ho::error_empty());
    return static_cast<ID3D12DescriptorHeap*>(made());
  };
  c.heap_cpu_start = [](ID3D12DescriptorHeap*) -> usize { return 0x1000; };
  c.heap_gpu_start = [](ID3D12DescriptorHeap*) -> u64 { return 0x2000; };
  c.increment_size = [](ID3D12Device*, u32) -> u32 { return 32; };
  c.compile = [](std::string_view source, const char*, const char*) -> std::expected<std::vector<u8>, ho::WinError> {
    ++g_compiled;
    return std::vector<u8>(source.begin(), source.begin() + 12);
  };
  c.create_compute_pipeline = [](ID3D12Device*, const D3D12_COMPUTE_PIPELINE_STATE_DESC*)
      -> std::expected<ID3D12PipelineState*, ho::WinError> { return static_cast<ID3D12PipelineState*>(made()); };
  c.create_committed_resource = [](ID3D12Device*, const D3D12_HEAP_PROPERTIES*, u32, const D3D12_RESOURCE_DESC* d, u32,
                                   const D3D12_CLEAR_VALUE*, ID3D12Resource** out) -> std::expected<void, ho::WinError> {
    void* o = made();
    g_descs[reinterpret_cast<usize>(o)] = *d;
    *out = static_cast<ID3D12Resource*>(o);
    return {};
  };
  c.resource_desc = [](ID3D12Resource* r, D3D12_RESOURCE_DESC* out) { *out = g_descs[reinterpret_cast<usize>(r)]; };
  c.set_pipeline_state = [](ID3D12GraphicsCommandList*, ID3D12PipelineState*) { ++g_pipelines_set; };
  c.dispatch = [](ID3D12GraphicsCommandList*, u32 x, u32, u32) {
    ++g_dispatches;
    g_dispatch_x.push_back(x);
  };
  c.copy_resource = [](ID3D12GraphicsCommandList*, ID3D12Resource*, ID3D12Resource*) { ++g_copies; };
  c.release = [](void*) { ++g_released; };
  return c;
}

ID3D12Resource* texture(u64 w, u32 h, DXGI_FORMAT format) {
  void* o = made();
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  d.Width = w;
  d.Height = h;
  d.Format = format;
  g_descs[reinterpret_cast<usize>(o)] = d;
  return static_cast<ID3D12Resource*>(o);
}

}  // namespace

TEST(mvfg_read_and_write_formats) {
  CK(mv::detail::read_format(DXGI_FORMAT_D32_FLOAT) == DXGI_FORMAT_R32_FLOAT);
  CK(mv::detail::read_format(DXGI_FORMAT_R24G8_TYPELESS) == DXGI_FORMAT_R24_UNORM_X8_TYPELESS);
  CK(mv::detail::read_format(DXGI_FORMAT_R16G16B16A16_TYPELESS) == DXGI_FORMAT_R16G16B16A16_FLOAT);
  CK(mv::detail::read_format(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB) == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
  CK(mv::detail::write_format(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB) == DXGI_FORMAT_R8G8B8A8_UNORM);
  CK(mv::detail::write_format(DXGI_FORMAT_B8G8R8A8_TYPELESS) == DXGI_FORMAT_B8G8R8A8_UNORM);
  CK(mv::detail::write_format(DXGI_FORMAT_R10G10B10A2_UNORM) == DXGI_FORMAT_R10G10B10A2_UNORM);
}

TEST(mvfg_shader_is_embedded_byte_for_byte) {
  const std::string& s = mv::detail::source();
  CK(s.size() == 22473);
  CK(s.starts_with("// mvfg.hlsl - "));
  CK(s.find("\r\n") != std::string::npos);
  CK(s.find("#define F_SHOW_B 4u") != std::string::npos);
}

TEST(mvfg_context_generates_from_the_frame_before_and_lets_go_of_its_textures) {
  const mv::MvfgCalls before = mv::mvfg_calls();
  mv::detail::forget_shared_for_tests();
  mv::detail::forget_switches_for_tests();
  mv::set_mvfg_calls(stand_ins());
  g_released = g_compiled = g_dispatches = g_copies = g_pipelines_set = 0;
  {
    std::expected<mv::Context, std::string> c = mv::Context::make({64, 32}, DXGI_FORMAT_R8G8B8A8_UNORM, {32, 16});
    CK(c.has_value());
    CK(g_compiled == 8);
    CK(mv::detail::shared_state() == std::optional<i64>(0));
    // dilated 32x16x8, keys 4 a render pixel, the picture 4 a pixel.
    CK(c->memory == 8u * 32 * 16 * 2 + 32 * 16 * 4 + 4 * 64 * 32);
    ID3D12Resource* depth = texture(32, 16, DXGI_FORMAT_D32_FLOAT);
    ID3D12Resource* vectors = texture(32, 16, DXGI_FORMAT_R16G16_FLOAT);
    ID3D12Resource* picture = texture(64, 32, DXGI_FORMAT_R8G8B8A8_UNORM);
    const std::array<ID3D12Resource*, 2> outs{texture(64, 32, DXGI_FORMAT_R8G8B8A8_UNORM),
                                             texture(64, 32, DXGI_FORMAT_R8G8B8A8_UNORM)};
    mv::Frame f;
    f.depth = depth;
    f.vectors = vectors;
    f.picture = picture;
    f.outputs = outs;
    f.size = {64, 32};
    f.format = DXGI_FORMAT_R8G8B8A8_UNORM;
    f.render = {32, 16};
    f.vectors_scale = {1.0f, 1.0f};
    // No frame before: each generated frame is the picture (one resolve each), and the frame is copied.
    CK(c->generate(nullptr, f).has_value());
    CK(g_dispatches == 2 && g_copies == 3);
    CK(c->history().valid && c->history().render[0] == 32);
    CK(mv::detail::shared_state() == std::optional<i64>(2));
    // With a frame before: prep, then per frame clear, keys, scatter, six down, six up, resolve.
    g_dispatches = 0;
    g_dispatch_x.clear();
    CK(c->generate(nullptr, f).has_value());
    CK(g_dispatches == 1 + 2 * 16);
    CK(g_dispatch_x[0] == 4 && g_dispatch_x[16] == 8);
    f.size = {65, 32};
    CK(c->generate(nullptr, f).error() == "the frame (65x32 format 28, render 32x16) does not fit the context");
    const int before_interface = g_dispatches;
    ID3D12Resource* bare = texture(64, 32, DXGI_FORMAT_R8G8B8A8_TYPELESS);
    CK(mv::interface_back(nullptr, picture, bare, outs, {64, 32}, DXGI_FORMAT_R8G8B8A8_UNORM).has_value());
    CK(g_dispatches == before_interface + 2);
    ID3D12Resource* other = texture(64, 31, DXGI_FORMAT_R8G8B8A8_UNORM);
    CK(!mv::interface_back(nullptr, picture, other, outs, {64, 32}, DXGI_FORMAT_R8G8B8A8_UNORM).has_value());
    CK(mv::interface_ready());
    g_released = 0;
  }
  // dilated, keys, seven levels, the picture, the depth and vectors before.
  CK(g_released == 12);
  g_released = 0;
  mv::detail::forget_shared_for_tests();
  // the root signature, eight pipelines, the heap.
  CK(g_released == 10);
  CK(!mv::detail::shared_state().has_value());
  mv::detail::forget_switches_for_tests();
  mv::set_mvfg_calls(before);
}

TEST(mvfg_install_sets_every_entry) {
  const mv::MvfgCalls before = mv::mvfg_calls();
  mv::install();
  const mv::MvfgCalls& c = mv::mvfg_calls();
  CK(c.env && c.clock_ms && c.host_device && c.serialize_root_signature && c.create_root_signature &&
     c.create_descriptor_heap && c.heap_cpu_start && c.heap_gpu_start && c.increment_size && c.compile &&
     c.create_compute_pipeline && c.create_committed_resource && c.hostmem_committed && c.set_residency &&
     c.resource_desc && c.create_srv && c.create_uav && c.set_descriptor_heaps && c.set_compute_root_signature &&
     c.set_pipeline_state && c.set_compute_root_constants && c.set_compute_root_table && c.dispatch &&
     c.resource_barrier && c.copy_resource && c.release);
  CK(c.log == nullptr);
  mv::set_mvfg_calls(before);
}
