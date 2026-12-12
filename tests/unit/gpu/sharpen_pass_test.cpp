// sharpen.rs part 2: the pass over stand-in D3D12 entries (made once, its copy made again only for a new size or
// format, the old one released; what a pass records; the give-up texts), usable's three bits, and install() (the real
// entries, FsrCalls::sharpen_strength and NgxCalls::sharpen_record set, every other entry kept). Every table a test
// replaces is saved and restored.
#include <d3d12.h>

#include <map>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/fsr.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/sharpen.h"

using namespace larp;
namespace sh = larp::gpu::sharpen;
namespace ho = larp::gpu::host;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct World {
  std::map<usize, int> refs;
  std::map<usize, D3D12_RESOURCE_DESC> descs;
  usize next = 1;
  std::vector<std::string> said;
  std::vector<std::string> warned;
  int roots = 0, heaps = 0, pipelines = 0, made = 0, keeps = 0, dispatched = 0, foreign = 0;
  u32 dispatch_x = 0, dispatch_y = 0;
  bool host = true;
  bool fail_made = false;
  i32 support1 = D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW;
  i32 support2 = D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE;
  std::vector<usize> kept;
};
World* g = nullptr;

usize id_of(const void* p) { return reinterpret_cast<usize>(p) >> 4; }
template <class T>
T* make() {
  const usize id = g->next++;
  g->refs[id] = 1;
  return reinterpret_cast<T*>(id << 4);
}

sh::SharpenCalls stand_ins() {
  sh::SharpenCalls c;
  c.log = [](int level, const std::string& text) {
    if (level == 2) g->warned.push_back(text);
  };
  c.host_device = []() -> ID3D12Device* { return g->host ? reinterpret_cast<ID3D12Device*>(0x10) : nullptr; };
  c.frame_current = [] { return u64{5}; };
  c.serialize_root_signature = [](const D3D12_ROOT_SIGNATURE_DESC* d) -> std::expected<std::vector<u8>, ho::WinError> {
    CK(d->NumParameters == 2);
    CK(d->pParameters[0].Constants.Num32BitValues == 28);
    CK(d->pParameters[1].DescriptorTable.NumDescriptorRanges == 2);
    CK(d->NumStaticSamplers == 1);
    return std::vector<u8>{1, 2, 3};
  };
  c.create_root_signature = [](ID3D12Device*, u32, const u8*, usize n) -> std::expected<ID3D12RootSignature*, ho::WinError> {
    CK(n == 3);
    ++g->roots;
    return make<ID3D12RootSignature>();
  };
  c.create_descriptor_heap = [](ID3D12Device*,
                                const D3D12_DESCRIPTOR_HEAP_DESC* d) -> std::expected<ID3D12DescriptorHeap*, ho::WinError> {
    CK(d->NumDescriptors == 64);
    CK(d->Flags == D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE);
    ++g->heaps;
    return make<ID3D12DescriptorHeap>();
  };
  c.heap_cpu_start = [](ID3D12DescriptorHeap*) { return usize{0x1000}; };
  c.heap_gpu_start = [](ID3D12DescriptorHeap*) { return u64{0x2000}; };
  c.increment_size = [](ID3D12Device*, u32) { return u32{32}; };
  c.compile = [](std::string_view source, const char* entry,
                 const char* target) -> std::expected<std::vector<u8>, ho::WinError> {
    CK(source.size() > 1000);
    CK(std::string(entry) == "main");
    CK(std::string(target) == "cs_5_1");
    return std::vector<u8>{9, 9};
  };
  c.create_compute_pipeline = [](ID3D12Device*, const D3D12_COMPUTE_PIPELINE_STATE_DESC* d)
      -> std::expected<ID3D12PipelineState*, ho::WinError> {
    CK(d->pRootSignature != nullptr);
    CK(d->CS.BytecodeLength == 2);
    ++g->pipelines;
    return make<ID3D12PipelineState>();
  };
  c.resource_desc = [](ID3D12Resource* r, D3D12_RESOURCE_DESC* out) { *out = g->descs.at(id_of(r)); };
  c.check_feature_support = [](ID3D12Device*, u32 feature, void* data, u32) {
    CK(feature == D3D12_FEATURE_FORMAT_SUPPORT);
    auto* s = static_cast<D3D12_FEATURE_DATA_FORMAT_SUPPORT*>(data);
    s->Support1 = static_cast<D3D12_FORMAT_SUPPORT1>(g->support1);
    s->Support2 = static_cast<D3D12_FORMAT_SUPPORT2>(g->support2);
    return i32{0};
  };
  c.create_committed_resource = [](ID3D12Device*, const D3D12_HEAP_PROPERTIES* h, u32, const D3D12_RESOURCE_DESC* d,
                                   u32 state, const D3D12_CLEAR_VALUE*,
                                   ID3D12Resource** made) -> std::expected<void, ho::WinError> {
    CK(h->Type == D3D12_HEAP_TYPE_DEFAULT);
    CK(state == D3D12_RESOURCE_STATE_COMMON);
    CK(d->MipLevels == 1 && d->Flags == D3D12_RESOURCE_FLAG_NONE);
    if (g->fail_made) return {};
    ++g->made;
    *made = make<ID3D12Resource>();
    g->descs[id_of(*made)] = *d;
    return {};
  };
  c.keep = [](const gpu::list::HostList*, ID3D12Resource* r) {
    ++g->keeps;
    ++g->refs.at(id_of(r));
    g->kept.push_back(id_of(r));
  };
  c.dispatch = [](ID3D12GraphicsCommandList*, u32 x, u32 y, u32) {
    ++g->dispatched;
    g->dispatch_x = x;
    g->dispatch_y = y;
  };
  c.after_foreign = [](gpu::list::RecordState*, const gpu::list::HostList*) { ++g->foreign; };
  c.add_ref = [](void* p) { ++g->refs.at(id_of(p)); };
  c.release = [](void* p) {
    if (--g->refs.at(id_of(p)) == 0) g->refs.erase(id_of(p));
  };
  return c;
}

struct Calls {
  sh::SharpenCalls before = sh::sharpen_calls();
  World world;
  Calls() {
    g = &world;
    sh::detail::forget_pass_for_tests();
    sh::set_sharpen_calls(stand_ins());
    sh::detail::reset_for_tests();
  }
  ~Calls() {
    sh::detail::forget_pass_for_tests();
    sh::detail::reset_for_tests();
    sh::set_sharpen_calls(before);
    g = nullptr;
  }
  ID3D12Resource* output(u64 w, u32 h, DXGI_FORMAT f = DXGI_FORMAT_R16G16B16A16_FLOAT) {
    ID3D12Resource* r = make<ID3D12Resource>();
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w;
    d.Height = h;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = f;
    d.SampleDesc.Count = 1;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    world.descs[id_of(r)] = d;
    return r;
  }
  void lists_reset() {
    for (const usize id : world.kept)
      if (--world.refs.at(id) == 0) world.refs.erase(id);
    world.kept.clear();
  }
};

const gpu::list::HostList* kList = reinterpret_cast<const gpu::list::HostList*>(0x10);

}  // namespace

TEST(sharpen_pass_is_made_once_and_its_copy_again_for_a_new_size) {
  Calls calls;
  ID3D12Resource* out = calls.output(1920, 1080);
  sh::record(kList, nullptr, out, false);
  CK(calls.world.dispatched == 0);  // no strength asked: nothing recorded
  CK(sh::detail::last_dlss().first == 5);
  sh::ask(0.5);
  sh::record(kList, nullptr, out, false);
  sh::record(kList, nullptr, out, false);
  CK(calls.world.roots == 1 && calls.world.heaps == 1 && calls.world.pipelines == 1);
  CK(calls.world.made == 1);
  CK(calls.world.dispatched == 2 && calls.world.dispatch_x == 60 && calls.world.dispatch_y == 34);
  CK(calls.world.keeps == 2 && calls.world.foreign == 2);
  sh::record(kList, nullptr, out, true);
  CK(calls.world.pipelines == 2);
  // A new size: a new copy; the old one is the lists' alone until their reset.
  calls.world.descs[id_of(out)].Width = 1281;
  const usize first = calls.world.kept.front();
  sh::record(kList, nullptr, out, false);
  CK(calls.world.made == 2 && calls.world.dispatch_x == 41);
  CK(calls.world.refs.at(first) == 3);
  calls.lists_reset();
  CK(!calls.world.refs.contains(first));
  CK(calls.world.warned.empty());
  // Forgotten: every object of the pass released (the output alone is left).
  sh::detail::forget_pass_for_tests();
  CK(calls.world.refs.size() == 1 && calls.world.refs.contains(id_of(out)));
  sh::record(kList, nullptr, out, false);
  CK(calls.world.roots == 2 && calls.world.made == 3);
}

TEST(sharpen_pass_gives_up_with_the_rusts_texts) {
  {
    Calls calls;
    sh::ask(1.0);
    ID3D12Resource* out = calls.output(64, 64);
    calls.world.descs[id_of(out)].SampleDesc.Count = 4;
    sh::record(kList, nullptr, out, false);
    CK(calls.world.warned.size() == 1);
    const std::optional<std::string> why = sh::given_up();
    CK(why && *why ==
                  "the output is no plain 2D texture (D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION(3), "
                  "Alignment: 0, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT(10), "
                  "SampleDesc: DXGI_SAMPLE_DESC { Count: 4, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT(0), Flags: "
                  "D3D12_RESOURCE_FLAGS(4) })");
    // Given up: nothing more is recorded.
    calls.world.descs[id_of(out)].SampleDesc.Count = 1;
    sh::record(kList, nullptr, out, false);
    CK(calls.world.dispatched == 0 && calls.world.made == 0);
  }
  {
    Calls calls;
    sh::ask(1.0);
    calls.world.fail_made = true;
    sh::record(kList, nullptr, calls.output(16, 8), false);
    const std::optional<std::string> why = sh::given_up();
    CK(why && *why == "a copy of the output (16x8, format 10: Ok(()))");
  }
  {
    Calls calls;
    sh::ask(1.0);
    calls.world.support2 = 0;
    sh::record(kList, nullptr, calls.output(16, 8, DXGI_FORMAT_R8G8B8A8_UNORM), false);
    const std::optional<std::string> why = sh::given_up();
    CK(why && *why == "the output's format 28 cannot be sampled and stored by shaders on this host");
  }
  {
    Calls calls;
    sh::ask(1.0);
    sh::SharpenCalls c = sh::sharpen_calls();
    c.serialize_root_signature = [](const D3D12_ROOT_SIGNATURE_DESC*) -> std::expected<std::vector<u8>, ho::WinError> {
      return std::unexpected(ho::error_from_hresult(static_cast<i32>(0x8007'0057)));
    };
    sh::set_sharpen_calls(c);
    sh::record(kList, nullptr, calls.output(16, 8), false);
    const std::optional<std::string> why = sh::given_up();
    CK(why && why->starts_with("its heap or root signature (") && why->ends_with(" (0x80070057))"));
  }
}

TEST(sharpen_usable_wants_sampling_typed_views_and_typed_stores) {
  Calls calls;
  ID3D12Device* device = reinterpret_cast<ID3D12Device*>(0x10);
  CK(sh::usable(device, DXGI_FORMAT_R16G16B16A16_FLOAT));
  calls.world.support1 = D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE;
  CK(!sh::usable(device, DXGI_FORMAT_R16G16B16A16_FLOAT));
  calls.world.support1 = D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW;
  calls.world.support2 = 0;
  CK(!sh::usable(device, DXGI_FORMAT_R16G16B16A16_FLOAT));
  sh::SharpenCalls c = sh::sharpen_calls();
  c.check_feature_support = [](ID3D12Device*, u32, void*, u32) { return static_cast<i32>(E_FAIL); };
  sh::set_sharpen_calls(c);
  calls.world.support2 = D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE;
  CK(!sh::usable(device, DXGI_FORMAT_R16G16B16A16_FLOAT));
}

TEST(sharpen_install_sets_its_entries_and_keeps_the_rest) {
  const sh::SharpenCalls sharpen_before = sh::sharpen_calls();
  const gpu::fsr::FsrCalls fsr_before = gpu::fsr::fsr_calls();
  const gpu::dlss::NgxCalls ngx_before = gpu::dlss::ngx_calls();
  sh::SharpenCalls s = sharpen_before;
  s.upscaler = [] { return u32{7}; };
  sh::set_sharpen_calls(s);
  gpu::fsr::FsrCalls f = fsr_before;
  f.command_list = [](const gpu::list::HostList*) -> void* { return reinterpret_cast<void*>(0x40); };
  gpu::fsr::set_fsr_calls(f);
  gpu::dlss::NgxCalls n = ngx_before;
  n.temp_dir = [] { return std::string("t"); };
  gpu::dlss::set_ngx_calls(n);
  sh::install();
  CK(sh::sharpen_calls().upscaler != nullptr && sh::sharpen_calls().upscaler() == 7);
  CK(sh::sharpen_calls().host_device != nullptr && sh::sharpen_calls().create_committed_resource != nullptr);
  CK(sh::sharpen_calls().record_textures != nullptr && sh::sharpen_calls().release != nullptr);
  CK(gpu::fsr::fsr_calls().sharpen_strength != nullptr);
  CK(gpu::fsr::fsr_calls().command_list != nullptr && gpu::fsr::fsr_calls().command_list(nullptr) ==
                                                         reinterpret_cast<void*>(0x40));
  CK(gpu::dlss::ngx_calls().sharpen_record != nullptr);
  CK(gpu::dlss::ngx_calls().temp_dir != nullptr && gpu::dlss::ngx_calls().temp_dir() == "t");
  sh::set_sharpen_calls(sharpen_before);
  gpu::fsr::set_fsr_calls(fsr_before);
  gpu::dlss::set_ngx_calls(ngx_before);
}
