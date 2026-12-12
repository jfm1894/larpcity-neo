// host.rs's own work on copies in the card's memory (gpu/host_cardwork.h): the two shaders' text, the marks of the
// fetch inside flights, the tickets landed over CARD_WORK, and the root signatures on stand-in CardCalls and on WARP
// (both shaders compiled by D3DCompile as host.rs does, cs_5_1, and made into pipelines on their root signatures).
#include <windows.h>
#include <d3d12.h>
#include <d3dcommon.h>
#include <dxgi1_4.h>

#include <array>
#include <cstdio>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/host_cardwork.h"

using namespace larp;
namespace ho = larp::gpu::host;

namespace {

u64 fnv64(std::string_view t) {
  u64 h = 0xcbf2'9ce4'8422'2325ull;
  for (const char ch : t) {
    h ^= static_cast<u8>(ch);
    h *= 0x0000'0100'0000'01b3ull;
  }
  return h;
}

// A WARP device through the system's dxgi.dll and d3d12.dll (null: none).
ID3D12Device* warp_device() {
  static ID3D12Device* const device = []() -> ID3D12Device* {
    const HMODULE dxgi = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    const HMODULE d3d12 = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (dxgi == nullptr || d3d12 == nullptr) return nullptr;
    using Factory = HRESULT(WINAPI*)(REFIID, void**);
    using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
    const auto factory_fn = reinterpret_cast<Factory>(reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory1")));
    const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(d3d12, "D3D12CreateDevice")));
    if (factory_fn == nullptr || create == nullptr) return nullptr;
    IDXGIFactory4* factory = nullptr;
    if (FAILED(factory_fn(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))) || factory == nullptr) return nullptr;
    IDXGIAdapter* adapter = nullptr;
    const HRESULT hr = factory->EnumWarpAdapter(__uuidof(IDXGIAdapter), reinterpret_cast<void**>(&adapter));
    factory->Release();
    if (FAILED(hr) || adapter == nullptr) return nullptr;
    ID3D12Device* d = nullptr;
    const HRESULT made = create(adapter, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&d));
    adapter->Release();
    return SUCCEEDED(made) ? d : nullptr;
  }();
  return device;
}

using CompileFn = HRESULT(WINAPI*)(const void* data, SIZE_T size, const char* name, const void* defines, void* include,
                                   const char* entry, const char* target, UINT flags1, UINT flags2, ID3DBlob** code,
                                   ID3DBlob** errors);

// D3DCompile(text, "main", "cs_5_1") as host.rs's make_card_work does (null: failed).
ID3DBlob* compile(std::string_view text) {
  const HMODULE m = LoadLibraryW(L"d3dcompiler_47.dll");
  if (m == nullptr) return nullptr;
  const auto f = reinterpret_cast<CompileFn>(reinterpret_cast<void*>(GetProcAddress(m, "D3DCompile")));
  if (f == nullptr) return nullptr;
  ID3DBlob* code = nullptr;
  ID3DBlob* errors = nullptr;
  const HRESULT hr = f(text.data(), text.size(), nullptr, nullptr, nullptr, "main", "cs_5_1", 0, 0, &code, &errors);
  if (errors != nullptr) {
    std::printf("  compile: %.*s\n", static_cast<int>(errors->GetBufferSize()),
                static_cast<const char*>(errors->GetBufferPointer()));
    errors->Release();
  }
  if (FAILED(hr)) {
    if (code != nullptr) code->Release();
    return nullptr;
  }
  return code;
}

ho::CardPlan plan(bool inflight, u64 sent_as, std::vector<std::pair<u32, u32>> ranges, bool compared = true) {
  ho::CardPlan p;
  p.inflight = inflight;
  p.sent_as = sent_as;
  for (const auto& [at, pieces] : ranges) {
    ho::CardRange r;
    r.at = at;
    r.span.pieces = pieces;
    r.compared = compared;
    p.ranges.push_back(std::move(r));
  }
  return p;
}

int g_serialized = 0;
int g_created = 0;

}  // namespace

TEST(gpu_host_cardwork_shader_text_is_the_rusts) {
  CHECK(ho::kCardCompareWide.size() == 1926);
  CHECK(fnv64(ho::kCardCompareWide) == 0x7e37'd9c7'6a30'925aull);
  CHECK(ho::kCardCompareWide.starts_with("\ncbuffer Span : register(b0) {\n    uint first;\n"));
  CHECK(ho::kCardCompareWide.ends_with("        hashes[hw + 3u] = all.w;\n    }\n}\n"));
  CHECK(ho::kCardFetch.size() == 1975);
  CHECK(fnv64(ho::kCardFetch) == 0x6b77'd0dd'e9ca'f241ull);
  CHECK(ho::kCardFetch.starts_with("\n#define SLOT 65552u\n#define NONE 0xffffffffu\n"));
  // The slot the shader writes is INFLIGHT_SLOT bytes.
  static_assert(ho::INFLIGHT_SLOT == 65552);
}

TEST(gpu_host_cardwork_marks) {
  CHECK(ho::fallback_fetched_mark(false, 7, std::nullopt) == 7);
  CHECK(ho::fallback_fetched_mark(false, 7, 3) == 7);
  CHECK(ho::fallback_fetched_mark(true, 7, 3) == 3);
  CHECK(ho::fallback_fetched_mark(true, 7, 9) == 7);
  CHECK(ho::fallback_fetched_mark(true, 7, std::nullopt) == 0);
  CHECK(ho::inflight_raise(5, 5) == 6);
  CHECK(ho::inflight_raise(5, 3) == 5);
  CHECK(ho::inflight_raise(0xffff'fffeu, 0xffff'ffffu) == 0);
  CHECK(ho::inflight_raise(0xffff'fffeu, 2) == 3);
  CHECK(ho::inflight_raise(2, 0xffff'fff0u) == 2);
  // 2^31 apart: not ahead.
  CHECK(ho::inflight_raise(1, 0x8000'0000u) == 1);
  CHECK(ho::inflight_raise(1, 0x7fff'ffffu) == 0x8000'0000u);
}

TEST(gpu_host_cardwork_tickets_landed) {
  std::vector<u32> table{9, 4, ho::INFLIGHT_NONE, 7, 2, 11};
  ho::CardWorkSlot& slot = ho::card_work();
  {
    const std::lock_guard lock(slot.mu);
    REQUIRE(!slot.work.has_value());
  }
  CHECK(!ho::card_work_there());
  const ho::CardPlan a = plan(true, 4, {{0, 3}});
  const ho::CardPlan b = plan(true, 6, {{3, 1}, {4, 9}});
  const ho::CardPlan c = plan(false, 9, {{3, 2}});
  const ho::CardPlan d = plan(true, 2, {{4, 1}}, false);
  {
    const std::array<const ho::CardPlan*, 1> plans{&a};
    ho::inflight_tickets_landed(plans);  // no CARD_WORK: nothing
  }
  {
    const std::lock_guard lock(slot.mu);
    ho::CardWork& w = slot.work.emplace();
    w.differs.size = 5 * 4 + 3;
    ho::CardInflight& i = w.inflight.emplace();
    i.table.mapping = reinterpret_cast<usize>(table.data());
    i.table.size = table.size() * 4;
    i.landed = 3;
    for (const u64 sent : {1, 4, 5, 6, 8}) i.brought.push_back(ho::Brought{nullptr, 0, 0, sent});
  }
  CHECK(ho::card_work_there());
  {
    // a's tickets 4 and 7 (none skipped); c is not inflight; d's range is not compared.
    const std::array<const ho::CardPlan*, 3> plans{&a, &c, &d};
    ho::inflight_tickets_landed(plans);
    const std::lock_guard lock(slot.mu);
    CHECK(slot.work->inflight->landed == 8);
    // The highest send is c's 9: every brought goes.
    CHECK(slot.work->inflight->brought.empty());
    for (const u64 sent : {5, 7, 12}) slot.work->inflight->brought.push_back(ho::Brought{nullptr, 0, 0, sent});
  }
  {
    // b: tickets 2 (behind) and 11; pieces past the table (dwords 5) are skipped.
    const std::array<const ho::CardPlan*, 1> plans{&b};
    ho::inflight_tickets_landed(plans);
    const std::lock_guard lock(slot.mu);
    CHECK(slot.work->inflight->landed == 12);
    CHECK(slot.work->inflight->brought.size() == 2);
    CHECK(slot.work->inflight->brought[0].sent == 7);
  }
  {
    const std::lock_guard lock(slot.mu);
    slot.work.reset();
  }
}

TEST(gpu_host_cardwork_root_signatures_through_the_calls) {
  const ho::CardCalls saved = ho::card_calls();
  ho::CardCalls calls;
  calls.serialize = [](const D3D12_ROOT_SIGNATURE_DESC& d, D3D_ROOT_SIGNATURE_VERSION v)
      -> std::expected<std::vector<u8>, ho::WinError> {
    ++g_serialized;
    if (v != D3D_ROOT_SIGNATURE_VERSION_1 || d.NumStaticSamplers != 0 || d.Flags != D3D12_ROOT_SIGNATURE_FLAG_NONE)
      return std::unexpected(ho::error_from_hresult(1));
    if (d.NumParameters == 5) return std::unexpected(ho::error_from_hresult(static_cast<i32>(0x8007'0057u)));
    const D3D12_ROOT_PARAMETER& p = d.pParameters[0];
    if (p.ParameterType != D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS || p.Constants.Num32BitValues != 6)
      return std::unexpected(ho::error_from_hresult(2));
    if (d.pParameters[3].ParameterType != D3D12_ROOT_PARAMETER_TYPE_UAV || d.pParameters[3].Descriptor.ShaderRegister != 1)
      return std::unexpected(ho::error_from_hresult(3));
    return std::vector<u8>{1, 2, 3};
  };
  calls.create_root_signature = [](ID3D12Device*, std::span<const u8> bytes)
      -> std::expected<ID3D12RootSignature*, ho::WinError> {
    ++g_created;
    if (bytes.size() != 3) return std::unexpected(ho::error_empty());
    return reinterpret_cast<ID3D12RootSignature*>(uptr{16});
  };
  ho::set_card_calls(calls);
  g_serialized = g_created = 0;
  const auto compare = ho::card_compare_root_signature(nullptr);
  CHECK(compare.has_value() && *compare == reinterpret_cast<ID3D12RootSignature*>(uptr{16}));
  const auto fetch = ho::card_fetch_root_signature(nullptr);
  CHECK(!fetch.has_value() && static_cast<u32>(fetch.error().code()) == 0x8007'0057u);
  CHECK(g_serialized == 2 && g_created == 1);
  ho::set_card_calls(saved);
  CHECK(ho::card_calls().serialize != calls.serialize);
}

TEST(gpu_host_cardwork_root_signatures_on_warp) {
  ID3D12Device* const device = warp_device();
  if (device == nullptr) {
    std::printf("  (no WARP device: skipped)\n");
    return;
  }
  const ho::CardCalls saved = ho::card_calls();
  ho::set_card_calls(ho::CardCalls{});  // the real ones
  struct Pass {
    std::string_view text;
    std::expected<ID3D12RootSignature*, ho::WinError> (*root)(ID3D12Device*);
  };
  for (const Pass& pass : {Pass{ho::kCardCompareWide, ho::card_compare_root_signature},
                           Pass{ho::kCardFetch, ho::card_fetch_root_signature}}) {
    auto root = pass.root(device);
    REQUIRE(root.has_value() && *root != nullptr);
    ID3DBlob* const code = compile(pass.text);
    CHECK(code != nullptr);
    if (code != nullptr) {
      D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
      desc.pRootSignature = *root;
      desc.CS = {code->GetBufferPointer(), code->GetBufferSize()};
      ID3D12PipelineState* pso = nullptr;
      const HRESULT hr = device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso));
      CHECK(SUCCEEDED(hr) && pso != nullptr);
      if (pso != nullptr) pso->Release();
      code->Release();
    }
    (*root)->Release();
  }
  // A root signature the shader does not fit fails: the fetch's shader (8 constants, u2) on the compare's.
  auto narrow = ho::card_compare_root_signature(device);
  ID3DBlob* const fetch = compile(ho::kCardFetch);
  if (narrow.has_value() && fetch != nullptr) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = *narrow;
    desc.CS = {fetch->GetBufferPointer(), fetch->GetBufferSize()};
    ID3D12PipelineState* pso = nullptr;
    CHECK(FAILED(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso))));
    if (pso != nullptr) pso->Release();
  }
  if (fetch != nullptr) fetch->Release();
  if (narrow.has_value()) (*narrow)->Release();
  ho::set_card_calls(saved);
}
