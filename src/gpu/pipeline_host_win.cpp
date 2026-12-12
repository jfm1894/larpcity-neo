// Port of larp-gpu pipeline/host.rs: host pipelines for title pipelines, the
// title's graphics state with the translated shaders, under a root signature
// of our own that the translated shaders' bindings define: per stage one
// block of root constants for the user data, root views for the title's root
// views, static samplers for the immediate samplers, and directly indexed
// heaps. (The graphics state itself is pipeline_state_win.cpp.)
#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <cstdio>
#include <format>
#include <functional>
#include <map>
#include <mutex>
#include <shared_mutex>

#include "larp/core/log.h"
#include "larp/core/prof.h"
#include "larp/gpu/pipeline_parts.h"
#include "larp/gpu/mesh_pair.h"
#include "larp/gpu/pipeline_state.h"
#include "larp/gpu/root.h"
#include "larp/gpu/shader_cache.h"
#include "larp/shader/emit/emit.h"

namespace larp::gpu::pipeline {

static bool tabled_uav(u8 slot, bool (*positions)(u8)) {
  return !(slot == kSlotFaults || slot == kSlotRtCounts || (positions && positions(slot)));
}

usize root_dwords(const HostShader& t, bool (*positions)(u8)) {
  usize total = t.user_data_dwords() + 2 * (t.root_cbvs.size() + t.table_cbvs.size());
  for (u8 slot : t.root_srvs) total += slot == kSlotTables ? 1u : 2u;
  for (u8 slot : t.root_uavs) total += tabled_uav(slot, positions) ? 1u : 2u;
  return total;
}

Plan Plan::of(const Translated& t) {
  using shader::RootType;
  const HostShader& host = t.host;
  Plan plan;
  for (const UserData& u : host.user_data)
    if (u.root == static_cast<RootType>(kUserViewBias)) plan.biased[u.slot / 64] |= u64{1} << (u.slot % 64);
  for (usize k = 0; k < plan.structure_user.size(); ++k) {
    const auto found = std::ranges::find_if(
        host.user_data, [&](const UserData& u) { return u.root == static_cast<RootType>(kUserRtas + static_cast<u32>(k)); });
    if (found != host.user_data.end()) plan.structure_user[k] = std::pair(found->slot, found->dword);
  }
  for (const shader::UsedResource& u : t.used)
    if (u.root == RootType::Table) plan.table_used.push_back(u);
  std::vector<u8> slots;
  for (const UserData& u : host.user_data)
    if (u.root == RootType::Table) slots.push_back(u.slot);
  for (const shader::UsedResource& u : plan.table_used) slots.push_back(u.slot);
  for (const auto& v : host.table_cbvs) slots.push_back(v.slot);
  std::ranges::sort(slots);
  slots.erase(std::unique(slots.begin(), slots.end()), slots.end());
  for (const u8 slot : slots) {
    TablePlan table;
    table.slot = slot;
    for (const shader::UsedResource& u : plan.table_used)
      if (u.slot == slot) table.used.push_back(u);
    for (const shader::UsedResource& u : table.used) {
      const usize k = u.table_offset_dwords / 8;
      if (table.named.size() <= k) table.named.resize(k + 1);
      if (!table.named[k]) table.named[k] = u.kind;
    }
    table.named_bits.assign((table.named.size() + 63) / 64, 0);
    for (usize k = 0; k < table.named.size(); ++k)
      if (table.named[k]) table.named_bits[k / 64] |= u64{1} << (k % 64);
    for (const auto& [half_slot, dword] : host.half_views)
      if (half_slot == slot) table.half_dwords.push_back(dword);
    for (const u32 dword : table.half_dwords) table.halves.push_back(dword / 8);
    std::ranges::sort(table.halves);
    table.halves.erase(std::unique(table.halves.begin(), table.halves.end()), table.halves.end());
    for (const auto& view : host.root_indexed_views)
      if (view.table_slot == slot) table.indexed.push_back(view);
    for (const auto& [view_slot, entry] : host.slot_views) {
      if (view_slot != slot) continue;
      if (entry == kEveryEntry) {
        table.every_slot = true;
        continue;
      }
      const usize at = entry / 64;
      if (table.slot_bits.size() <= at) table.slot_bits.resize(at + 1, 0);
      table.slot_bits[at] |= u64{1} << (entry % 64);
    }
    plan.tables.push_back(std::move(table));
  }
  const auto reads = [&](u8 slot) { return std::ranges::find(host.root_srvs, slot) != host.root_srvs.end(); };
  plan.lists = reads(kSlotTables) || !host.table_cbvs.empty();
  plan.memory = reads(kSlotMemory);
  plan.structures = std::ranges::any_of(host.root_srvs, is_rtas_slot);
  return plan;
}

namespace {

// Logs a pipeline that gets no host pipeline, once per reason.
std::unique_ptr<HostPipeline> refuse(std::string_view reason, std::span<const std::shared_ptr<Shader>> shaders) {
  static std::mutex& mu = *new std::mutex;
  static std::vector<std::string_view>& seen = *new std::vector<std::string_view>;
  std::lock_guard lock(mu);
  if (std::ranges::find(seen, reason) == seen.end()) {
    seen.push_back(reason);
    LARP_LOG(Warn, "gpu", "host pipeline: none for this pipeline", log_arg("reason", reason),
             log_arg("shaders", named(shaders)));
  }
  return nullptr;
}

const Translated* translation(const Shader& s, bool quad) { return quad ? s.quad_translated() : s.translated(); }

std::string hresult_text(Hresult hr) {
  char text[16];
  std::snprintf(text, sizeof text, "0x%08X", static_cast<u32>(hr));
  return text;
}

void log_messages() {
  if (pipeline_hooks().host_log_messages != nullptr) pipeline_hooks().host_log_messages();
}

// Names a host pipeline for the reports that name host objects.
void name_host(ID3D12PipelineState* pso, std::span<const std::shared_ptr<Shader>> shaders) {
  const auto names_on = object::object_hooks().names_on;
  if (names_on != nullptr && names_on() && pipeline_hooks().host_name != nullptr)
    pipeline_hooks().host_name(pso, named(shaders));
}

// The host's cached pipeline in `cached` (none: an empty one), as a
// description or a stream gives it at creation.
D3D12_CACHED_PIPELINE_STATE cached_pso(const std::vector<u8>* cached) {
  if (cached == nullptr) return {};
  return {cached->data(), cached->size()};
}

// A stream subobject: its type, then its description, pointer-aligned.
template <class T>
struct alignas(8) Sub {
  D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type;
  T value;
};

// The host device's ID3D12Device2, asked of it once rather than at each
// stream pipeline (mesh pipelines and those with the depth bounds test).
// Shared between threads: D3D12 devices are free-threaded. Null for any
// device but the one the first stream pipeline was made on (a test's second
// device), whose caller asks it afresh, and for one that has none. The kept
// interface holds a reference on that device, so its address is never reused
// by another.
struct KeptDevice2 {
  std::mutex mu;
  bool asked = false;
  ID3D12Device* device = nullptr;
  ID3D12Device2* device2 = nullptr;
};
KeptDevice2& kept_device2() {
  static KeptDevice2& kept = *new KeptDevice2;
  return kept;
}
ID3D12Device2* device2_of(ID3D12Device* device) {
  KeptDevice2& kept = kept_device2();
  std::lock_guard lock(kept.mu);
  if (!kept.asked) {
    kept.asked = true;
    kept.device = device;
    if (device->QueryInterface(__uuidof(ID3D12Device2), reinterpret_cast<void**>(&kept.device2)) < 0)
      kept.device2 = nullptr;
  }
  return kept.device == device ? kept.device2 : nullptr;
}

// The root signatures `cached_root` keeps.
struct Roots {
  std::shared_mutex mu;
  std::map<std::pair<ID3D12Device*, std::vector<u8>>, ID3D12RootSignature*> kept;
};
Roots& kept_roots() {
  static Roots& roots = *new Roots;
  return roots;
}

// A pipeline from the stream `stream` (whole subobjects pointing at live
// data), with a cached pipeline after its subobjects when there is one.
template <class S>
Hresult stream_pipeline(ID3D12Device* device, S& stream, std::string_view name, std::string_view kind,
                        ID3D12PipelineState** out) {
  struct Cached {
    S stream;
    Sub<D3D12_CACHED_PIPELINE_STATE> cached;
  };
  static_assert(sizeof(Cached) == sizeof(S) + sizeof(Sub<D3D12_CACHED_PIPELINE_STATE>));
  // The kept interface, or one asked of another device afresh (released below).
  ID3D12Device2* cast = nullptr;
  ID3D12Device2* device2 = device2_of(device);
  if (device2 == nullptr) {
    const Hresult asked = device->QueryInterface(__uuidof(ID3D12Device2), reinterpret_cast<void**>(&cast));
    if (asked < 0 || cast == nullptr) return asked < 0 ? asked : object::kNoInterface;
    device2 = cast;
  }
  const Hresult made = blobs::pipeline(
      name, kind,
      [&](const std::vector<u8>* cached, ID3D12PipelineState** pso) -> Hresult {
        if (cached == nullptr) {
          const D3D12_PIPELINE_STATE_STREAM_DESC desc{sizeof(S), &stream};
          return device2->CreatePipelineState(&desc, __uuidof(ID3D12PipelineState), reinterpret_cast<void**>(pso));
        }
        // Subobjects of plain data and borrowed pointers, copied bit for bit;
        // the cached blob outlives the call.
        Cached with{stream, {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, cached_pso(cached)}};
        const D3D12_PIPELINE_STATE_STREAM_DESC desc{sizeof(Cached), &with};
        return device2->CreatePipelineState(&desc, __uuidof(ID3D12PipelineState), reinterpret_cast<void**>(pso));
      },
      out);
  if (cast != nullptr) cast->Release();
  return made;
}

// A graphics pipeline enabling the depth bounds test:
// D3D12_GRAPHICS_PIPELINE_STATE_DESC has no field for DepthBoundsTestEnable,
// so it is created and loaded as a pipeline-state stream with DEPTH_STENCIL1.
Hresult graphics_depth_bounds_pipeline(ID3D12Device* device, ID3D12RootSignature* root,
                                       const D3D12_GRAPHICS_PIPELINE_STATE_DESC& d,
                                       const D3D12_DEPTH_STENCIL_DESC1& depth, std::string_view name,
                                       ID3D12PipelineState** out) {
  struct Stream {
    Sub<ID3D12RootSignature*> root;
    Sub<D3D12_SHADER_BYTECODE> vs;
    Sub<D3D12_SHADER_BYTECODE> ps;
    Sub<D3D12_BLEND_DESC> blend;
    Sub<u32> mask;
    Sub<D3D12_RASTERIZER_DESC> raster;
    Sub<D3D12_DEPTH_STENCIL_DESC1> depth;
    Sub<D3D12_INPUT_LAYOUT_DESC> input;
    Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE> strip_cut;
    Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE> topology;
    Sub<D3D12_RT_FORMAT_ARRAY> targets;
    Sub<DXGI_FORMAT> dsv;
    Sub<DXGI_SAMPLE_DESC> samples;
  };
  struct StreamGs {
    Stream base;
    Sub<D3D12_SHADER_BYTECODE> gs;
  };
  D3D12_RT_FORMAT_ARRAY targets{};
  std::copy(std::begin(d.RTVFormats), std::end(d.RTVFormats), std::begin(targets.RTFormats));
  targets.NumRenderTargets = d.NumRenderTargets;
  Stream base{
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc},
  };
  if (d.GS.pShaderBytecode == nullptr) return stream_pipeline(device, base, name, "graphics", out);
  StreamGs stream{base, {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS}};
  return stream_pipeline(device, stream, name, "graphics", out);
}

// A mesh pipeline from the title's graphics state: the pipeline-state stream
// form (no input layout).
//
// The stream names a triangle topology, which D3D12 does not need for a mesh
// shader but the debug layer wants to agree with the shader (1323). The
// translation makes triangle mesh shaders only.
template <class Depth>
Hresult mesh_stream(ID3D12Device* device, ID3D12RootSignature* root, D3D12_SHADER_BYTECODE ms,
                    D3D12_SHADER_BYTECODE ps, const GraphicsState& g, u32 sample_mask, Sub<Depth> depth,
                    std::string_view name, ID3D12PipelineState** out) {
  struct Stream {
    Sub<ID3D12RootSignature*> root;
    Sub<D3D12_SHADER_BYTECODE> ms;
    Sub<D3D12_SHADER_BYTECODE> ps;
    Sub<D3D12_BLEND_DESC> blend;
    Sub<u32> mask;
    Sub<D3D12_RASTERIZER_DESC> raster;
    Sub<Depth> depth;
    Sub<D3D12_RT_FORMAT_ARRAY> targets;
    Sub<DXGI_FORMAT> dsv;
    Sub<DXGI_SAMPLE_DESC> samples;
    Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE> topology;
  };
  Stream stream{
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(g.blend, g.targets)},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer},
      depth,
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples},
      {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE},
  };
  return stream_pipeline(device, stream, name, "mesh", out);
}

Hresult mesh_pipeline(ID3D12Device* device, ID3D12RootSignature* root, D3D12_SHADER_BYTECODE ms,
                      D3D12_SHADER_BYTECODE ps, const GraphicsState& g, u32 sample_mask, bool depth_bounds,
                      std::string_view name, ID3D12PipelineState** out) {
  if (depth_bounds)
    return mesh_stream(device, root, ms, ps, g, sample_mask,
                       Sub<D3D12_DEPTH_STENCIL_DESC1>{D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()},
                       name, out);
  return mesh_stream(device, root, ms, ps, g, sample_mask,
                     Sub<D3D12_DEPTH_STENCIL_DESC>{D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth}, name,
                     out);
}

// The root signature the parameters and samplers make, and its serialized
// form (part of a pipeline's name on disk).
Hresult root_signature(ID3D12Device* device, std::span<const D3D12_ROOT_PARAMETER1> params,
                       std::span<const D3D12_STATIC_SAMPLER_DESC> samplers, bool compute, ID3D12RootSignature** out,
                       std::vector<u8>* bytes) {
  D3D12_VERSIONED_ROOT_SIGNATURE_DESC desc{};
  desc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
  desc.Desc_1_1.NumParameters = static_cast<u32>(params.size());
  desc.Desc_1_1.pParameters = params.data();
  desc.Desc_1_1.NumStaticSamplers = static_cast<u32>(samplers.size());
  desc.Desc_1_1.pStaticSamplers = samplers.data();
  desc.Desc_1_1.Flags =
      (compute ? D3D12_ROOT_SIGNATURE_FLAG_NONE : D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT) |
      D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
  static_assert(offsetof(D3D12_VERSIONED_ROOT_SIGNATURE_DESC, Desc_1_1) == offsetof(root::VersionedDesc, desc) &&
                sizeof(D3D12_ROOT_SIGNATURE_DESC1) == sizeof(root::Desc));
  // The host's serializer (root.h); the blob is read in full before it is released.
  void* blob_out = nullptr;
  void* error_out = nullptr;
  const Hresult serialized =
      root::serialize_versioned(reinterpret_cast<const root::VersionedDesc*>(&desc), &blob_out, &error_out);
  ID3DBlob* const blob = static_cast<ID3DBlob*>(blob_out);
  ID3DBlob* const error = static_cast<ID3DBlob*>(error_out);
  if (serialized < 0 || blob == nullptr) {
    if (error != nullptr)
      LARP_LOG(Warn, "gpu", "host root signature: not serialized",
               log_arg("error", std::string_view(static_cast<const char*>(error->GetBufferPointer()),
                                                 error->GetBufferSize())));
    if (error != nullptr) error->Release();
    if (blob != nullptr) blob->Release();
    return serialized < 0 ? serialized : object::kPointer;
  }
  if (error != nullptr) error->Release();
  const u8* const data = static_cast<const u8*>(blob->GetBufferPointer());
  bytes->assign(data, data + blob->GetBufferSize());
  blob->Release();
  return detail::cached_root(device, *bytes, out);
}

const char* truth(bool v) { return v ? "true" : "false"; }

}  // namespace

const Translated& Stage::translated() const { return limited ? *limited : *translation(*shader, quad); }

// A root signature shared by every host pipeline whose serialized root
// signature is the same: many title pipelines translate to the same few, and
// the host makes each anew otherwise. Made once per device and bytes, never
// changed after, and only read (D3D12 root signatures are free-threaded
// immutable objects). A failure is not kept. Keyed by the device's address as
// well, so a second device (a test's) never gets the first one's.
//
// Keying by the raw address is sound although the map holds no reference to
// the device itself: every root signature kept under an address is a child of
// that device, and a D3D12 device child holds a reference on the device that
// made it. The entries are never removed (but by a test's `forget_host`), so
// a device with an entry here stays alive for the process, and its address
// can never be freed and reused.
Hresult detail::cached_root(ID3D12Device* device, std::span<const u8> bytes, ID3D12RootSignature** out) {
  Roots& roots = kept_roots();
  *out = nullptr;
  std::pair<ID3D12Device*, std::vector<u8>> key(device, std::vector<u8>(bytes.begin(), bytes.end()));
  {
    std::shared_lock lock(roots.mu);
    if (const auto at = roots.kept.find(key); at != roots.kept.end()) {
      at->second->AddRef();
      *out = at->second;
      return object::kOk;
    }
  }
  // Made outside the lock: the driver may take a while.
  ID3D12RootSignature* made = nullptr;
  const Hresult hr = device->CreateRootSignature(0, bytes.data(), bytes.size(), __uuidof(ID3D12RootSignature),
                                                 reinterpret_cast<void**>(&made));
  if (hr < 0 || made == nullptr) return hr < 0 ? hr : object::kPointer;
  std::unique_lock lock(roots.mu);
  // Another thread may have made the same one meanwhile: every caller takes
  // the one kept first.
  const auto [at, inserted] = roots.kept.try_emplace(std::move(key), made);
  if (!inserted) made->Release();
  at->second->AddRef();
  *out = at->second;
  return object::kOk;
}

void detail::forget_host() {
  {
    Roots& roots = kept_roots();
    std::unique_lock lock(roots.mu);
    for (const auto& [key, root] : roots.kept) root->Release();
    roots.kept.clear();
  }
  KeptDevice2& kept = kept_device2();
  std::lock_guard lock(kept.mu);
  if (kept.device2 != nullptr) kept.device2->Release();
  kept.device = nullptr;
  kept.device2 = nullptr;
  kept.asked = false;
}

detail::Fallback detail::with_rect_fallback(bool gs, const std::function<Hresult(bool with_gs)>& make,
                                            const std::function<bool()>& passed_over,
                                            const std::function<void()>& retrying) {
  Hresult made = make(gs);
  if (made < 0 && passed_over()) return {Fallback::PassedOver, false, made};
  if (made < 0 && gs) {
    retrying();
    made = make(false);
    gs = false;
  }
  if (made >= 0) return {Fallback::Made, gs, made};
  if (passed_over()) return {Fallback::PassedOver, false, made};
  return {Fallback::Refused, false, made};
}

std::unique_ptr<HostPipeline> HostPipeline::make(std::span<const std::shared_ptr<Shader>> shaders,
                                                 const GraphicsState* g, bool quad) {
  LARP_ZONE("host pipeline");
  const PipelineHooks& hooks = pipeline_hooks();
  const auto& translator = shader_cache::translator_hooks();
  const std::string shaders_text = named(shaders);
  // For the report when the host device is removed: what this thread has on
  // disk from here on.
  blobs::label(shaders_text);
  const auto find = [&](std::string_view stage) -> std::shared_ptr<Shader> {
    const auto found = std::ranges::find_if(shaders, [&](const auto& s) { return s->stage == stage; });
    return found == shaders.end() ? nullptr : *found;
  };
  const std::shared_ptr<Shader> compute =
      shaders.size() == 1 && shaders[0]->stage == "compute" ? shaders[0] : nullptr;
  if (compute == nullptr && std::ranges::any_of(shaders, [](const auto& s) {
        return s->stage != "vertex" && s->stage != "pixel" && s->stage != "mesh";
      }))
    return refuse("only vertex, mesh, pixel and compute stages are translated", shaders);
  const std::shared_ptr<Shader> mesh = find("mesh");
  if (quad && compute != nullptr) return refuse("a quad mask variant of a compute pipeline", shaders);
  // The variant's pixel stage where the pipeline has none.
  std::shared_ptr<Shader> quad_stage;
  if (quad && find("pixel") == nullptr) {
    if (const auto first = mesh != nullptr ? mesh : find("vertex")) {
      quad_stage = quad_mask_stage(*first);
      if (quad_stage == nullptr) return nullptr;
    }
  }
  // Each stage, and whether it runs its program's quad mask variant.
  struct Source {
    std::shared_ptr<Shader> shader;
    D3D12_SHADER_VISIBILITY visibility;
    bool quad;
  };
  std::vector<Source> stages;
  if (compute != nullptr) {
    stages.push_back({compute, D3D12_SHADER_VISIBILITY_ALL, false});
  } else {
    if (mesh != nullptr)
      stages.push_back({mesh, D3D12_SHADER_VISIBILITY_MESH, false});
    else if (auto vs = find("vertex"))
      stages.push_back({std::move(vs), D3D12_SHADER_VISIBILITY_VERTEX, false});
    else
      return refuse("no vertex or mesh shader", shaders);
    if (auto ps = find("pixel")) stages.push_back({std::move(ps), D3D12_SHADER_VISIBILITY_PIXEL, quad});
    if (quad_stage != nullptr) stages.push_back({quad_stage, D3D12_SHADER_VISIBILITY_PIXEL, false});
  }
  ID3D12Device* const device = hooks.host_device != nullptr ? hooks.host_device() : nullptr;
  if (mesh != nullptr) {
    if (device == nullptr) return nullptr;
    if (hooks.host_mesh_shaders == nullptr || !hooks.host_mesh_shaders())
      return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
  }
  for (const Source& s : stages)
    if (translation(*s.shader, s.quad) == nullptr) return nullptr;
  if (device == nullptr) return nullptr;

  // Count both stages, including padding of user data to rows. Re-emitting
  // one fewer view may restore a table SRV, so recount the actual interface.
  // Limited variants never enter the shared shader cache.
  std::vector<Stage> selected;
  for (const Source& source : stages) {
    Stage& stage = selected.emplace_back();
    stage.shader = source.shader;
    stage.quad = source.quad;
  }
  const auto cost = [&] {
    usize total = 0;
    for (const Stage& stage : selected) total += root_dwords(stage.translated().host, hooks.rt_is_positions_slot);
    return total;
  };
  while (cost() > 64) {
    auto& stage = *std::ranges::max_element(selected, {}, [](const Stage& s) {
      return s.translated().host.table_cbvs.size();
    });
    const auto& current = stage.translated();
    const u32 n = static_cast<u32>(current.host.table_cbvs.size());
    if (!n) return refuse("root signature exceeds 64 DWORDs", shaders);
    const auto emit = stage.quad ? translator.translate_quad_masked : translator.translate;
    if (!emit) return nullptr;
    auto host = shader::emit::with_table_cbv_limit(n - 1, [&] { return emit(stage.shader->container()); });
    if (!host || host->table_cbvs.size() >= n) return refuse("cannot reduce table CBV count", shaders);
    auto limited = std::make_shared<Translated>(current);
    limited->host = std::move(*host);
    stage.limited = std::move(limited);
  }

  // The root signature the translated shaders' bindings define.
  std::vector<D3D12_ROOT_PARAMETER1> params;
  // The ranges table parameters point at, alive until the root signature is made.
  std::vector<std::unique_ptr<D3D12_DESCRIPTOR_RANGE1>> ranges;
  std::vector<D3D12_STATIC_SAMPLER_DESC> samplers;
  // Where the driver keeps the static samplers (`samplers`).
  std::vector<u8> places;
  auto out = std::make_unique<HostPipeline>();
  for (const Source& source : stages) {
    Stage& stage = selected[out->stages.size()];
    const Translated& translated = stage.translated();
    const HostShader& t = translated.host;
    const auto hash = detail::hex_u64(source.shader->hash);
    stage.walks_listed = !std::ranges::any_of(t.root_srvs, is_rtas_slot) && hash.has_value() &&
                         translator.sites_listed != nullptr && translator.sites_listed(*hash);
    stage.heap_structures =
        hooks.replace_heap_structures != nullptr && hooks.replace_heap_structures(source.shader->hash);
    stage.plan = Plan::of(translated);
    const u32 dwords = t.user_data_dwords();
    if (dwords > 0) {
      stage.user_data = std::pair(static_cast<u32>(params.size()), dwords);
      D3D12_ROOT_PARAMETER1 p{};
      p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
      p.Constants = {0, kUserDataSpace, dwords};
      p.ShaderVisibility = source.visibility;
      params.push_back(p);
    }
    for (u32 k = 0; k < t.table_cbvs.size(); ++k) {
      D3D12_ROOT_PARAMETER1 p{};
      p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      p.Descriptor = {k, shader::resource::kTableCbvSpace, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE};
      p.ShaderVisibility = source.visibility;
      stage.table_cbvs.push_back(static_cast<u32>(params.size()));
      params.push_back(p);
    }
    struct Views {
      const std::vector<u8>* slots;
      D3D12_ROOT_PARAMETER_TYPE kind;
      std::vector<std::pair<u8, u32>>* placed;
    };
    for (const Views& views : {Views{&t.root_cbvs, D3D12_ROOT_PARAMETER_TYPE_CBV, &stage.root_cbvs},
                               Views{&t.root_srvs, D3D12_ROOT_PARAMETER_TYPE_SRV, &stage.root_srvs},
                               Views{&t.root_uavs, D3D12_ROOT_PARAMETER_TYPE_UAV, &stage.root_uavs}}) {
      for (const u8 slot : *views.slots) {
        const bool uav = views.kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
        // A one-view table: the title's root UAVs, a view of the buffer's
        // host copy whose size bounds the shader's writes, and our table
        // lists (kSlotTables), which the view of the scratch chunk bounds.
        // Everything else is a root descriptor: the title's root SRVs and
        // constant views, at their bytes in the host copy, and ours (the
        // tables of strides and of raw view shifts, the directory of title
        // memory by address and its fault notes, ray tracing's).
        const bool tabled = uav ? tabled_uav(slot, hooks.rt_is_positions_slot)
                                : (views.kind == D3D12_ROOT_PARAMETER_TYPE_SRV && slot == kSlotTables);
        D3D12_ROOT_PARAMETER1 p{};
        p.ShaderVisibility = source.visibility;
        if (tabled) {
          auto range = std::make_unique<D3D12_DESCRIPTOR_RANGE1>();
          range->RangeType = uav ? D3D12_DESCRIPTOR_RANGE_TYPE_UAV : D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
          range->NumDescriptors = 1;
          range->BaseShaderRegister = slot;
          range->RegisterSpace = kRootCbvSpace;
          range->Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;
          range->OffsetInDescriptorsFromTableStart = 0;
          p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
          p.DescriptorTable = {1, range.get()};
          ranges.push_back(std::move(range));
        } else {
          p.ParameterType = views.kind;
          p.Descriptor = {slot, kRootCbvSpace, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE};
        }
        views.placed->emplace_back(slot, static_cast<u32>(params.size()));
        params.push_back(p);
      }
    }
    {
      const std::vector<u8> stage_places = samplers::places(device, t.static_samplers);
      places.insert(places.end(), stage_places.begin(), stage_places.end());
    }
    for (usize n = 0; n < t.static_samplers.size(); ++n) {
      const auto& s = t.static_samplers[n];
      D3D12_STATIC_SAMPLER_DESC d{};
      d.Filter = static_cast<D3D12_FILTER>(static_cast<i32>(s.filter));
      d.AddressU = static_cast<D3D12_TEXTURE_ADDRESS_MODE>(static_cast<i32>(s.address[0]));
      d.AddressV = static_cast<D3D12_TEXTURE_ADDRESS_MODE>(static_cast<i32>(s.address[1]));
      d.AddressW = static_cast<D3D12_TEXTURE_ADDRESS_MODE>(static_cast<i32>(s.address[2]));
      d.MipLODBias = s.mip_lod_bias;
      d.MaxAnisotropy = s.max_anisotropy;
      d.ComparisonFunc = static_cast<D3D12_COMPARISON_FUNC>(static_cast<i32>(s.comparison));
      d.BorderColor = static_cast<D3D12_STATIC_BORDER_COLOR>(static_cast<i32>(s.border));
      d.MinLOD = s.min_lod;
      d.MaxLOD = s.max_lod;
      d.ShaderRegister = static_cast<u32>(n);
      d.RegisterSpace = kSamplerSpace;
      d.ShaderVisibility = source.visibility;
      samplers.push_back(d);
    }
    out->stages.push_back(std::move(stage));
  }
  std::vector<u8> root_blob;
  if (const Hresult hr = root_signature(device, params, samplers, compute != nullptr, &out->root, &root_blob);
      hr < 0 || out->root == nullptr) {
    LARP_LOG(Warn, "gpu", "host root signature: refused", log_arg("error", hresult_text(hr)),
             log_arg("shaders", shaders_text));
    return nullptr;
  }
  // Only names the cached blobs from here on.
  root_blob.insert(root_blob.end(), places.begin(), places.end());
  ID3D12RootSignature* const root = out->root;
  const auto code = [&](usize i) -> D3D12_SHADER_BYTECODE {
    if (i >= stages.size()) return {};
    const auto& bytes = out->stages[i].translated().host.dxil;
    return {bytes.data(), bytes.size()};
  };
  // The bytes of shader code (none for an absent stage).
  const auto code_bytes = [&](usize i) -> std::span<const u8> {
    const D3D12_SHADER_BYTECODE c = code(i);
    if (c.pShaderBytecode == nullptr) return {};
    return {static_cast<const u8*>(c.pShaderBytecode), c.BytecodeLength};
  };
  out->name = shaders_text;
  if (compute != nullptr) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = root;
    desc.CS = code(0);
    const std::array<std::span<const u8>, 1> codes = {code_bytes(0)};
    const std::string name = blobs::name("compute", root_blob, codes, "");
    // Before the host compiles it: a crash in the driver's compiler leaves
    // this line without the "made" line after it.
    LARP_LOG(Trace, "gpu", "host pipeline: creating", log_arg("shaders", shaders_text));
    const Hresult made = blobs::pipeline(
        name, "compute",
        // The description points at live data; the cached blob outlives the call.
        [&](const std::vector<u8>* cached, ID3D12PipelineState** pso) -> Hresult {
          D3D12_COMPUTE_PIPELINE_STATE_DESC with = desc;
          with.CachedPSO = cached_pso(cached);
          return device->CreateComputePipelineState(&with, __uuidof(ID3D12PipelineState),
                                                    reinterpret_cast<void**>(pso));
        },
        &out->pso);
    if (made < 0 || out->pso == nullptr) {
      LARP_LOG(Warn, "gpu", "host pipeline: refused", log_arg("error", hresult_text(made)),
               log_arg("shaders", shaders_text));
      log_messages();
      return nullptr;
    }
    LARP_LOG(Trace, "gpu", "host pipeline: made", log_arg("shaders", shaders_text));
    name_host(out->pso, shaders);
    out->compute = true;
    return out;
  }
  if (g == nullptr) return refuse("graphics state not kept (plain description)", shaders);
  bool depth_bounds = false;
  if (g->depth_bounds) {
    if (hooks.host_depth_bounds != nullptr && hooks.host_depth_bounds()) {
      depth_bounds = true;
    } else {
      static std::atomic<u64> seen{0};
      if (seen.fetch_add(1, std::memory_order_relaxed) < 4)
        LARP_LOG(Warn, "gpu",
                 "depth bounds test: a pipeline enables it and the host GPU does not support it, its draws pass at "
                 "every depth");
    }
  }
  // The variant's sample mask: all enabled, the quad mask in its place.
  const u32 sample_mask = quad ? ~u32{0} : g->sample_mask;
  const std::string state = quad ? g->describe() + " quad mask" : g->describe();
  out->samples = std::max<u32>(g->samples.Count, 1);
  out->sample_mask = g->sample_mask;
  out->quad_stage = quad_stage != nullptr;
  if (mesh != nullptr) {
    // Read prelinked code only for this exact pair. No extra translation
    // on first draw. A missing file or a device refusal uses both originals.
    static const auto folder = detail::env("LARP_MESH_LINK_DIR");
    if (folder && !folder->empty() && !quad && out->stages.size() == 2 &&
        !out->stages[0].limited && !out->stages[1].limited &&
        !out->stages[0].translated().replaced && !out->stages[1].translated().replaced) {
      const auto id = mesh_pair::identity(code_bytes(0), code_bytes(1));
      if (auto file = MappedFile::open_read(Path(*folder) / mesh_pair::filename(id))) {
        if (const auto pair = mesh_pair::decode(file->bytes(), id)) {
          const auto& [ms, ps] = *pair;
          const auto key = blobs::name("mesh triangles", root_blob, *pair, state);
          ID3D12PipelineState* specialized = nullptr;
          const auto hr = mesh_pipeline(device, root, {ms.data(), ms.size()}, {ps.data(), ps.size()},
                                        *g, sample_mask, depth_bounds, key, &specialized);
          if (hr >= 0 && specialized != nullptr) {
            out->pso = specialized;
            name_host(out->pso, shaders);
            out->mesh = true;
            LARP_LOG(Trace, "gpu", "linked mesh pipeline made", log_arg("shaders", shaders_text));
            return out;
          }
          if (specialized != nullptr) specialized->Release();
          if (blobs::passed_over()) return nullptr;
          LARP_LOG(Warn, "gpu", "linked mesh pipeline refused, retrying original", log_arg("shaders", shaders_text));
        }
      }
    }
    // "triangles": the stream names its topology (mesh_pipeline).
    const std::array<std::span<const u8>, 2> codes = {code_bytes(0), code_bytes(1)};
    const std::string name = blobs::name("mesh triangles", root_blob, codes, state);
    LARP_LOG(Trace, "gpu", "host pipeline: creating", log_arg("shaders", shaders_text));
    const Hresult made =
        mesh_pipeline(device, root, code(0), code(1), *g, sample_mask, depth_bounds, name, &out->pso);
    if (made < 0 || out->pso == nullptr) {
      // Its blob is on disk: not made now (blobs::unless_on_disk).
      if (blobs::passed_over()) return nullptr;
      LARP_LOG(Warn, "gpu", "host mesh pipeline: refused", log_arg("error", hresult_text(made)),
               log_arg("shaders", shaders_text));
      log_messages();
      return nullptr;
    }
    LARP_LOG(Trace, "gpu", "host mesh pipeline: made", log_arg("shaders", shaders_text));
    name_host(out->pso, shaders);
    out->mesh = true;
    return out;
  }

  // A pipeline the title makes for rectangles gets a geometry stage that
  // completes each one from the three vertices the vertex shader made.
  // Without it (refused here or by the host) the draws fall back on what
  // `draw` does for rectangles.
  std::optional<std::vector<u8>> rect_gs;
  if (static_cast<i32>(g->topology) == kRectangles) {
    const Translated* const ps = stages.size() > 1 ? &out->stages[1].translated() : nullptr;
    const Translated* const vs = &out->stages[0].translated();
    const std::span<const u8> ps_code = ps != nullptr ? std::span<const u8>(ps->host.dxil) : std::span<const u8>();
    auto gs = translator.rect_list_gs != nullptr
                  ? translator.rect_list_gs(vs->host.dxil, ps != nullptr ? &ps_code : nullptr)
                  : std::unexpected(std::string("no translator is installed"));
    if (gs)
      rect_gs = std::move(*gs);
    else
      LARP_LOG(Warn, "gpu", "rectangle geometry stage: not made, the draws fall back", log_arg("error", gs.error()),
               log_arg("shaders", shaders_text));
  }
  D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
  desc.pRootSignature = root;
  desc.VS = code(0);
  desc.PS = code(1);
  if (rect_gs) desc.GS = {rect_gs->data(), rect_gs->size()};
  desc.BlendState = host_blend(g->blend, g->targets);
  desc.SampleMask = sample_mask;
  desc.RasterizerState = g->rasterizer;
  desc.DepthStencilState = g->depth;
  desc.InputLayout = {g->inputs.data(), static_cast<u32>(g->inputs.size())};
  desc.IBStripCutValue = g->strip_cut;
  // The console's rectangle and quad types draw as triangles on the host (see `draw`).
  const i32 topology = static_cast<i32>(g->topology);
  desc.PrimitiveTopologyType =
      topology == kRectangles || topology == kQuads ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE : g->topology;
  desc.NumRenderTargets = g->targets.NumRenderTargets;
  std::copy(std::begin(g->targets.RTFormats), std::end(g->targets.RTFormats), std::begin(desc.RTVFormats));
  desc.DSVFormat = g->depth_format;
  desc.SampleDesc = g->samples;
  // A pipeline with the geometry stage has a name of its own on disk; the
  // others keep theirs.
  const auto name_of = [&](const std::vector<u8>* gs) {
    if (gs != nullptr) {
      const std::array<std::span<const u8>, 3> codes = {code_bytes(0), code_bytes(1), std::span<const u8>(*gs)};
      return blobs::name("graphics rectangles", root_blob, codes, state);
    }
    const std::array<std::span<const u8>, 2> codes = {code_bytes(0), code_bytes(1)};
    return blobs::name("graphics", root_blob, codes, state);
  };
  const auto create = [&](const std::string& name) -> Hresult {
    if (depth_bounds) return graphics_depth_bounds_pipeline(device, root, desc, g->depth1(), name, &out->pso);
    return blobs::pipeline(
        name, "graphics",
        [&](const std::vector<u8>* cached, ID3D12PipelineState** pso) -> Hresult {
          D3D12_GRAPHICS_PIPELINE_STATE_DESC with = desc;
          with.CachedPSO = cached_pso(cached);
          return device->CreateGraphicsPipelineState(&with, __uuidof(ID3D12PipelineState),
                                                     reinterpret_cast<void**>(pso));
        },
        &out->pso);
  };
  LARP_LOG(Trace, "gpu", "host pipeline: creating", log_arg("shaders", shaders_text));
  const detail::Fallback made = detail::with_rect_fallback(
      rect_gs.has_value(),
      [&](bool with_gs) -> Hresult {
        if (!with_gs) desc.GS = {};
        const Hresult hr = create(name_of(with_gs && rect_gs ? &*rect_gs : nullptr));
        return hr >= 0 && out->pso == nullptr ? object::kPointer : hr;
      },
      [] { return blobs::passed_over(); },
      [&] {
        LARP_LOG(Warn, "gpu", "host pipeline: refused with the rectangle geometry stage, made again without it",
                 log_arg("shaders", shaders_text));
        log_messages();
      });
  switch (made.how) {
    case detail::Fallback::Made:
      if (!made.with_gs) rect_gs.reset();
      break;
    // Its blob is on disk: not made now (blobs::unless_on_disk).
    case detail::Fallback::PassedOver: return nullptr;
    case detail::Fallback::Refused:
      LARP_LOG(Warn, "gpu", "host pipeline: refused", log_arg("error", hresult_text(made.error)),
               log_arg("shaders", shaders_text));
      log_messages();
      return nullptr;
  }
  LARP_LOG(Trace, "gpu", "host pipeline: made", log_arg("shaders", shaders_text));
  name_host(out->pso, shaders);
  LARP_LOG(Trace, "gpu", "host pipeline: graphics state", log_arg("shaders", shaders_text),
           log_arg("depth_bounds", depth_bounds), log_arg("dsv", static_cast<i32>(g->depth_format)),
           log_arg("targets", g->targets.NumRenderTargets), log_arg("cull", static_cast<i32>(g->rasterizer.CullMode)));
  out->slots = g->slots();
  out->inputs = g->elements();
  out->rects = rect_gs.has_value();
  {
    const auto& d = g->depth;
    const auto& r = g->rasterizer;
    const auto& b = g->blend.RenderTarget[0];
    const auto face = [](const D3D12_DEPTH_STENCILOP_DESC& f) {
      return std::format("fail {} depth-fail {} pass {} func {}", static_cast<i32>(f.StencilFailOp),
                         static_cast<i32>(f.StencilDepthFailOp), static_cast<i32>(f.StencilPassOp),
                         static_cast<i32>(f.StencilFunc));
    };
    out->state = std::format(
        "depth {} write {} func {}{}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; "
        "blend {} src {} dst {} op {} mask {:#x}",
        truth(d.DepthEnable != 0), static_cast<i32>(d.DepthWriteMask), static_cast<i32>(d.DepthFunc),
        depth_bounds ? " bounds true" : "", truth(d.StencilEnable != 0), u32{d.StencilReadMask},
        u32{d.StencilWriteMask}, face(d.FrontFace), face(d.BackFace), static_cast<i32>(r.CullMode),
        truth(r.FrontCounterClockwise != 0), truth(b.BlendEnable != 0), static_cast<i32>(b.SrcBlend),
        static_cast<i32>(b.DestBlend), static_cast<i32>(b.BlendOp), u32{b.RenderTargetWriteMask});
  }
  return out;
}

HostPipeline::~HostPipeline() {
  if (pso != nullptr) pso->Release();
  if (root != nullptr) root->Release();
}

}  // namespace larp::gpu::pipeline
