// host.rs's plane pass and twin copies (host.rs 3568-4005): the logic, on PlanesCalls.
#include "larp/gpu/host_planes.h"

#include <algorithm>
#include <atomic>
#include <format>
#include <mutex>
#include <utility>

#include "larp/gpu/barriers.h"
#include "larp/gpu/layouts.h"

namespace larp::gpu::host {

namespace {

std::mutex g_calls_mu;
PlanesCalls g_calls;
bool g_calls_set = false;

const PlanesCalls& calls() { return planes_calls(); }

void warn(std::string_view text) { calls().log(Level::Warn, text); }

// The pass's root signature and pipeline for one kind of twin and one depth format (host.rs's PlanePipeline).
struct PlanePipeline {
  ID3D12RootSignature* root = nullptr;
  ID3D12PipelineState* pipeline = nullptr;
};

struct Made {
  bool steps;
  i32 format;
  std::optional<PlanePipeline> pipeline;
};

// What the pass draws with: the heap of its views of twins, and per kind of twin (16-bit steps or floats) and depth
// format the root signature and pipeline, made when first needed (none: the host refused).
struct PlanePass {
  ID3D12DescriptorHeap* views = nullptr;
  usize cpu = 0;
  u64 gpu = 0;
  u32 step = 0;
  std::atomic<u32> next{0};
  std::mutex made_mu;
  std::vector<Made> made;

  std::optional<PlanePipeline> pipeline(bool steps, i32 format);
};

// host.rs's plane_pass(): made once (the Rust's OnceLock), none where there is no host or no heap.
std::mutex g_pass_mu;
bool g_pass_done = false;
PlanePass* g_pass = nullptr;

PlanePass* plane_pass() {
  const std::lock_guard lock(g_pass_mu);
  if (g_pass_done) return g_pass;
  PlanePass* made = nullptr;
  const PlanesCalls& c = calls();
  if (c.host()) {
    const D3D12_DESCRIPTOR_HEAP_TYPE kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    D3D12_DESCRIPTOR_HEAP_DESC desc{};
    desc.Type = kind;
    desc.NumDescriptors = kPlaneViews;
    desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    desc.NodeMask = 0;
    if (const auto views = c.create_descriptor_heap(desc)) {
      made = new PlanePass;  // lives as long as the process (reset_plane_pass leaks it)
      made->cpu = c.heap_cpu_start(*views);
      made->gpu = c.heap_gpu_start(*views);
      made->step = c.increment_size(kind);
      made->views = *views;
    }
  }
  g_pass = made;
  g_pass_done = true;
  return g_pass;
}

// PlanePass::make: the root signature and pipeline for a twin of 16-bit steps (`steps`) or of floats and the depth
// format `format`.
std::expected<PlanePipeline, WinError> make(bool steps, i32 format) {
  const PlanesCalls& c = calls();
  if (!c.host()) return std::unexpected(error_empty());
  const auto vs = compile(kPlaneCorners, "corner", "vs_5_1");
  if (!vs) return std::unexpected(vs.error());
  const std::string_view source = steps ? kPlaneSteps : kPlaneFloats;
  const auto ps = compile(source, "plane", "ps_5_1");
  if (!ps) return std::unexpected(ps.error());
  D3D12_DESCRIPTOR_RANGE range{};
  range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  range.NumDescriptors = 1;
  range.BaseShaderRegister = 0;
  range.RegisterSpace = 0;
  range.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
  D3D12_ROOT_PARAMETER param{};
  param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  param.DescriptorTable.NumDescriptorRanges = 1;
  param.DescriptorTable.pDescriptorRanges = &range;
  param.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
  const auto root = c.root_signature(std::span(&param, 1));
  if (!root) return std::unexpected(root.error());
  D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
  desc.pRootSignature = *root;
  desc.VS = D3D12_SHADER_BYTECODE{vs->data(), vs->size()};
  desc.PS = D3D12_SHADER_BYTECODE{ps->data(), ps->size()};
  desc.SampleMask = UINT_MAX;
  desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
  desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
  desc.RasterizerState.DepthClipEnable = TRUE;
  // Every texel is written; stencil stays off.
  desc.DepthStencilState.DepthEnable = TRUE;
  desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
  desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
  desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  desc.DSVFormat = static_cast<DXGI_FORMAT>(format);
  desc.SampleDesc = DXGI_SAMPLE_DESC{1, 0};
  const auto pipeline = c.create_pipeline(desc);
  if (!pipeline) {
    c.release(*root);
    return std::unexpected(pipeline.error());
  }
  return PlanePipeline{*root, *pipeline};
}

std::optional<PlanePipeline> PlanePass::pipeline(bool steps, i32 format) {
  const std::lock_guard lock(made_mu);
  for (const Made& m : made) {
    if (m.steps == steps && m.format == format) return m.pipeline;
  }
  std::optional<PlanePipeline> pipeline;
  if (auto p = make(steps, format)) {
    pipeline = *p;
  } else {
    warn(std::format("depth planes: no pipeline to draw one from its twin; such planes stay as they are error={} "
                     "steps={} format={}",
                     error_text(p.error()), steps, format));
  }
  made.push_back(Made{steps, format, pipeline});
  return pipeline;
}

D3D12_TEXTURE_COPY_LOCATION subresource(ID3D12Resource* texture, u32 index) {
  D3D12_TEXTURE_COPY_LOCATION l{};
  l.pResource = texture;
  l.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  l.SubresourceIndex = index;
  return l;
}

D3D12_TEXTURE_COPY_LOCATION placed(ID3D12Resource* through, const resource::PlacedFootprint& row) {
  D3D12_TEXTURE_COPY_LOCATION l{};
  l.pResource = through;
  l.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  l.PlacedFootprint.Offset = row.offset;
  l.PlacedFootprint.Footprint.Format = static_cast<DXGI_FORMAT>(row.format);
  l.PlacedFootprint.Footprint.Width = row.width;
  l.PlacedFootprint.Footprint.Height = row.height;
  l.PlacedFootprint.Footprint.Depth = row.depth;
  l.PlacedFootprint.Footprint.RowPitch = row.row_pitch;
  return l;
}

}  // namespace

void set_planes_calls(const PlanesCalls& c) {
  PlanesCalls merged = detail::real_planes_calls();
  const auto take = [](auto& into, auto from) {
    if (from != nullptr) into = from;
  };
  take(merged.host, c.host);
  take(merged.create_descriptor_heap, c.create_descriptor_heap);
  take(merged.heap_cpu_start, c.heap_cpu_start);
  take(merged.heap_gpu_start, c.heap_gpu_start);
  take(merged.increment_size, c.increment_size);
  take(merged.d3d_compile, c.d3d_compile);
  take(merged.root_signature, c.root_signature);
  take(merged.create_pipeline, c.create_pipeline);
  take(merged.release, c.release);
  take(merged.desc, c.desc);
  take(merged.dsv, c.dsv);
  take(merged.create_srv, c.create_srv);
  take(merged.shows_wrote, c.shows_wrote);
  take(merged.set_descriptor_heap, c.set_descriptor_heap);
  take(merged.set_root_signature, c.set_root_signature);
  take(merged.set_pipeline, c.set_pipeline);
  take(merged.set_topology, c.set_topology);
  take(merged.set_root_table, c.set_root_table);
  take(merged.set_depth_target, c.set_depth_target);
  take(merged.set_viewport, c.set_viewport);
  take(merged.set_scissor, c.set_scissor);
  take(merged.draw, c.draw);
  take(merged.copy_resource, c.copy_resource);
  take(merged.copy_region, c.copy_region);
  take(merged.barrier, c.barrier);
  take(merged.log, c.log);
  const std::lock_guard lock(g_calls_mu);
  g_calls = merged;
  g_calls_set = true;
}

const PlanesCalls& planes_calls() {
  const std::lock_guard lock(g_calls_mu);
  if (!g_calls_set) {
    g_calls = detail::real_planes_calls();
    g_calls_set = true;
  }
  return g_calls;
}

std::expected<std::vector<u8>, WinError> compile(std::string_view source, const char* entry, const char* target) {
  Compiled r = calls().d3d_compile(source, entry, target);
  if (r.error) {
    if (r.errors) warn(std::format("shaders of ours: one did not compile: {}", detail::utf8_lossy(*r.errors)));
    return std::unexpected(*r.error);
  }
  if (!r.code) return std::unexpected(error_empty());
  return std::move(*r.code);
}

void record_plane_pass(ID3D12GraphicsCommandList* list, ID3D12Resource* depth, ID3D12Resource* plane) {
  const PlanesCalls& c = calls();
  // Both asked before either is looked at, as the Rust's tuple is.
  const bool has_host = c.host();
  PlanePass* pass = plane_pass();
  if (!has_host || pass == nullptr) return;
  const D3D12_RESOURCE_DESC of = c.desc(depth);
  const D3D12_RESOURCE_DESC twin = c.desc(plane);
  // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32 typeless one floats, read as R32_FLOAT
  // (41). The depth view names the depth-stencil format of the texture's family (44: 45, 19: 20).
  const bool steps = twin.Format == 53;
  const i32 format = of.Format == 44 ? 45 : of.Format == 19 ? 20 : static_cast<i32>(of.Format);
  const std::optional<PlanePipeline> pipeline = pass->pipeline(steps, format);
  if (!pipeline) return;
  const u32 slices = of.DepthOrArraySize;
  const u32 mips = of.MipLevels;
  if (slices == 0 || mips == 0) return;
  // Bind invariant descriptor heap, root signature, PSO and topology once before the (slice, mip) loop.
  c.set_descriptor_heap(list, pass->views);
  c.set_root_signature(list, pipeline->root);
  c.set_pipeline(list, pipeline->pipeline);
  c.set_topology(list, static_cast<D3D_PRIMITIVE_TOPOLOGY>(4));
  for (u32 slice = 0; slice < slices; ++slice) {
    for (u32 mip = 0; mip < mips; ++mip) {
      const u32 slot = pass->next.fetch_add(1, std::memory_order_relaxed) % kPlaneViews;
      D3D12_SHADER_RESOURCE_VIEW_DESC view{};
      view.Format = static_cast<DXGI_FORMAT>(steps ? 57 : 41);
      view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
      view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      view.Texture2DArray.MostDetailedMip = mip;
      view.Texture2DArray.MipLevels = 1;
      view.Texture2DArray.FirstArraySlice = slice;
      view.Texture2DArray.ArraySize = 1;
      D3D12_DEPTH_STENCIL_VIEW_DESC target{};
      target.Format = static_cast<DXGI_FORMAT>(format);
      target.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
      target.Texture2DArray.MipSlice = mip;
      target.Texture2DArray.FirstArraySlice = slice;
      target.Texture2DArray.ArraySize = 1;
      const usize dsv = c.dsv(depth, target);
      // Rust's shifts mask their amount (a release build); a texture has under 64 mips.
      const u32 width = static_cast<u32>(std::max<u64>(of.Width >> (mip & 63), 1));
      const u32 height = std::max<u32>(of.Height >> (mip & 31), 1);
      const u32 at = slot * pass->step;
      const usize cpu = pass->cpu + static_cast<usize>(at);
      const u64 gpu = pass->gpu + u64{at};
      c.create_srv(plane, view, cpu);
      c.shows_wrote(cpu, plane, "as a pass's view of a plane");
      c.set_root_table(list, 0, gpu);
      c.set_depth_target(list, dsv);
      c.set_viewport(list, D3D12_VIEWPORT{0.0f, 0.0f, static_cast<f32>(width), static_cast<f32>(height), 0.0f, 1.0f});
      c.set_scissor(list, D3D12_RECT{0, 0, static_cast<LONG>(static_cast<i32>(width)),
                                     static_cast<LONG>(static_cast<i32>(height))});
      c.draw(list, 3, 1, 0, 0);
      resource::g_planes[0].fetch_add(1, std::memory_order_relaxed);
    }
  }
}

void record_twin_copy(ID3D12GraphicsCommandList* list, const resource::HostTexture& depth_texture,
                      const resource::Twin& twin, const std::array<u32, 6>& sub, bool colour) {
  const PlanesCalls& c = calls();
  const bool whole = sub == barriers::kWhole;
  const auto [mips, slices, planes_of] = depth_texture.shape();
  (void)planes_of;
  ID3D12Resource* depth = depth_texture.texture;
  ID3D12Resource* from = colour ? depth : twin.colour->texture;
  ID3D12Resource* to = colour ? twin.colour->texture : depth;
  resource::g_twins[2 + (colour ? 1 : 0)].fetch_add(1, std::memory_order_relaxed);
  // shortcut (host.rs): the depth plane's twin is not given the plane; in the title nothing writes that plane but
  // the twin's pass, so the twin lacks nothing. Counted.
  if (colour && twin.plane != nullptr) resource::g_planes[1].fetch_add(1, std::memory_order_relaxed);
  if (twin.through == nullptr) {
    if (whole) {
      c.copy_resource(list, to, from);
    } else if (sub[1] == 0) {
      c.copy_region(list, subresource(to, sub[0]), subresource(from, sub[0]));
    } else {
      // u32 sums wrap as the Rust's do in a release build.
      const u32 slice_end = std::min<u32>(sub[2] + sub[3], slices);
      const u32 mip_end = std::min<u32>(sub[0] + sub[1], mips);
      for (u32 slice = sub[2]; slice < slice_end; ++slice) {
        for (u32 mip = sub[0]; mip < mip_end; ++mip) {
          const u32 index = mip + slice * mips;
          c.copy_region(list, subresource(to, index), subresource(from, index));
        }
      }
    }
    return;
  }
  // A stencil plane and its twin: each mip and slice of the plane goes into the buffer, laid out as the host lays
  // the plane out for copies, and from the buffer into the other texture, whole subresources both times. In the
  // depth texture the stencil plane's subresources follow the depth plane's; the twin has the one plane.
  const std::vector<resource::PlacedFootprint>& rows = twin.through_rows;
  const u32 planes = static_cast<u32>(rows.size());
  if (planes == 0) return;
  const u32 first_from = colour ? planes : 0;
  const u32 first_to = colour ? 0 : planes;
  ID3D12Resource* through = twin.through;
  constexpr u32 kCommon = 0, kSource = 0x800, kDest = 0x400;
  c.barrier(list, Transition{through, kCommon, kDest});
  for (usize i = 0; i < rows.size(); ++i) {
    c.copy_region(list, placed(through, rows[i]), subresource(from, first_from + static_cast<u32>(i)));
  }
  c.barrier(list, Transition{through, kDest, kSource});
  for (usize i = 0; i < rows.size(); ++i) {
    c.copy_region(list, subresource(to, first_to + static_cast<u32>(i)), placed(through, rows[i]));
  }
  c.barrier(list, Transition{through, kSource, kCommon});
}

namespace detail {

void reset_plane_pass() {
  const std::lock_guard lock(g_pass_mu);
  g_pass = nullptr;
  g_pass_done = false;
}

// String::from_utf8_lossy: each maximal prefix of a sequence that cannot complete is one U+FFFD.
std::string utf8_lossy(std::string_view s) {
  std::string out;
  usize i = 0;
  const auto byte = [&](usize k) { return static_cast<u8>(s[k]); };
  while (i < s.size()) {
    const u8 b = byte(i);
    if (b < 0x80) {
      out += static_cast<char>(b);
      ++i;
      continue;
    }
    usize need = 0;
    u8 lo = 0x80, hi = 0xBF;
    if (b >= 0xC2 && b <= 0xDF) {
      need = 1;
    } else if (b >= 0xE0 && b <= 0xEF) {
      need = 2;
      if (b == 0xE0) lo = 0xA0;
      if (b == 0xED) hi = 0x9F;
    } else if (b >= 0xF0 && b <= 0xF4) {
      need = 3;
      if (b == 0xF0) lo = 0x90;
      if (b == 0xF4) hi = 0x8F;
    }
    usize k = i + 1;
    usize got = 0;
    while (got < need && k < s.size()) {
      const u8 c = byte(k);
      const u8 l = got == 0 ? lo : u8{0x80};
      const u8 h = got == 0 ? hi : u8{0xBF};
      if (c < l || c > h) break;
      ++k;
      ++got;
    }
    if (need != 0 && got == need) {
      out.append(s.substr(i, k - i));
    } else {
      out += "\xEF\xBF\xBD";
    }
    i = (need == 0) ? i + 1 : k;
  }
  return out;
}

}  // namespace detail

}  // namespace larp::gpu::host
