// sparse.rs in the running program (sparse-2): see gpu/sparse_install.h.
#include "larp/gpu/sparse_install.h"

#include <format>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "env_win.h"
#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/heaps.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/pieces.h"

#include <d3d12.h>

namespace larp::gpu::sparse {

namespace {

// The caller's reference to a host object as a HostRef (null: none).
HostRef held(void* object) {
  if (object == nullptr) return nullptr;
  return HostRef(object, [](void* p) { host::device_calls().release(p); });
}

ID3D12Device* device() {
  host::Host* h = host::host();
  return h == nullptr ? nullptr : h->device;
}

std::wstring wide(const char* name) {
  std::wstring out;
  for (const char* p = name; *p != '\0'; ++p) out += static_cast<wchar_t>(static_cast<unsigned char>(*p));
  return out;
}

// larp_core::switch::on: unset or an off word is off; an on word on; anything else on, with a warning.
bool switch_on(const char* name) {
  const std::optional<std::string> raw = env::var(wide(name).c_str());
  if (!raw) return false;
  std::string said(switches::detail::trimmed(*raw));
  for (char& ch : said) {
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
  }
  if (said == "1" || said == "on" || said == "true" || said == "yes") return true;
  if (said.empty() || said == "0" || said == "off" || said == "false" || said == "no") return false;
  log_text(Level::Warn, "larp_core::switch",
           std::format("{}: \"{}\" is not a switch word, read as on; use 1 or 0", name, *raw));
  return true;
}

// What host::retire((ended, back)) holds: the buffers let go before the pieces, each in its order.
struct Ended {
  std::vector<HostRef> buffers;
  std::vector<Piece> pieces;
  Ended(std::vector<HostRef>&& b, std::vector<Piece>&& p) : buffers(std::move(b)), pieces(std::move(p)) {}
  Ended(Ended&&) noexcept = default;
  Ended& operator=(Ended&&) noexcept = default;
  Ended(const Ended&) = delete;
  Ended& operator=(const Ended&) = delete;
  ~Ended() {
    for (HostRef& b : buffers) b.reset();
    for (Piece& p : pieces) p.held.reset();
  }
};

}  // namespace

SparseCalls real_sparse_calls() {
  SparseCalls c = sparse_calls();
  c.host_present = [] { return host::host() != nullptr; };
  c.tiled_resources_tier = []() -> std::optional<i32> {
    ID3D12Device* d = device();
    if (d == nullptr) return std::nullopt;
    D3D12_FEATURE_DATA_D3D12_OPTIONS options{};
    if (FAILED(d->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof options))) return std::nullopt;
    return static_cast<i32>(options.TiledResourcesTier);
  };
  c.env = [](const char* name) { return env::var(wide(name).c_str()); };
  c.on_wine = [] { return host::on_wine(); };
  c.switch_on = switch_on;
  c.create_reserved = [](u64 width, u32 state) -> Created {
    ID3D12Device* d = device();
    if (d == nullptr) return {static_cast<i32>(E_POINTER), nullptr};
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = width;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc = {1, 0};
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ID3D12Resource* made = nullptr;
    const HRESULT hr =
        d->CreateReservedResource(&desc, static_cast<D3D12_RESOURCE_STATES>(state), nullptr, IID_PPV_ARGS(&made));
    return {static_cast<i32>(hr), held(made)};
  };
  c.tiles = [](hostmem::Pool pool, u64 len) -> std::optional<Piece> {
    ID3D12Device* d = device();
    if (d == nullptr) return std::nullopt;
    std::optional<heaps::Tiles> got = heaps::tiles(d, heaps::Kind::Card, static_cast<heaps::Pool>(pool), len);
    if (!got) return std::nullopt;
    auto tiles = std::make_shared<heaps::Tiles>(std::move(*got));
    Piece p;
    p.heap = tiles->heap();
    p.at = tiles->at();
    p.held = std::move(tiles);
    return p;
  };
  c.now_us = [] { return host::now_us(); };
  c.retire_buffer = [](HostRef&& resource) { host::retire(std::move(resource)); };
  c.retire = [](std::vector<HostRef>&& ended, std::vector<Piece>&& back) {
    host::retire(Ended(std::move(ended), std::move(back)));
  };
  c.update_tile_mappings = [](void* queue, void* resource, std::span<const u32> xs, std::span<const u32> sizes,
                              void* heap, std::span<const u32> flags, std::span<const u32> offsets,
                              std::span<const u32> counts) {
    const usize n = xs.size();
    std::vector<D3D12_TILED_RESOURCE_COORDINATE> coords(n);
    std::vector<D3D12_TILE_REGION_SIZE> regions(n);
    std::vector<D3D12_TILE_RANGE_FLAGS> ranges(n);
    for (usize i = 0; i < n; ++i) {
      coords[i] = {xs[i], 0, 0, 0};
      regions[i] = {};
      regions[i].NumTiles = sizes[i];
      regions[i].UseBox = FALSE;
      ranges[i] = static_cast<D3D12_TILE_RANGE_FLAGS>(flags[i]);
    }
    static_cast<ID3D12CommandQueue*>(queue)->UpdateTileMappings(
        static_cast<ID3D12Resource*>(resource), static_cast<UINT>(n), coords.data(), regions.data(),
        static_cast<ID3D12Heap*>(heap), static_cast<UINT>(n), ranges.data(), offsets.data(), counts.data(),
        D3D12_TILE_MAPPING_FLAG_NONE);
  };
  return c;
}

void install() {
  set_sparse_calls(real_sparse_calls());

  pieces::PiecesCalls p = pieces::pieces_calls();
  p.sparse_new = [](u64 size) -> pieces::HostRef {
    return Sparse::make(size, pieces::kChunk, D3D12_RESOURCE_STATE_COMMON, Class::Geometry);
  };
  p.sparse_whole = [] { whole(Class::Geometry); };
  p.sparse_span = [](const pieces::HostRef& sparse, u64 offset, u64 len) -> pieces::HostRef {
    std::optional<Span> span = std::static_pointer_cast<Sparse>(sparse)->span(offset, len);
    if (!span) return nullptr;
    return std::make_shared<Span>(std::move(*span));
  };
  p.sparse_resource = [](const pieces::HostRef& sparse) -> pieces::HostRef {
    return std::static_pointer_cast<Sparse>(sparse)->resource();
  };
  pieces::set_pieces_calls(p);
}

}  // namespace larp::gpu::sparse
