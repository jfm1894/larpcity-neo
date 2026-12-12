#pragma once

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "larp/core/hash.h"

namespace larp::gpu::mesh_pair {
using Bytes = std::span<const u8>;
using Key = std::array<u8, 32>;

inline Key identity(Bytes mesh, Bytes pixel) {
  return Blake3{}.str("neo.mesh-pair.v1").pod(u64{mesh.size()}).update(mesh).pod(u64{pixel.size()}).update(pixel).finish256();
}
inline std::string filename(const Key& id) {
  constexpr char hex[] = "0123456789abcdef";
  std::string name;
  for (const auto b : id) {
    name += hex[b >> 4];
    name += hex[b & 15];
  }
  return name + ".pair";
}

// The file is one unit so a pipeline can never take just one stage.
// Identity covers both original containers. The checksum covers the
// complete lengths and output bytes, including the input identity.
inline std::vector<u8> encode(const Key& id, Bytes mesh, Bytes pixel) {
  std::vector<u8> result(id.begin(), id.end());
  const u64 length = mesh.size();
  const auto* first = reinterpret_cast<const u8*>(&length);
  result.insert(result.end(), first, first + sizeof length);
  result.insert(result.end(), mesh.begin(), mesh.end());
  result.insert(result.end(), pixel.begin(), pixel.end());
  const auto checksum = blake3_256(result);
  result.insert(result.end(), checksum.begin(), checksum.end());
  return result;
}

inline std::optional<std::array<Bytes, 2>> decode(Bytes file, const Key& id) {
  if (file.size() < 72 + 64 || !std::ranges::equal(id, file.first(32))) return std::nullopt;
  u64 length = 0;
  std::memcpy(&length, file.data() + 32, sizeof length);
  if (length < 32 || length > file.size() - 72 - 32) return std::nullopt;
  if (!std::ranges::equal(blake3_256(file.first(file.size() - 32)), file.last(32))) return std::nullopt;
  const auto body = file.subspan(40, file.size() - 72);
  std::array<Bytes, 2> result{body.first(static_cast<usize>(length)), body.subspan(static_cast<usize>(length))};
  for (const auto stage : result) {
    u32 bytes = 0;
    std::memcpy(&bytes, stage.data() + 24, 4);
    if (bytes != stage.size() || std::memcmp(stage.data(), "DXBC", 4) != 0) return std::nullopt;
  }
  return result;
}
}  // namespace larp::gpu::mesh_pair
