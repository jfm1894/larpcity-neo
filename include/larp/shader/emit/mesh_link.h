#pragma once

#include "larp/shader/emit/bitcode.h"
#include "larp/shader/emit/container.h"
#include "larp/shader/emit/emit.h"

namespace larp::shader::emit {

// Offline pipeline specialization. Both stages belong to the same
// pipeline. Never install either as a generic translation for its hash.
struct MeshPair {
  HostShader mesh;
  HostShader pixel;
  usize removed = 0;
};
[[nodiscard]] std::optional<MeshPair> link_mesh(std::span<const u8> mesh, std::span<const u8> pixel);

namespace bitcode {
// Each entry maps an old signature element to its retained ID, or
// to kOmitted. Registers and columns stay fixed.
inline constexpr u32 kOmitted = ~u32{0};
bool remap_signature(Module& m, std::span<const u32> ids, bool pixel);
}
}  // namespace larp::shader::emit
