// The PC container around emitted DXIL (port of larp-shader
// emit/container.rs): feature flags (SFI0), the signatures (ISG1, OSG1),
// pipeline state validation (PSV0) and the program (DXIL), laid out as
// validator version 1.6 lays them out, plus the container hash that D3D12
// checks.
//
// Arithmetic is the Rust's in release mode: 8-bit shifts take their count
// modulo 8, sums and products wrap.
#pragma once

#include <array>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::shader::emit {

// What a mesh shader declares beyond its thread-group size (emit/shader.rs's
// Mesh; shader.h uses this one).
struct Mesh {
  u32 max_vertices = 0;
  u32 max_primitives = 0;
  // 1 lines, 2 triangles.
  u8 topology = 0;
};

namespace container {

// One signature element: one row (D3D12 links stages by semantic).
struct SigElement {
  std::string name;
  u32 index = 0;
  // DXIL semantic kind (0 arbitrary, 1 vertex id, 3 position, 16 target...).
  u8 kind = 0;
  // DXIL component type (4 i32, 5 u32, 9 f32, 1 i1).
  u8 comp = 0;
  // DXIL interpolation mode (0 for none).
  u8 interp = 0;
  // Start row, if the element has a register.
  std::optional<u32> row;
  u8 col = 0;
  u8 cols = 0;
  // Components read (inputs) or written (outputs), relative to `col`.
  u8 usage = 0;
  // 16-bit on the console (declared 32-bit here).
  bool half = false;

  friend bool operator==(const SigElement&, const SigElement&) = default;
};

// ISG1/OSG1: 32-byte rows, then the names.
[[nodiscard]] std::vector<u8> signature(std::span<const SigElement> elements, bool input, bool sdk = false);

// The most a mesh shader's outputs may take, in bytes (D3D12).
inline constexpr u64 kMeshOutputLimit = 32 * 1024;

// A mesh shader's output size as the DXIL validator measures it against
// kMeshOutputLimit: 4 bytes per component of every vertex element and
// primitive element, times the maxima rounded up to multiples of 32.
[[nodiscard]] u64 mesh_output_bytes(std::span<const SigElement> vertex, std::span<const SigElement> primitive,
                                    u32 max_vertices, u32 max_primitives) noexcept;

// A resource bound by register, as PSV0 lists it.
struct Binding {
  // PSV resource type: 1 sampler, 2 CBV, 4 raw SRV, 7 raw UAV.
  u32 kind = 0;
  u32 space = 0;
  u32 reg = 0;
  // DXIL resource kind (13 cbuffer, 14 sampler).
  u32 dxil_kind = 0;
};

struct Psv {
  // PSV shader kind: 0 pixel, 1 vertex, 2 geometry, 5 compute.
  u8 stage = 0;
  // Vertex: writes SV_Position. Pixel: writes depth.
  bool flag = false;
  std::span<const SigElement> inputs;
  std::span<const SigElement> outputs;
  // Mesh: per-primitive outputs.
  std::span<const SigElement> prims;
  // Mesh: its state and the group-shared bytes it declares.
  std::optional<std::pair<Mesh, u32>> mesh;
  // Geometry (triangles in, triangle strips out on stream 0): its maximum
  // vertex count. `flag`: writes SV_Position.
  std::optional<u32> geometry;
  std::span<const Binding> bindings;
  // Compute: thread-group size and required wave size.
  std::array<u32, 3> threads{};
  std::optional<u32> wave_size;
};

// PSV0 with runtime info version 2 (validator 1.6).
[[nodiscard]] std::vector<u8> psv(const Psv& p, bool sdk = false);

struct Part {
  std::array<u8, 4> fourcc{};
  std::span<const u8> data;
};

// The container: parts in order, hashed.
[[nodiscard]] std::vector<u8> build(std::span<const Part> parts);

// The container hash D3D12 checks: MD5 whose last block carries the bit
// count first and `2 x bytes + 1` last instead of standard padding.
[[nodiscard]] std::array<u8, 16> hash(std::span<const u8> data) noexcept;

}  // namespace container
}  // namespace larp::shader::emit
