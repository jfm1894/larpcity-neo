// A translated shader as the graphics layer takes it (larp-shader
// emit/mod.rs's HostShader and UserData, and the binding constants of
// emit/shader.rs and emit/sites.rs that the pipelines read).
//
// The translator itself (emit/lower.rs) is not ported: translations reach
// the layer through pipeline::PipelineHooks, and from the shader cache
// (gpu/shader_cache.h), whose entries are this structure encoded. Once the
// emitter's own header has these, this one only names them.
#pragma once

#include <algorithm>
#include <array>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/shader/emit/sampler.h"
#include "larp/shader/native.h"
#include "larp/shader/resource.h"

namespace larp::gpu {

// One dword of user data and the root parameter that fills it.
struct UserData {
  // Dword in the user-data buffer (the console's user-data index).
  u32 index = 0;
  // Root parameter index in the title's root signature.
  u8 slot = 0;
  // Constants or Table, or one of the host's own (kUserViewBias, kUserRtas + k).
  shader::RootType root{};
  // Dword within the parameter.
  u32 dword = 0;
  friend constexpr bool operator==(const UserData&, const UserData&) = default;
};

struct HostShader {
  shader::HwStage stage{};
  // The DXIL container, hashed as D3D12 expects.
  std::vector<u8> dxil;
  // The user-data dwords the shader reads.
  std::vector<UserData> user_data;
  // Immediate samplers: the four sampler words of s<n>.
  std::vector<std::array<u32, 4>> samplers;
  // The same samplers decoded, s<n> at position n.
  std::vector<shader::emit::StaticSampler> static_samplers;
  // Root CBVs, SRVs and UAVs the shader reads: root parameter indices, each
  // bound as b/t/u<index> in kRootCbvSpace.
  std::vector<u8> root_cbvs, root_srvs, root_uavs;
  std::vector<shader::resource::TableCbv> table_cbvs;
  // Heap descriptors that can be selected from root state at bind time.
  std::vector<shader::resource::RootIndexedView> root_indexed_views;
  // Table descriptors (root parameter, dword in the table) whose buffer the
  // shader moves sixteen bits a channel through as unsigned integers.
  std::vector<std::pair<u8, u32>> half_views;
  // The accesses lowered so, for the log.
  u32 half_accesses = 0;
  // A console wave64 compute program run as two host waves of 32: the LDS
  // meetings made, and those left out.
  std::array<u32, 2> lds_meetings{};
  // The tables' constant views the program reads: root parameter, dword of
  // the view in its table, end of its reads at fixed offsets, reads at
  // computed ones.
  std::vector<std::array<u32, 4>> constant_reads;
  // The table entries (root parameter, entry) whose dword the program takes
  // as a view's heap slot alone; kEveryEntry: any entry of the table.
  std::vector<std::pair<u8, u32>> slot_views;

  // Size of the user-data buffer the shader declares, in dwords (a multiple
  // of 4; 0 when it reads none). Root constants must cover it.
  [[nodiscard]] u32 user_data_dwords() const noexcept {
    u32 n = 0;
    for (const UserData& u : user_data) n = std::max(n, u.index + 1);
    return (n + 3) / 4 * 4;
  }
  friend bool operator==(const HostShader&, const HostShader&) = default;
};

// The entry of HostShader::slot_views that stands for every entry of its table.
inline constexpr u32 kEveryEntry = ~u32{0};

// emit/shader.rs: where user data, immediate samplers and root views are bound.
inline constexpr u32 kUserDataSpace = 0;
inline constexpr u32 kSamplerSpace = 0;
inline constexpr u32 kRootCbvSpace = 1;
// The root SRV of the table lists, of title memory by address, and the root
// UAV of its fault notes.
inline constexpr u8 kSlotTables = 252;
inline constexpr u8 kSlotMemory = 254;
inline constexpr u8 kSlotFaults = 253;
// RootType::Other code of a user-data dword the host sets: the early bytes of
// a root SRV's raw view.
inline constexpr u32 kUserViewBias = 0x103;

// emit/sites.rs: the host structure views of a program that traces rays.
inline constexpr u8 kRtasViews = 4;
inline constexpr u8 kSlotRtas = 248;
inline constexpr u8 kSlotRtCounts = 252;
inline constexpr u32 kUserRtas = 0x105;
[[nodiscard]] constexpr bool is_rtas_slot(u8 slot) noexcept { return slot >= kSlotRtas && slot < kSlotRtas + kRtasViews; }

}  // namespace larp::gpu
