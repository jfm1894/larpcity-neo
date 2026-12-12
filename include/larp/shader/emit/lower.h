// GFX10 programs lowered to a DXIL module (port of larp-shader emit/lower.rs:
// what the other emit modules and the driver call; the lowering itself is
// src/shader/emit/lower_impl.h and the lower_*.cpp files).
//
// Where the Rust panics, `lower` gives `ShaderError::unsupported(0, kPanicked)`.
#pragma once

#include <array>
#include <expected>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/shader/emit/container.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/error.h"
#include "larp/shader/io.h"
#include "larp/shader/ir.h"
#include "larp/shader/native.h"
#include "larp/shader/resource.h"
#include "larp/shader/structure.h"

namespace larp::shader::emit::lower {

using Why = std::string_view;

// What `lower` reports where the Rust would panic.
inline constexpr std::string_view kPanicked = "the lowering panicked";

struct Lowered {
  std::vector<u8> dxil;
  // Bit n: immediate sampler n is used for comparisons.
  u64 cmp_samplers = 0;
  std::vector<u8> root_cbvs;
  std::vector<resource::TableCbv> table_cbvs;
  std::vector<u8> root_srvs;
  std::vector<u8> root_uavs;
  // See HostShader::half_views.
  std::vector<std::pair<u8, u32>> half_views;
  // See HostShader::half_accesses.
  u32 half_accesses = 0;
  // See HostShader::constant_reads.
  std::vector<std::tuple<u8, u32, u32, u32>> constant_reads;
  // See HostShader::slot_views.
  std::vector<std::pair<u8, u32>> slot_views;
  // See HostShader::lds_meetings.
  std::array<u32, 2> lds_meetings{};
  std::vector<UserData> user_data;
  std::vector<std::array<u32, 4>> samplers;
  // The wave size the shader requires of the host, if any.
  std::optional<u32> wave_size;
};

struct Parts {
  const NativeProgram& native;
  const ir::Program& p;
  const structure::Structured& st;
  const io::Io& io;
  const resource::Resources& res;
  std::vector<container::SigElement> inputs;
  std::vector<container::SigElement> outputs;
  std::vector<container::SigElement> prims;
  // Mesh: what the group id arrives multiplied by.
  u32 mesh_stride = 0;
  TranslationOptions options = translation_options();
};

[[nodiscard]] std::expected<Lowered, ShaderError> lower(const Parts& parts);

// The most passes a loop is given (emit.h's kDefaultLoopLimit is this).
inline constexpr u32 kLoopLimit = u32{1} << 20;

inline constexpr Why kLaneMask = "a lane mask read as data";
inline constexpr Why kMaskElsewhere = "a lane mask holding lanes elsewhere read as data";
inline constexpr std::string_view kOnlyData = "a descriptor read only as data";

// Which instructions read, and which phis take, each value; see lower_impl.h.
struct Readers;

[[nodiscard]] bool computed_with_readers(const ir::Program& p, const Readers& readers, ir::Value v, u32 depth);

using Regions = std::vector<std::pair<usize, std::vector<bool>>>;

[[nodiscard]] std::optional<std::vector<bool>> all_lane_blocks(const structure::Structured& st);
[[nodiscard]] std::optional<Regions> lane_regions(const structure::Structured& st);
[[nodiscard]] std::optional<Regions> branch_regions(const structure::Structured& st, bool every);
[[nodiscard]] std::optional<std::vector<bool>> own_loop_tests(const structure::Structured& st);
[[nodiscard]] std::optional<std::vector<bool>> quad_blocks(const structure::Structured& st);
[[nodiscard]] std::optional<std::vector<std::pair<usize, usize>>> scalar_escapes(const ir::Program& p,
                                                                                 const structure::Structured& st);
[[nodiscard]] std::optional<std::vector<usize>> branches_around(const structure::Structured& st,
                                                                std::span<const usize> needs);
[[nodiscard]] std::optional<std::vector<usize>> branches_around_of(const ir::Program& p,
                                                                   const structure::Structured& st,
                                                                   const resource::Resources& res,
                                                                   std::span<const usize> needs);
[[nodiscard]] bool needs_every_lane(std::string_view what);
[[nodiscard]] std::vector<usize> take_needs();
[[nodiscard]] std::array<u32, 2> take_live_quads();
[[nodiscard]] std::set<ir::Value> lane_uniform(const ir::Program& p, const structure::Structured& st,
                                               const std::vector<bool>& all);
// Ok: nullopt. Err: (offset, what).
[[nodiscard]] std::optional<std::pair<usize, std::string_view>> wave_local(const ir::Program& p,
                                                                           const structure::Structured& st);
[[nodiscard]] std::array<usize, 3> lane_reads(const ir::Program& p, HwStage stage, bool wave64);
[[nodiscard]] bool reads_mask_as_data(const structure::Structured& st, const ir::Inst& i);
[[nodiscard]] bool early_depth(const StageIo& io, std::span<const container::SigElement> outputs);

// The switches the driver sets around a lowering (the Rust's thread locals).
namespace detail {
struct Switches {
  bool split_joins = false;
  std::vector<usize> needs;
  std::array<u32, 2> live_quads{};
  bool console_branches = false;
  bool local_waves = false;
  bool idle_lds_reads = false;
  bool local_any = false;
  bool made = false;
  bool measured = false;
  bool quad_mask = false;
};
extern thread_local Switches switches;

// Sets a switch for the time of `f`, and puts back what it was (also when `f` throws).
template <class T, class F>
auto with(T Switches::* flag, T value, F&& f) {
  struct Restore {
    T Switches::* flag;
    T was;
    ~Restore() { switches.*flag = was; }
  } restore{flag, switches.*flag};
  switches.*flag = value;
  return f();
}
}  // namespace detail

template <class F>
auto with_split_joins(F&& f) {
  return detail::with(&detail::Switches::split_joins, true, f);
}
template <class F>
auto with_made(F&& f) {
  return detail::with(&detail::Switches::made, true, f);
}
[[nodiscard]] inline bool made_on() noexcept { return detail::switches.made; }
template <class F>
auto with_console_branches(F&& f) {
  return detail::with(&detail::Switches::console_branches, true, f);
}
template <class F>
auto with_local_waves(F&& f) {
  return detail::with(&detail::Switches::local_waves, true, f);
}
template <class F>
auto with_local_waves_any(F&& f) {
  return detail::with(&detail::Switches::local_any, true, [&] { return with_local_waves(f); });
}
template <class F>
auto with_idle_lds_reads(bool on, F&& f) {
  return detail::with(&detail::Switches::idle_lds_reads, on, f);
}
template <class F>
auto with_measured_descriptors(F&& f) {
  return detail::with(&detail::Switches::measured, true, f);
}
template <class F>
auto with_quad_mask(F&& f) {
  return detail::with(&detail::Switches::quad_mask, true, f);
}
// `with_lane_pairs`, `set_host_max_wave` and `host_uses_wave32` are in emit.h.

}  // namespace larp::shader::emit::lower
