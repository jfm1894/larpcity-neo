// draw.rs's State::bind (gpu/draw_bind.h, gpu-draw-8b): rt.rs's positions'
// slots; the heaps, root signature and pipeline set only where they changed;
// a stage's user data sent with its tables' list offsets; the draw dropped
// where its tables' lists could not be made. Through the template with a
// stand-in of what it asks. The refdiff mode gpu-draw-bind runs it against
// the Rust's lines.
#include <array>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/draw_bind.h"

using namespace larp;
namespace dr = larp::gpu::draw;
using larp::shader::RootType;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Shader {
  std::string hash = "h";
};
struct Host {
  std::vector<shader::resource::TableCbv> table_cbvs;
  std::vector<gpu::UserData> user_data;
};
struct Translated {
  Host host;
  bool stores = false;
  bool stores_by_address = false;
};
struct Plan {
  bool lists = false;
  bool memory = false;
  bool structures = false;
  std::array<std::optional<std::pair<u8, u32>>, 4> structure_user{};
  std::vector<u32> table_used;
  [[nodiscard]] bool is_biased(u8) const noexcept { return false; }
};
struct Stage {
  std::shared_ptr<Shader> shader = std::make_shared<Shader>();
  std::optional<std::pair<u32, u32>> user_data;
  std::vector<std::pair<u8, u32>> root_cbvs, root_srvs, root_uavs;
  std::vector<u32> table_cbvs;
  bool walks_listed = false;
  bool heap_structures = false;
  Plan plan;
  Translated t;
  [[nodiscard]] const Translated& translated() const { return t; }
};
struct Pipe {
  usize pso = 0x20;
  usize root = 0x30;
  std::string name = "p";
  std::vector<Stage> stages;
};

struct Sent {
  std::vector<std::tuple<u32, dr::Arg, u64>> set_;
  std::vector<std::pair<u32, std::vector<u32>>> constants_;
  int begins = 0;
  void set(const dr::HostList*, bool, u32 param, dr::Arg kind, u64 value) { set_.emplace_back(param, kind, value); }
  void constants(const dr::HostList*, bool, u32 param, std::span<const u32> v) {
    constants_.emplace_back(param, std::vector<u32>(v.begin(), v.end()));
  }
  void begin(bool) { ++begins; }
};
struct St {
  std::array<usize, 2> heaps{1, 0};
  std::array<usize, 2> host_heaps{};
  std::array<usize, 2> host_roots{};
  usize host_pipeline = 0;
  u64 targets_key = 0;
  std::vector<dr::Root> roots;
  Sent sent;
  struct {
    std::vector<std::pair<u8, u32>> made;
    std::vector<u32> values;
  } scratch;
  template <class F>
  void bind_root_if_changed(bool cs, usize root, F&& set) {
    if (host_roots[cs ? 1 : 0] != root) {
      set();
      host_roots[cs ? 1 : 0] = root;
      sent.begin(cs);
    }
  }
  void set_again(const dr::HostList*) {}
  std::string targets_name() const { return "t"; }
  const std::vector<dr::Root>& roots_ref(bool) const { return roots; }
  std::optional<dr::MemoryReady> memory_ready(const dr::HostList*, bool, bool) { return dr::MemoryReady{}; }
  u32 host_word(bool, u32, u8, u32, const dr::MemoryReady*) const { return 0x77; }
  u32 user_value(bool, u8, RootType, u32) const { return 0x55; }
  std::optional<u64> structure_view_address(bool, u8, u32) const { return std::nullopt; }
  std::optional<std::tuple<dr::HostRef, u64, u64, u64>> upload_view(const dr::HostList*, u64) { return std::nullopt; }
};

struct Fake {
  using Heap = usize;
  int heaps_set = 0, roots_set = 0, psos_set = 0, kept = 0, dropped = 0;
  std::optional<u64> lists_view = 0x900;
  std::vector<std::pair<u8, u32>> lists_made;
  bool memo_scope(const dr::HostList*) { return false; }
  bool pass_state_left(const dr::HostList*) { return false; }
  bool draws_by_pipeline() { return false; }
  template <class F>
  void mark(const dr::HostList*, u64, F&&) {}
  std::string pipeline_name(const Pipe& p) { return p.name; }
  usize id(usize o) { return o; }
  void cast_use_clear() {}
  std::optional<Heap> heap_host(usize h) { return 0x100 + h; }
  void keep(const dr::HostList*, usize) { ++kept; }
  void descriptor_heaps(const dr::HostList*, std::span<const Heap>) { ++heaps_set; }
  void root_signature(const dr::HostList*, bool, usize) { ++roots_set; }
  void pipeline_state(const dr::HostList*, usize) { ++psos_set; }
  void used_pipeline(const dr::HostList*, const std::string&) {}
  void walks_bound(const std::string&) {}
  bool heap_structures(const dr::HostList*, const std::string&) { return true; }
  void walks_unbuilt(const std::string&) {}
  void set_stores(bool) {}
  std::optional<u64> table_lists(St&, const dr::HostList*, const Translated&, const Plan&, bool,
                                 std::vector<std::pair<u8, u32>>& made) {
    made.insert(made.end(), lists_made.begin(), lists_made.end());
    return lists_view;
  }
  void sampler_tables(St&, const dr::HostList*, const std::vector<u32>&, bool) {}
  void once_lists() { ++dropped; }
  void once_memory() { ++dropped; }
  u32 view_bias(St&, bool, u8) { return 3; }
  std::optional<std::pair<u64, u64>> rt_structure(const dr::HostList*, std::optional<u64>, const std::string&, u32) {
    return std::nullopt;
  }
  std::optional<u64> heap_buffers(St&, const dr::HostList*) { return std::nullopt; }
  std::optional<u64> view_shifts(St&, const dr::HostList*) { return std::nullopt; }
  void once_strides() {}
  void once_shifts() {}
  void once_unset_read(u8) {}
  void once_unset_write(u8) {}
  void once_positions(u8) {}
  bool root_srv_at(St&, const dr::HostList*, std::optional<u64>, u32, bool) { return true; }
  std::optional<u64> root_srv(St&, const dr::HostList*, u64, u64, bool) { return std::nullopt; }
  std::optional<u64> root_view(St&, const dr::HostList*, u64, u64) { return std::nullopt; }
  std::optional<dr::TableRoot> table_root(St&, const dr::HostList*, bool, const shader::resource::TableCbv& view,
                                         std::span<const std::pair<u8, u32>>) {
    return dr::direct_table_root(0x1230, 128, 64, view);
  }
  std::optional<u64> rt_pool() { return std::nullopt; }
  std::optional<u64> rt_counters() { return 0x44; }
  bool root_uav(St&, const dr::HostList*, std::optional<u64>, u32, bool, bool) { return true; }
};

}  // namespace

TEST(draw_table_cbv_range_and_bias) {
  const shader::resource::TableCbv fixed{3, 8, 64, 0};
  const auto root = dr::direct_table_root(0x12f0, 128, 64, fixed);
  REQUIRE(root.has_value());
  CK(root->gpu == 0x1200 && root->bias == 15);
  CK(!dr::direct_table_root(0x1204, 128, 64, fixed));
  CK(!dr::direct_table_root(0x1200, 60, 64, fixed));
  CK(!dr::direct_table_root(0x1200, 128, 60, fixed));
  CK(!dr::direct_table_root(0x1200, 128, 0, fixed));
  CK(!dr::direct_table_root(0x1210, 65536, 65536, {3, 8, 65524, 0}));
  CK(dr::direct_table_root(0x1210, 65536, 65536, {3, 8, 65520, 0}));
  CK(!dr::direct_table_root(0x1200, 65536, 64, {3, 8, 0, 1}));
  CK(dr::direct_table_root(0x1200, 65536, 65536, {3, 8, 0, 1}));
  Fake a;
  St st;
  Pipe p;
  auto& s = p.stages.emplace_back();
  s.user_data = std::pair<u32, u32>{4, 4};
  s.t.host.table_cbvs.push_back(fixed);
  s.table_cbvs.push_back(5);
  s.t.host.user_data = {{1, 3, static_cast<RootType>(shader::resource::kUserTableBias), 8}};
  CK(dr::bind_by(a, st, nullptr, p, true));
  REQUIRE(st.sent.set_.size() == 1 && st.sent.constants_.size() == 1);
  CK(st.sent.set_[0] == std::tuple<u32, dr::Arg, u64>{5, dr::Arg::Cbv, 0x1200});
  CK(st.sent.constants_[0].second == std::vector<u32>{0, 3, 0, 0});
}

TEST(draw_bind_positions_slots) {
  CK(dr::is_positions_slot(254));
  CK(dr::is_positions_slot(248) && dr::is_positions_slot(251));
  CK(!dr::is_positions_slot(252) && !dr::is_positions_slot(247) && !dr::is_positions_slot(255));
  CK(dr::instances_view(250) == std::optional<usize>(2));
  CK(!dr::instances_view(254));
  CK(dr::root_other(static_cast<RootType>(0x103)) && !dr::root_other(RootType::Table));
}

TEST(draw_bind_sets_what_changed_and_sends_user_data) {
  Fake a;
  St st;
  Pipe p;
  Stage s;
  s.plan.lists = true;
  s.user_data = std::pair<u32, u32>{4, 3};
  s.t.host.user_data = {{0, 2, RootType::Table, 0}, {1, 5, RootType::Constants, 0},
                        {2, 0, static_cast<RootType>(gpu::kUserViewBias), 0}};
  s.root_srvs = {{gpu::kSlotTables, 6}};
  s.root_uavs = {{gpu::kSlotRtCounts, 7}};
  p.stages.push_back(s);
  a.lists_made = {{2, 0x40}};
  CK(dr::bind_by(a, st, nullptr, p, false));
  CK(a.heaps_set == 1 && a.roots_set == 1 && a.psos_set == 1);
  CK(a.kept == 3);
  REQUIRE(st.sent.constants_.size() == 1);
  CK(st.sent.constants_[0].first == 4);
  CK((st.sent.constants_[0].second == std::vector<u32>{0x40, 0x55, 3}));
  REQUIRE(st.sent.set_.size() == 2);
  CK((st.sent.set_[0] == std::tuple<u32, dr::Arg, u64>{6, dr::Arg::Table, 0x900}));
  CK((st.sent.set_[1] == std::tuple<u32, dr::Arg, u64>{7, dr::Arg::Uav, 0x44}));
  // Again: nothing changed, nothing set again.
  CK(dr::bind_by(a, st, nullptr, p, false));
  CK(a.heaps_set == 1 && a.roots_set == 1 && a.psos_set == 1);
  CK(st.scratch.made.size() == 1 && st.scratch.values.size() == 3);
}

TEST(draw_bind_drops_without_its_tables_lists) {
  Fake a;
  St st;
  Pipe p;
  Stage s;
  s.plan.lists = true;
  p.stages.push_back(s);
  a.lists_view = std::nullopt;
  CK(!dr::bind_by(a, st, nullptr, p, true));
  CK(a.dropped == 1);
  a.lists_view = 0x900;
  a.lists_made = {{1, ~u32{0}}};
  CK(!dr::bind_by(a, st, nullptr, p, true));
  CK(a.dropped == 2);
  a.lists_made.clear();
  CK(dr::bind_by(a, st, nullptr, p, true));
}
