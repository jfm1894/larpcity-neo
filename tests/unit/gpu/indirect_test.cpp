// indirect.rs (gpu/indirect.h, gpu-mods-a-1): which programs are exempt from
// the split and why, the layouts the clamp takes, the clamp recorded with its
// addresses rebased past u32, bound_split's refusals, and install()'s
// entries. Through the templates with a stand-in of what they ask. The
// refdiff mode gpu-indirect runs them against the Rust's lines.
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/indirect.h"
#include "larp/gpu/pipeline.h"

using namespace larp;
namespace in = larp::gpu::indirect;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Asks {
  std::vector<std::string> said;
  std::vector<u64> addresses;  // answered in turn
  usize next = 0;
  bool has_clamp = true;
  std::optional<u64> budget_is = 0x1000;
  std::optional<std::pair<int, u64>> slot = std::pair<int, u64>{5, 48};
  int clamp_object = 1;
  u64 gpu(int id) {
    said.push_back("ga" + std::to_string(id));
    return addresses.at(next++);
  }
  int commands(int list) { return list; }
  void set_root_signature(int, int) { said.push_back("RS"); }
  void set_pipeline(int, int) { said.push_back("PS"); }
  void root_uav(int, u32 i, u64 at) { said.push_back("U" + std::to_string(i) + "." + std::to_string(at)); }
  void root_srv(int, u32 i, u64 at) { said.push_back("S" + std::to_string(i) + "." + std::to_string(at)); }
  void root_constants(int, const in::Constants& k) {
    std::string s = "K";
    for (u32 v : k) s += "." + std::to_string(v);
    said.push_back(s);
  }
  void dispatch(int, u32 x) { said.push_back("D" + std::to_string(x)); }
  const int* clamp() { return has_clamp ? &clamp_object : nullptr; }
  std::optional<u64> budget(int) { return budget_is; }
  std::optional<std::pair<int, u64>> indirect_slot(int, u64 bytes) {
    said.push_back("is" + std::to_string(bytes));
    return slot;
  }
  void wait_clamp_after(int) { said.push_back("W"); }
};

}  // namespace

TEST(indirect_bounded_and_layouts) {
  CK(!in::bounded("2dc364df5d3278b8").has_value());  // OVER: in parts
  CK(in::bounded("3b471c122be79b3e") == in::Bound::Cpu);
  CK(in::bounded("2854b7f2e22168ed") == in::Bound::Screen);
  CK(in::bounded("0184869d6e47e5fa") == in::Bound::Writer);
  CK(in::bounded("0000000000000000") == in::Bound::Unread);
  CK(in::bounded("") == in::Bound::Unread);
  CK(in::detail::over().size() == 11 && in::detail::bounded_table().size() == 83);
  CK(in::min_stride(0) == 16u && in::min_stride(1) == 20u && in::min_stride(2) == 12u && in::min_stride(10) == 12u);
  CK(!in::min_stride(3).has_value());
  CK(in::validate_layout({2, 12, 1}, 0, std::nullopt) == 12u);
  CK(!in::validate_layout({2, 8, 1}, 0, std::nullopt).has_value());     // short
  CK(!in::validate_layout({2, 14, 1}, 0, std::nullopt).has_value());    // odd stride
  CK(!in::validate_layout({2, 12, 1}, 2, std::nullopt).has_value());    // odd offset
  CK(!in::validate_layout({0, 16, 1}, 0, u64{6}).has_value());          // odd count offset
  CK(!in::validate_layout({0, 16, 0x1000'0000}, 0, std::nullopt).has_value());  // past u32
  CK(in::validate_layout({0, 16, 0}, 0, std::nullopt) == 0u);
  CK(in::kSource.starts_with("\n") && in::kSource.ends_with("}\n"));
}

TEST(indirect_clamp_recorded_and_rebased) {
  Asks a;
  // src offset past u32 with its bytes: the source rebased, offset 0.
  a.addresses = {0x1'0000, 0x2'0000, 0x3'0000};
  const bool done = in::record_clamp_at_by(a, 1, 7, 9, 8, 0x400, 2, 0xFFFF'FFF0ull, std::optional<std::pair<int, u64>>{{3, 16}},
                                           {0, 16, 65}, 0);
  CK(done);
  const std::vector<std::string> want{"ga2", "ga9", "ga3", "RS", "PS", "U4.1024", "K.0.16.65.0.1.16",
                                      "S1." + std::to_string(0x1'0000ull + 0xFFFF'FFF0ull), "S2.196608",
                                      "U3.131080", "D2"};
  CK(a.said == want);
  // A misaligned destination: nothing recorded.
  Asks b;
  b.addresses = {0x1'0000, 0x2'0002};
  CK(!in::record_clamp_at_by(b, 1, 7, 9, 0, 0x400, 2, 0, std::optional<std::pair<int, u64>>{}, {2, 12, 1}, 0));
  CK(b.said.size() == 2);
  // No records: true, nothing bound.
  Asks c;
  c.addresses = {0x1'0000, 0x2'0000};
  CK(in::record_clamp_at_by(c, 1, 7, 9, 0, 0x400, 2, 0, std::optional<std::pair<int, u64>>{}, {2, 12, 0}, 0));
  CK(c.said.size() == 2);
}

TEST(indirect_bound_split) {
  Asks a;
  a.addresses = {0x1'0000, 0x2'0000};
  const auto split = in::bound_split_by(a, 7, 2, 0x40);
  CK(split.has_value() && split->first == 5 && split->second == 48);
  CK(a.said.front() == "is24" && a.said.back() == "W");
  CK(a.said[a.said.size() - 3] == "U3." + std::to_string(0x2'0000 + 48) && a.said[a.said.size() - 2] == "D1");
  Asks none;
  none.has_clamp = false;
  CK(!in::bound_split_by(none, 7, 2, 0x40).has_value() && none.said.empty());
  Asks no_budget;
  no_budget.budget_is = std::nullopt;
  CK(!in::bound_split_by(no_budget, 7, 2, 0x40).has_value() && no_budget.said.empty());
  Asks odd;
  CK(!in::bound_split_by(odd, 7, 2, 0x42).has_value() && odd.said.empty());
}

TEST(indirect_install_fills_its_entries) {
  const auto draw_before = gpu::draw::draw_hooks();
  const auto pipe_before = gpu::pipeline::pipeline_hooks();
  in::install();
  CK(gpu::draw::draw_hooks().indirect_bounded != nullptr && gpu::draw::draw_hooks().indirect_bound_split != nullptr);
  CK(gpu::pipeline::pipeline_hooks().indirect_own_pipeline != nullptr);
  CK(!gpu::draw::draw_hooks().indirect_bounded("2dc364df5d3278b8"));
  CK(gpu::draw::draw_hooks().indirect_bounded("ff6fdf23ce0b9048"));
  CK(gpu::draw::draw_hooks().bind == draw_before.bind);
  gpu::draw::set_draw_hooks(draw_before);
  gpu::pipeline::set_pipeline_hooks(pipe_before);
}
