// draw.rs's asks before a draw is recorded (gpu/draw.h, gpu-draw-5a): the
// host's user-data words, title memory made ready, the targets' name, the
// targets' uses noted once per epoch, and the input buffers set again only
// where they do not stand. The refdiff mode gpu-draw-prep runs the same
// functions against the Rust's lines.
#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/shader/emit/shader.h"
#include "larp/shader/emit/sites.h"

using namespace larp;
namespace dr = larp::gpu::draw;
namespace sh = larp::gpu::shadow;
namespace em = larp::shader::emit;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::string g_said;
std::pair<u64, u64> g_uses_key{1, 1};
std::vector<sh::ShadowRef> g_copies;

void hooks() {
  dr::DrawHooks h;
  h.view_address = [](u64 handle) -> std::optional<u64> {
    if (handle % 8 == 4) return std::nullopt;
    return 0x1234'0000'5678ull + handle;
  };
  h.structure_view = [](u64 handle) -> std::optional<u64> { return handle * 2; };
  h.memory_ready = [](const dr::HostList*, usize, std::span<const u64> a, std::span<const u32> c,
                      bool) -> std::optional<dr::MemoryReady> {
    return dr::MemoryReady{0, 0, static_cast<u32>(a.size() * 100 + c.size())};
  };
  h.texture_size = [](usize t) -> std::optional<std::pair<u64, u32>> {
    if (t == 0x99) return std::nullopt;
    return std::pair<u64, u32>{t * 10, static_cast<u32>(t)};
  };
  h.host_list_uses_key = [](const dr::HostList*) { return g_uses_key; };
  h.list_uses = [](const dr::HostList*, usize t, u32 state) {
    g_said += " u" + std::to_string(t) + ":" + std::to_string(state);
  };
  h.shadow_find = [](u64 a, u64 l) -> dr::ShadowRef {
    for (const auto& c : g_copies)
      if (c->start <= a && a + l <= c->start + c->len) return c;
    return nullptr;
  };
  h.vertex_buffers = [](const dr::HostList*, std::span<const dr::VertexView> v) {
    g_said += " v" + std::to_string(v.size());
  };
  h.index_buffer = [](const dr::HostList*, const dr::IndexView& v) { g_said += " i" + std::to_string(v.address); };
  dr::set_draw_hooks(h);
}

std::string took() { return std::exchange(g_said, std::string()); }

}  // namespace

TEST(gpu_draw_host_words) {
  hooks();
  dr::State s;
  s.quad_bits = 0xa5;
  s.graphics = {dr::RootTable{0x1000}, dr::RootConstants{{1, 2}}};
  CK(s.host_word(false, em::shader::kUserGroupBase, 0, 0, nullptr) == 0);
  CK(s.host_word(false, em::shader::kUserZero, 0, 0, nullptr) == 0);
  CK(s.host_word(false, em::shader::kUserQuadMask, 0, 0, nullptr) == 0xa5);
  const dr::MemoryReady ready{0, 0, 77};
  CK(s.host_word(false, em::shader::kUserMemoryBase, 0, 0, &ready) == 77);
  CK(s.host_word(false, em::shader::kUserMemoryBase, 0, 0, nullptr) == 0);
  CK(s.host_word(false, em::sites::kUserRtas + 3, 0, 0, nullptr) == 0);
  CK(s.host_word(false, 0x1ff, 0, 0, nullptr) == 0);
  CK(s.host_word(false, em::shader::kUserViewAddress, 0, 2, nullptr) == 0x5678u + 0x1008);
  CK(s.host_word(false, em::shader::kUserViewAddress + 1, 0, 2, nullptr) == 0x1234u);
  // No view at that dword; a slot that holds no table.
  CK(s.host_word(false, em::shader::kUserViewAddress, 0, 1, nullptr) == 0);
  CK(s.host_word(false, em::shader::kUserViewAddress, 1, 0, nullptr) == 0);
  CK(s.structure_view_address(false, 0, 3) == std::optional<u64>(0x2018));
  CK(!s.structure_view_address(false, 1, 0));
  CK(!s.structure_view_address(true, 0, 0));
}

TEST(gpu_draw_memory_ready_and_targets_name) {
  hooks();
  dr::State s;
  const dr::HostList* list = reinterpret_cast<const dr::HostList*>(&s);
  s.compute = {dr::RootView{0x10, 4}, dr::RootConstants{{1, 2, 3}}, dr::RootView{0x20, 4}};
  CK(!s.memory_ready(list, true, false));
  s.heaps[0] = 0x40;
  CK(s.memory_ready(list, true, false)->base == 203);
  CK(s.targets_name() == "draws, no target");
  s.depth = 0x7;
  CK(s.targets_name() == "draws 70x7, depth only");
  s.targets = {0x3};
  CK(s.targets_name() == "draws 30x3, 1 target and depth");
  s.targets = {0x99, 0x3};
  CK(s.targets_name() == "draws, no target");
  s.targets = {0x5, 0x3};
  s.depth = 0;
  CK(s.targets_name() == "draws 50x5, 2 targets");
}

TEST(gpu_draw_targets_used_once_per_epoch) {
  hooks();
  dr::State s;
  const dr::HostList* list = reinterpret_cast<const dr::HostList*>(&s);
  s.targets = {0x3, 0x5};
  s.depth = 0x7;
  s.depth_state = 0x10;
  took();
  s.targets_used(list);
  CK(took() == " u3:4 u5:4 u7:16");
  s.targets_used(list);
  CK(took().empty());
  g_uses_key = {1, 2};
  s.targets_used(list);
  CK(took() == " u3:4 u5:4 u7:16");
  s.depth = 0;
  s.targets_used(list);
  CK(took() == " u3:4 u5:4");
}

TEST(gpu_draw_input_buffers_stand) {
  hooks();
  g_copies.clear();
  g_copies.push_back(sh::Shadow::make(nullptr, nullptr, 0x9000, 0x1000, 0x100));
  dr::State s;
  const dr::HostList* list = reinterpret_cast<const dr::HostList*>(&s);
  s.vertex[1] = dr::VertexView{0x1010, 0x20, 16};
  s.index = dr::IndexView{0x1080, 0x10, 42};
  took();
  CK(s.input_buffers(list, 0b11, true));
  CK(took() == " v2 i" + std::to_string(0x9080));
  CK(s.input_copies.size() == 2);
  // Both stand: nothing is set again.
  CK(s.input_buffers(list, 0b11, true));
  CK(took().empty());
  // Another layout: the vertex buffers only.
  CK(s.input_buffers(list, 0b10, true));
  CK(took() == " v2");
  // An index buffer with no host copy: the draw is dropped.
  s.input_index.reset();
  s.index = dr::IndexView{0x5000, 0x10, 42};
  CK(!s.input_buffers(list, 0b10, true));
  CK(s.input_copies.size() == 1);
  g_copies.clear();
}
