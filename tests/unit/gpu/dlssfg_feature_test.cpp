// dlssfg.rs part 3b, the feature: NGX's made, evaluated and let go on a fake core; a context refused; OwnList and
// Pictures let go in the Rust's order. The calls table saved and restored.
#include <array>
#include <cstring>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "check.h"
#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/dlssfg.h"

using namespace larp;
namespace fg = larp::gpu::dlssfg;
namespace dl = larp::gpu::dlss;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_said;
std::vector<std::string> g_set;

void set_u32(dl::Params*, const char* name, u32 v) { g_set.push_back(std::string(name) + "=" + std::to_string(v)); }
void set_f32(dl::Params*, const char* name, f32) { g_set.emplace_back(name); }
void set_resource(dl::Params*, const char* name, void* v) {
  g_set.push_back(std::string(name) + "=" + std::to_string(reinterpret_cast<usize>(v)));
}
void set_pointer(dl::Params*, const char* name, const void*) { g_set.emplace_back(name); }
std::array<usize, 17> g_vtable{};
dl::Params g_params{};
u32 allocate(dl::Params** out) {
  *out = &g_params;
  return 1;
}
u32 destroy(dl::Params*) {
  g_said.emplace_back("destroy");
  return 1;
}
u32 create(void*, i32 feature, dl::Params*, void** handle) {
  g_said.push_back("create " + std::to_string(feature));
  *handle = reinterpret_cast<void*>(usize{0x77});
  return 1;
}
u32 evaluate(void*, const void* handle, const dl::Params*, const void*) {
  g_said.push_back("evaluate " + std::to_string(reinterpret_cast<usize>(handle)));
  return 1;
}
u32 release(void* handle) {
  g_said.push_back("release " + std::to_string(reinterpret_cast<usize>(handle)));
  return 1;
}
dl::Ngx g_ngx{};

ID3D12Resource* res(usize i) { return reinterpret_cast<ID3D12Resource*>(i); }

struct Calls {
  fg::DlssfgCalls before = fg::dlssfg_calls();
  Calls() {
    g_said.clear();
    g_set.clear();
    const dl::Layout& layout = dl::kLayouts[1];
    g_vtable[layout.set_u32] = reinterpret_cast<usize>(&set_u32);
    g_vtable[layout.set_f32] = reinterpret_cast<usize>(&set_f32);
    g_vtable[layout.set_d3d12] = reinterpret_cast<usize>(&set_resource);
    g_vtable[layout.set_pointer] = reinterpret_cast<usize>(&set_pointer);
    g_params.vtable = g_vtable.data();
    g_ngx.allocate = allocate;
    g_ngx.destroy = destroy;
    g_ngx.create = create;
    g_ngx.evaluate = evaluate;
    g_ngx.release = release;
    g_ngx.layout = layout;
    fg::DlssfgCalls c;
    c.log = [](int, const std::string& text) { g_said.push_back(text); };
    c.ngx = []() -> const dl::Ngx* { return &g_ngx; };
    c.unlock_loaded_providers = [] { g_said.emplace_back("unlocked"); };
    c.release = [](ID3D12Resource* t) { g_said.push_back("rel " + std::to_string(reinterpret_cast<usize>(t))); };
    c.release_object = [](void* o) { g_said.push_back("obj " + std::to_string(reinterpret_cast<usize>(o))); };
    c.log_video_memory = [](const char*) { g_said.emplace_back("memory"); };
    fg::set_dlssfg_calls(c);
    fg::detail::reset_features_for_tests();
  }
  ~Calls() {
    fg::detail::reset_features_for_tests();
    fg::set_dlssfg_calls(before);
  }
  Calls(const Calls&) = delete;
  Calls& operator=(const Calls&) = delete;
};

bool has_set(const std::string& s) {
  for (const std::string& x : g_set) {
    if (x == s) return true;
  }
  return false;
}

}  // namespace

TEST(dlssfg_feature_ngx_made_evaluated_and_let_go) {
  Calls calls;
  fg::Made made;
  made.generator = fg::Generator::Dlss;
  made.picture = fg::PictureKey{1920, 1080, 10};
  made.render = {1280, 720};
  auto* list = reinterpret_cast<ID3D12GraphicsCommandList*>(usize{0x10});
  std::optional<fg::Feature> feature = fg::make_feature(list, made);
  CK(feature.has_value());
  CK(feature->made_for == made);
  CK(std::holds_alternative<fg::NgxFeature>(feature->of));
  CK(std::get<0>(feature->of).handle == 0x77);
  CK(fg::features_made(fg::Generator::Dlss) == 1);
  CK(has_set("Width=1920") && has_set("DLSSG.BackbufferFormat=10") && has_set("DLSSG.InternalHeight=720"));
  CK(g_said.front() == "memory");
  CK(g_said[1] == "unlocked" && g_said[2] == "create 11" && g_said[3] == "unlocked" && g_said[4] == "memory");

  {
    fg::Pictures pictures;
    pictures.kept = res(1);
    pictures.generated = {res(2), res(3)};
    pictures.made_for = made.picture;
    fg::Inputs inputs;
    inputs.copies = std::make_shared<fg::InputCopies>();
    inputs.copies->depth = res(4);
    inputs.copies->vectors = res(5);
    inputs.render = {1280, 720};
    inputs.vectors_size = {1280, 720};
    fg::View view{};
    fg::Evaluation e;
    e.feature = &std::get<0>(feature->of);
    e.pictures = &pictures;
    e.inputs = &inputs;
    e.view = &view;
    e.reset = true;
    e.count = 2;
    g_set.clear();
    CK(fg::evaluate(list, e, 2) == 1);
    CK(has_set("DLSSG.OutputInterpolated=3") && has_set("DLSSG.MVecs=5") && has_set("DLSSG.Depth=4"));
    CK(has_set("DLSSG.HUDLess=0") && has_set("DLSSG.ColorBuffersHDR=1") && has_set("DLSSG.Reset=0"));
    CK(has_set("DLSSG.MultiFrameCount=2") && has_set("DLSSG.MultiFrameIndex=2"));
    CK(g_said.back() == "evaluate 119");
    g_said.clear();
  }
  // Inputs (declared last) let go first, depth then vectors; then pictures: kept, then the generated in order.
  CK(g_said.size() == 5 && g_said[0] == "rel 4" && g_said[1] == "rel 5" && g_said[2] == "rel 1" &&
     g_said[3] == "rel 2" && g_said[4] == "rel 3");
  g_said.clear();
  feature.reset();
  CK(g_said.size() == 2 && g_said[0] == "release 119" && g_said[1] == "destroy");
}

TEST(dlssfg_feature_a_context_without_its_runtime_is_not_made) {
  Calls calls;
  // fsrfg's own make, without a FidelityFX runtime (fsrfg's table saved and put back).
  const larp::gpu::fsrfg::FsrfgCalls saved = larp::gpu::fsrfg::fsrfg_calls();
  larp::gpu::fsrfg::FsrfgCalls none = saved;
  none.api = [](larp::gpu::ffx::Library) -> const larp::gpu::ffx::Api* { return nullptr; };
  larp::gpu::fsrfg::set_fsrfg_calls(none);
  fg::Made made;
  made.generator = fg::Generator::Fsr;
  made.picture = fg::PictureKey{100, 50, 28};
  made.render = {50, 25};
  made.flags = 0x2c;
  CK(!fg::make_feature(nullptr, made).has_value());
  CK(fg::features_made(fg::Generator::Fsr) == 0);
  CK(g_said.size() == 3);
  CK(g_said[1] == std::string("FSR frame generation: no FidelityFX runtime"
                              "; the title's frames are presented as they are picture=100x50 format 28 render=50x25 flags=0x2c"));
  larp::gpu::fsrfg::set_fsrfg_calls(saved);
}

TEST(dlssfg_feature_own_list_lets_go_allocator_then_list) {
  Calls calls;
  {
    fg::OwnList a;
    a.allocator = reinterpret_cast<ID3D12CommandAllocator*>(usize{8});
    a.list = reinterpret_cast<ID3D12GraphicsCommandList*>(usize{9});
    fg::OwnList b(std::move(a));
    CK(a.allocator == nullptr && b.list != nullptr && b.zones != nullptr);
  }
  CK(g_said.size() == 2 && g_said[0] == "obj 8" && g_said[1] == "obj 9");
}
