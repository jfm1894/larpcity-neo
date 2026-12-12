// shader_replace.rs's declarations' side (gpu/shader_replace.h, gpu-mods-d-1): hash and name keys, the `.views` and
// `.interface` files (on a stand-in read_text; the table is put back), the views added to an interface, the texts,
// FNV-1 and the off values. The refdiff mode gpu-shader-replace runs these against the Rust's lines.
#include "larp/gpu/shader_replace.h"

#include <string>
#include <vector>

#include "check.h"

using namespace larp;
namespace sr = larp::gpu::shader_replace;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::string g_text;

std::expected<std::string, std::string> text_of(std::string_view) { return g_text; }

}  // namespace

TEST(gpu_shader_replace_keys) {
  CK(sr::parse_hash("00000000000000ff") == u64{0xff});
  CK(!sr::parse_hash("00000000000000FF") && !sr::parse_hash("0000000000000ff"));
  const auto k = sr::key("0123456789abcdef.pixel.dxil", ".dxil");
  CK(k && k->hash == "0123456789abcdef" && k->stage == "pixel" && k->kind == shader::ShaderKind::Pixel);
  CK(!sr::key("0123456789abcdef.geometry.dxil", ".dxil") && !sr::key("0123456789abcdef.pixel.dxil", ".views"));
  CK(sr::off_value(" OFF ") && sr::off_value("none") && !sr::off_value("offf"));
  CK(sr::is_hlsl("a.HLSL") && !sr::is_hlsl(".hlsl") && !sr::is_hlsl("a.dxil"));
  CK(sr::fnv1({}) == 0xcbf2'9ce4'8422'2325ull);
  CK(sr::binding_text({4, 1, 248, 248, true}) == "ray-tracing structure t248 space1");
  CK(sr::binding_text({8, 0, 2, 5, false}) == "structured UAV u2..5 space0");
}

TEST(gpu_shader_replace_files) {
  const sr::ReplaceCalls saved = sr::replace_calls();
  sr::ReplaceCalls c;
  c.read_text = &text_of;
  sr::set_replace_calls(c);
  g_text = "# views\n1 3 16 positions\r\nheap\n0 2 8\n";
  const auto v = sr::views("x");
  CK(v && v->heap && v->views.size() == 2 && v->views[0] == sr::View{1, 3, 16, true});
  CK(sr::views_text(v->views) == "t249=3/16+positions(u249,u254) t248=2/8");
  g_text = "1 3 12\n";
  CK(!sr::views("x") && sr::views("x").error().starts_with("line 1: dword 12"));
  g_text = "user 4 group-base\nstrides\nsampler 0 0x1 ff 0 0x0x2 compare\n";
  const auto f = sr::read_interface("x");
  CK(f && f->group_base == u32{4} && f->strides && f->samplers.size() == 1 && f->samplers[0].first[3] == 2 &&
     f->samplers[0].second);
  sr::set_replace_calls(saved);
  CK(sr::replace_calls().read_text == saved.read_text);
}

TEST(gpu_shader_replace_with_views) {
  gpu::HostShader h;
  h.user_data.push_back({3, 1, shader::RootType::Table, 0});
  const std::vector<sr::View> views{{0, 2, 8, true}};
  const auto w = sr::with_views(h, views);
  CK(w && w->user_data.size() == 2 && w->user_data[1].index == 4 && w->root_srvs == std::vector<u8>{248} &&
     w->root_uavs == (std::vector<u8>{248, 254, 252}));
  CK(sr::declared(*w, {4, 1, 248, 248, true}, 248) && !sr::declared(*w, {4, 1, 248, 248, false}, 248));
  const std::vector<sr::View> other{{0, 3, 8, false}};
  CK(!sr::with_views(*w, other));
}

namespace {

// gpu-mods-d-2: a folder of one file on stand-ins.
std::vector<std::string> g_lines;
std::expected<std::vector<std::string>, std::string> one_name(std::string_view dir) {
  if (dir != "C:\\r") return std::unexpected(std::string("missing"));
  return std::vector<std::string>{"0123456789abcdef.pixel.dxil", "notes.hlsl"};
}
bool dir_is(std::string_view p) { return p == "C:\\r"; }
bool file_is(std::string_view p) { return p.starts_with("C:\\r\\") && p.find("heap-") == std::string_view::npos; }
std::expected<std::vector<u8>, sr::ReplaceCalls::ReadError> no_bytes(std::string_view) {
  return std::unexpected(sr::ReplaceCalls::ReadError{"PermissionDenied", "denied"});
}
std::optional<std::string> env_off(std::string_view) { return std::string(" Off "); }
void keep_line(bool, std::string_view text) { g_lines.emplace_back(text); }

}  // namespace

TEST(gpu_shader_replace_paths) {
  namespace wp = sr::wpath;
  CK(wp::join("C:", "x") == "C:x" && wp::join("C:\\a\\", "x") == "C:\\a\\x");
  CK(wp::join("\\\\?\\C:\\a", "..\\b") == "\\\\?\\C:\\b");
  CK(wp::parent("C:\\a\\b\\") == std::optional<std::string_view>("C:\\a"));
  CK(!wp::parent("C:\\"));
  CK(wp::parent("\\\\server\\share\\x") == std::optional<std::string_view>("\\\\server\\share\\"));
  CK(wp::file_name("\\\\server\\share") == std::nullopt);
  CK(wp::extension("a\\b.tar.gz") == std::optional<std::string_view>("gz"));
  CK(wp::same("C:/a//b/.", "c:\\a\\b") && !wp::same("C:\\a", "C:a"));
  CK(sr::candidates("C:\\x\\Target\\release") ==
     std::vector<std::string>{"C:\\x\\Target\\release\\shader-replace", "C:\\x\\Target\\shader-replace",
                              "C:\\x\\shader-replace"});
}

TEST(gpu_shader_replace_folder_read) {
  const sr::ReplaceCalls saved = sr::replace_calls();
  sr::ReplaceCalls c = saved;
  c.read_dir = &one_name;
  c.is_dir = &dir_is;
  c.is_file = &file_is;
  c.read = &no_bytes;
  c.log = &keep_line;
  sr::set_replace_calls(c);
  g_lines.clear();
  const u64 before = sr::refused_count();
  const auto got = sr::read("C:\\r");
  CK(got && got->empty() && sr::refused_count() == before + 2 && g_lines.size() == 4);
  CK(g_lines[0] ==
     "shader replacement refused: unreadable: denied; the translation is used file=C:\\r\\0123456789abcdef.pixel.dxil");
  CK(g_lines[3].starts_with("shader replacements: no usable replacement: the folder holds 1 HLSL sources"));
  CK(!sr::read("C:\\q") && sr::read("C:\\q").error() == "the replacement shaders' folder C:\\q cannot be read: missing");
  // Switched off: nothing read, and what identifies the run changes with it.
  sr::detail::forget_folder_for_tests();
  const auto unopened = sr::identity();
  c.env = &env_off;
  sr::set_replace_calls(c);
  CK(sr::open().has_value() && sr::files().empty() && sr::missing_wide_variants() == 0);
  CK(sr::identity() != unopened);
  sr::detail::forget_folder_for_tests();
  sr::set_replace_calls(saved);
}
