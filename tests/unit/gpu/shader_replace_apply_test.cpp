// shader_replace.rs's use of the folder (gpu/shader_replace.h, gpu-mods-d-3): apply, untranslated, heap_structures
// and counts on a stand-in folder (set_files_for_tests; the calls table, the view heap limit and the folder are put
// back), and install()'s wiring (the hook tables are saved and put back). The refdiff mode gpu-shader-replace-apply
// runs these against the Rust's lines.
#include "larp/gpu/shader_replace.h"

#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/descriptor.h"

using namespace larp;
namespace sr = larp::gpu::shader_replace;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_lines;

void log_of(bool warn, std::string_view text) { g_lines.push_back((warn ? "W:" : "I:") + std::string(text)); }
std::optional<std::string> no_env(std::string_view) { return std::nullopt; }
std::pair<std::optional<u32>, bool> no_host() { return {std::nullopt, false}; }

sr::Files one_file(bool heap, bool with_interface) {
  sr::File f;
  f.path = "C:\\sr\\0123456789abcdef.compute.dxil";
  f.bytes = {1, 2, 3, 4};
  f.heap = heap;
  if (with_interface) f.interface = sr::Interface{};
  sr::Files files;
  files.emplace(std::pair{u64{0x0123456789abcdef}, sr::kStages[2].name}, std::move(f));
  return files;
}

}  // namespace

TEST(gpu_shader_replace_apply) {
  const sr::ReplaceCalls saved = sr::replace_calls();
  const u32 limit = gpu::descriptor::view_heap_limit();
  sr::ReplaceCalls c = saved;
  c.log = &log_of;
  c.env = &no_env;
  c.nvidia_shadow_info = &no_host;
  sr::set_replace_calls(c);
  gpu::descriptor::set_view_heap_limit(0);
  sr::detail::forget_heap_for_tests();
  sr::detail::set_files_for_tests(one_file(true, false));
  const auto before = sr::counts();

  gpu::HostShader host;
  host.half_accesses = 7;
  host.lds_meetings = {1, 2};
  const std::string* path = sr::apply("0123456789abcdef", "compute", host);
  CK(path != nullptr && *path == "C:\\sr\\0123456789abcdef.compute.dxil");
  CK(host.dxil == std::vector<u8>{1, 2, 3, 4} && host.half_accesses == 0 && host.lds_meetings[1] == 0);
  CK(sr::heap_structures("0123456789abcdef") && !sr::heap_structures("fedcba9876543210"));
  CK(sr::apply("fedcba9876543210", "compute", host) == nullptr);
  CK(!g_lines.empty() && g_lines.back().starts_with("I:shader replaced hash=0123456789abcdef stage=compute"));
  sr::untranslated("0123456789abcdef", "compute");
  CK(!sr::without_translation("0123456789abcdef", "compute", shader::NativeProgram{}).has_value());
  const auto after = sr::counts();
  CK(after[0] == before[0] + 1 && after[1] == before[1] && after[2] == before[2] + 1);

  // The 2M-slot heap takes the wide variant only: there is none.
  gpu::descriptor::set_view_heap_limit((u32{1} << 21) - 1);
  CK(sr::apply("0123456789abcdef", "compute", host) == nullptr);
  CK(sr::file("0123456789abcdef", "compute") == nullptr);

  sr::detail::forget_heap_for_tests();
  sr::detail::forget_folder_for_tests();
  gpu::descriptor::set_view_heap_limit(limit);
  sr::set_replace_calls(saved);
  g_lines.clear();
}

TEST(gpu_shader_replace_install) {
  const gpu::pipeline::PipelineHooks pipeline_saved = gpu::pipeline::pipeline_hooks();
  const gpu::descriptor::host::HostHooks host_saved = gpu::descriptor::host::host_hooks();
  sr::install();
  const gpu::pipeline::PipelineHooks& p = gpu::pipeline::pipeline_hooks();
  CK(p.replace_apply != nullptr && p.replace_untranslated == &sr::untranslated);
  CK(p.replace_without_translation == &sr::without_translation && p.replace_heap_structures == &sr::heap_structures);
  CK(p.replace_identity == &sr::identity);
  CK(gpu::descriptor::host::host_hooks().shader_replace_missing_wide_variants == &sr::missing_wide_variants);
  // The entries that are not shader_replace's are as they were.
  CK(p.host_device == pipeline_saved.host_device && p.halves_translated == pipeline_saved.halves_translated);
  gpu::pipeline::set_pipeline_hooks(pipeline_saved);
  gpu::descriptor::host::set_host_hooks(host_saved);
}
