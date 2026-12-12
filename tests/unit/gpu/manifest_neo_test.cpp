// Neo patch common/0006 in the warm manifest's identity (pipeline_manifest_win.cpp): the Rust's own tests of
// pipeline/manifest/neo_runtime.rs. The refdiff mode gpu-manifest-neo runs affects_blobs against the Rust's lines.
#include "check.h"
#include "larp/gpu/pipeline_parts.h"

namespace mf = larp::gpu::pipeline::manifest;

TEST(gpu_manifest_neo_menu_and_launcher_variables_leave_the_identity_alone) {
  for (const char* key : {"LARP_DISPLAY_MODE", "LARP_FRAME_RATE", "LARP_DATA_DIR", "LARP_DS_TRIGGERS", "LARP_PANEL_CORNER",
                          "LARP_NEO_PIPELINES_AHEAD", "LARP_ASYNC_PIPELINES", "larp_perf_overlay"})
    CHECK(!mf::detail::affects_blobs(key));
}

TEST(gpu_manifest_neo_variables_that_may_change_a_description_still_count) {
  for (const char* key : {"LARP_GRAPHICS_MODE", "LARP_HDR", "LARP_SHADER_OPT", "VKD3D_CONFIG", "LARP_DSX"})
    CHECK(mf::detail::affects_blobs(key));
}
