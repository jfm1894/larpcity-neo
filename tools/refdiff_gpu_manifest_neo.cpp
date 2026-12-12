// refdiff gpu-manifest-neo <n>: Neo patch common/0006 (pipeline_manifest_win.cpp's Neo runtime-only names) with
// manifest.rs's affects_blobs against the Rust's lines (gpu-mods-a's harness, src/gpu_manifest_neo.rs:
// RUNTIME_ONLY, RUNTIME_ONLY_PREFIXES, affects_blobs and manifest/neo_runtime.rs verbatim from the patched
// release). A case: 1-6 keys, each a name or prefix of either list (or one near them, or a plain word) with a
// tail, some letters in lower case one time in three, one byte gone one time in nine; said as " <len>:<0|1>".
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

#include "larp/gpu/pipeline_parts.h"

using namespace larp;

namespace {

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

constexpr std::string_view kPieces[] = {
    "LARP_PRELOAD", "LARP_KEEP_GRAPHICS_PIPELINES", "LARP_KEEP_DRAWN_PIPELINES", "LARP_KEEP_WORLD_LOAD",
    "LARP_QUAD_PREWARM", "LARP_QUAD_VARIANT_WAIT", "LARP_PIPELINE_WAIT_MS", "LARP_PIPELINE_HOLD_PRIORITY",
    "LARP_PIPELINE_BLOBS_MEMORY_MB", "LARP_WORKER_STACK_MB", "LARP_LOG", "LARP_CARD_TIMES", "LARP_TRACY_FINE",
    "LARP_TRACY_WAIT", "LARP_WARM_MANIFEST", "LARP_PRELOAD_", "LARP_LOG_", "LARP_DATA_DIR", "LARP_FRAME_RATE",
    "LARP_CONTROLS", "LARP_PROMPTS", "LARP_HAPTICS_GAIN_DB", "LARP_PERF_OVERLAY", "LARP_NO_ADVISOR",
    "LARP_DISPLAY_MODE", "LARP_STRETCH", "LARP_TRAINER", "LARP_MINIDUMP", "LARP_RESIDENCY_PRIORITY",
    "LARP_ASYNC_PIPELINES", "LARP_DS_", "LARP_PANEL_", "LARP_NEO_", "LARP_DS", "LARP_DSX", "LARP_PANEL",
    "LARP_NEO", "LARP_", "VKD3D_", "VKD3D_CONFIG", "LARP_HDR", "LARP_SHADER_OPT", "LARP_GRAPHICS_MODE",
    "DXVK_HUD", "PATH", "", "LARP", "VKD3D",
};
constexpr std::string_view kTails[] = {"", "", "", "X", "_", "TRIGGERS", "CARD_RESERVE", "_MS", "1", "\xC3\x9F", " "};
constexpr u32 kPieceCount = sizeof kPieces / sizeof kPieces[0];
constexpr u32 kTailCount = sizeof kTails / sizeof kTails[0];

// A UTF-8 character's first byte (Rust's is_char_boundary at that byte).
bool boundary(const std::string& s, usize at) {
  return at >= s.size() || (static_cast<u8>(s[at]) & 0xC0) != 0x80;
}

std::string key(Mix& m) {
  std::string k(kPieces[m.below(kPieceCount)]);
  k += kTails[m.below(kTailCount)];
  if (m.below(3) == 0) {
    // Some letters in lower case: one draw a character (a UTF-8 sequence is one).
    std::string out;
    for (usize i = 0; i < k.size();) {
      const u8 c = static_cast<u8>(k[i]);
      const usize len = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
      const bool lower = m.below(2) == 0;
      for (usize j = 0; j < len; ++j) {
        char ch = k[i + j];
        if (lower && len == 1 && ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + 32);
        out += ch;
      }
      i += len;
    }
    k = out;
  }
  if (m.below(9) == 0 && !k.empty()) {
    const usize at = m.below(static_cast<u32>(k.size()));
    if (boundary(k, at) && boundary(k, at + 1)) k.erase(at, 1);
  }
  return k;
}

}  // namespace

int gpu_manifest_neo_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-manifest-neo") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  Mix m{0x0006'0e00};
  for (u64 c = 0; c < n; ++c) {
    std::string s;
    const u32 keys = 1 + m.below(6);
    for (u32 i = 0; i < keys; ++i) {
      const std::string k = key(m);
      s += " " + std::to_string(k.size()) + ":" +
           (larp::gpu::pipeline::manifest::detail::affects_blobs(k) ? "1" : "0");
    }
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), s.c_str());
  }
  return 0;
}
