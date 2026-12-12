// refdiff gpu-neo-blobs <n>: Neo patch common/0005 (gpu/neo_blobs.h) with neo.rs's switch readers against the Rust's
// lines (gpu-mods-a's harness, src/gpu_neo_blobs.rs: neo.rs's readers and neo/blobs.rs verbatim from the patched
// release). Both sides run the same stand-ins: the environment (LARP_NEO_BLOB_WRITER, LARP_NEO_BLOB_FLUSH_S, set per
// case and said " e<tag>"), the switch, the end and this thread's priority forgotten at each case, the log
// (" [LEVEL message fields]") and SetThreadPriority (" prio0" normal, " prio-1" below normal). A case: 1-10 operations
// of wants_normal, writer_pace (two in six), flush_s on a word, end_wait and ended, on queues about both marks.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <map>
#include <optional>
#include <string>
#include <string_view>

#include "larp/gpu/neo.h"
#include "larp/gpu/neo_blobs.h"

using namespace larp;
namespace neo = larp::gpu::neo;
namespace blobs = larp::gpu::neo::blobs;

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

Mix g_mix{0};
u32 r(u32 n) { return g_mix.below(n); }

std::string g_said;
std::map<std::string, std::string, std::less<>> g_env;

constexpr std::string_view kWords[] = {
    "",   "0",  "1",     " 1 ",  "on",  "OFF ", "off", "2",
    "soon", " 30 ", "+45", "-1", "99999", "600", "601", "18446744073709551616",
    "\xC2\xA0" "7\xE3\x80\x80", "\t120\n", "1.5", "0x10",
};
constexpr u32 kWordCount = sizeof kWords / sizeof kWords[0];

std::optional<std::string> fake_var(std::string_view name) {
  const auto it = g_env.find(name);
  if (it == g_env.end()) return std::nullopt;
  return it->second;
}
void fake_say(Level level, std::string_view, std::string_view text) {
  g_said += std::format(" [{} {}]", level == Level::Warn ? "WARN" : "INFO", text);
}
void fake_priority(bool normal) { g_said += normal ? " prio0" : " prio-1"; }

std::pair<std::string, std::optional<std::string>> word() {
  if (r(8) == 0) return {"-", std::nullopt};
  const u32 i = r(kWordCount);
  return {std::format("w{}", i), std::string(kWords[i])};
}

u64 queue() {
  switch (r(4)) {
    case 0: return r(70);
    case 1: return 1000 + u64{r(60)};
    case 2: return r(3000);
    default: return 60 + u64{r(10)};
  }
}

void one_case() {
  blobs::detail::reset();
  g_env.clear();
  {
    std::pair<std::string, std::optional<std::string>> t;
    switch (r(4)) {
      case 0: t = {"-", std::nullopt}; break;
      case 1: t = {"0", "0"}; break;
      case 2: t = {"off", "off"}; break;
      default: t = word();
    }
    g_said += " e" + t.first;
    if (t.second) g_env.emplace("LARP_NEO_BLOB_WRITER", *t.second);
  }
  {
    std::pair<std::string, std::optional<std::string>> t;
    switch (r(3)) {
      case 0: t = {"-", std::nullopt}; break;
      case 1: {
        const u32 s = r(1000);
        t = {std::format("n{}", s), std::format(" {} ", s)};
        break;
      }
      default: t = word();
    }
    g_said += " e" + t.first;
    if (t.second) g_env.emplace("LARP_NEO_BLOB_FLUSH_S", *t.second);
  }
  const u32 ops = 1 + r(10);
  for (u32 k = 0; k < ops; ++k) {
    switch (r(6)) {
      case 0: {
        const u64 q = queue();
        const bool raised = r(2) == 0;
        const bool ending = r(4) == 0;
        g_said += std::format(" wn{}", blobs::wants_normal(q, raised, ending) ? 1 : 0);
        break;
      }
      case 1:
      case 2: {
        const u64 q = queue();
        g_said += std::format(" wp{}", q);
        blobs::writer_pace(q);
        break;
      }
      case 3: {
        const auto w = word().second;
        g_said += std::format(" fs{}", blobs::flush_s(w ? std::optional<std::string_view>(*w) : std::nullopt));
        break;
      }
      case 4: {
        const u64 q = r(3) == 0 ? 0 : queue();
        g_said += std::format(" ew{}", q);
        const u64 d = blobs::end_wait(q);
        g_said += std::format(" ={}", d);
        break;
      }
      default: {
        const u64 left = r(3) == 0 ? 0 : queue();
        const u64 ms = r(200'000);
        g_said += std::format(" ed{}/{}", left, ms);
        blobs::ended(left, std::chrono::milliseconds(ms));
      }
    }
  }
}

}  // namespace

int gpu_neo_blobs_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-neo-blobs") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  const neo::NeoCalls saved = neo::neo_calls();
  const blobs::BlobsCalls saved_blobs = blobs::blobs_calls();
  neo::set_neo_calls(neo::NeoCalls{&fake_var, &fake_say});
  blobs::set_blobs_calls(blobs::BlobsCalls{&fake_priority});
  g_mix = Mix{0x0005'b10b};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  neo::set_neo_calls(saved);
  blobs::set_blobs_calls(saved_blobs);
  blobs::detail::reset();
  return 0;
}
