// refdiff gpu-pipeline-ahead <n>: Neo patch common/0001 (pipelines ahead; gpu/pipeline_ahead.h: budget_mib_for,
// cap_for, threads_for, keeps_for, miss_to_worker_for, tier, candidate, stands_back, grown_past, resumes, cap_in
// and scan_in) against the Rust's lines (gpu-mods-a's harness, src/gpu_pipeline_ahead.rs: neo.rs's readers and
// pipeline/make/ahead.rs's deciding parts verbatim from the patched release). Both sides run the same stand-ins: a
// case's title pipelines (0-12, " p<shaders>/<key>/<made><warmed><asked><queue state><quad>": shaders as compute
// "c<hash>" or <stage><hash> pairs), the hash LARP_SKIP_PIPELINES names (" x<i>"), the PC's memory (" r<GiB>"),
// LARP_NEO_PIPELINES_AHEAD_MB (" e-" unset or " ew<i>"), then 1-12 operations, each said with its answer; cap()
// once per case (the Rust's OnceLock, forgotten at each case) and the scan's keys (" S<most> =<keys>").
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "larp/gpu/pipeline.h"
#include "larp/gpu/pipeline_ahead.h"

using namespace larp;
using larp::gpu::pipeline::Shader;
using larp::gpu::pipeline::Shaders;
namespace make = larp::gpu::pipeline::make;
namespace ad = larp::gpu::pipeline::make::ahead::detail;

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
bool coin() { return r(2) == 0; }

std::string g_said;
void said(std::string_view s) { g_said += s; }
void say_info(std::string_view text) { g_said += std::format(" [INFO {}]", text); }

constexpr std::string_view kWords[] = {
    "",   "0",  "1",  " 2 ", "3",  "4",           "5",
    "9",  "+3", "-1", "x",   "on", "\xC2\xA0" "3\xE3\x80\x80", "\t4\n",
    "18446744073709551616",  "18446744073709551615", "600", " 960 ", "1.5", "+", "-0", "0004",
};
constexpr const char* kHashes[] = {
    "0a1b2c3d4e5f6071", "1111111111111111", "c0a7fe77b1862e10", "ffffffffffffffff", "0000000000000001",
    "7e57ab1e00000000",
};
constexpr std::string_view kStages[] = {"vertex", "pixel", "hull", "domain", "geometry", "mesh", "pixel", "amplification"};
constexpr u32 kNumHashes = 6;
constexpr u32 kNumStages = 8;
constexpr u32 kNumWords = sizeof kWords / sizeof kWords[0];

// The parent module's Pending, with only what ahead.rs reads.
struct FakePending {
  Shaders shaders;
  std::shared_ptr<FakePending> base;
  std::atomic<bool> warmed{false};
  std::atomic<u64> asked{make::kNotAsked};
  std::atomic<u8> queue_state{make::kNotQueued};
  int made = 0;  // 0 not made, 1 made as one that cannot be made, 2 made
  std::string key_;
  [[nodiscard]] bool computes() const { return shaders.size() == 1 && shaders[0]->stage == "compute"; }
  [[nodiscard]] const std::string& key() const { return key_; }
};

std::unordered_map<std::string, std::shared_ptr<FakePending>> g_all;
std::optional<std::string> g_skip;
std::optional<u64> g_ram;
std::optional<std::string> g_env_mb;
std::optional<std::pair<u64, u64>> g_cap;  // cap()'s OnceLock, per case

std::pair<std::string, std::optional<std::string>> word() {
  if (r(6) == 0) return {"-", std::nullopt};
  const u32 i = r(kNumWords);
  return {std::format("w{}", i), std::string(kWords[i])};
}

std::optional<u64> ram() {
  switch (r(5)) {
    case 0: return std::nullopt;
    case 1: return u64{r(20)};
    case 2: return u64{r(300)};
    case 3: {
      constexpr u64 kSold[] = {15, 16, 17, 31, 63, 79, 127};
      return kSold[r(7)];
    }
    default: return u64{r(1u << 20)};
  }
}

std::string tag(std::optional<u64> v) { return v ? std::to_string(*v) : std::string("-"); }
int b(bool v) { return v ? 1 : 0; }

void pendings() {
  g_all.clear();
  const u32 n = r(13);
  for (u32 i = 0; i < n; ++i) {
    auto p = std::make_shared<FakePending>();
    std::string text = " p";
    if (r(6) == 0) {
      const u32 h = r(kNumHashes);
      text += std::format("c{}", h);
      p->shaders.push_back(std::make_shared<Shader>("compute", kHashes[h], std::vector<u8>{}));
    } else {
      const u32 count = r(4);
      for (u32 k = 0; k < count; ++k) {
        const u32 s = r(kNumStages);
        const u32 h = r(kNumHashes);
        text += std::format("{}{}", s, h);
        p->shaders.push_back(std::make_shared<Shader>(kStages[s], kHashes[h], std::vector<u8>{}));
      }
    }
    p->key_ = std::format("{:05x}{}", r(1u << 20), i);
    const u32 made = r(3);
    const bool warmed = r(4) != 0;
    const u64 asked = r(4) == 0 ? u64{r(100)} : make::kNotAsked;
    const u8 queue_state = r(3) == 0 ? static_cast<u8>(r(4)) : u8{0};
    const bool base = r(8) == 0;
    text += std::format("/{}/{}{}{}{}{}", p->key_, made, b(warmed), b(asked != make::kNotAsked), queue_state, b(base));
    said(text);
    p->made = static_cast<int>(made);
    p->warmed.store(warmed);
    p->asked.store(asked);
    p->queue_state.store(queue_state);
    if (base) p->base = std::make_shared<FakePending>();
    g_all.emplace(p->key_, p);
  }
}

void one_case() {
  g_cap.reset();
  g_env_mb.reset();
  pendings();
  g_skip.reset();
  if (r(4) == 0) {
    const u32 h = r(kNumHashes);
    said(std::format(" x{}", h));
    g_skip = kHashes[h];
  }
  g_ram = ram();
  said(" r" + tag(g_ram));
  {
    auto [t, value] = word();
    said(" e" + t);
    g_env_mb = value;
  }
  const u32 ops = 1 + r(12);
  for (u32 o = 0; o < ops; ++o) {
    switch (r(12)) {
      case 0: {
        const auto rm = ram();
        std::optional<u64> a;
        if (r(3) == 0) a = u64{r(5000)};
        said(std::format(" b{}/{}={}", tag(rm), tag(a), ad::budget_mib_for(rm, a)));
        break;
      }
      case 1: {
        u64 mib = 0;
        switch (r(3)) {
          case 0: mib = r(5000); break;
          case 1: mib = u64{1} << 20; break;
          default: {
            constexpr u64 kMibs[] = {0, 625, 960, 3008, 4096};
            mib = kMibs[r(5)];
          }
        }
        said(std::format(" c{}={}", mib, ad::cap_for(mib)));
        break;
      }
      case 2: {
        auto [t, v] = word();
        said(std::format(" t{}={}", t, ad::threads_for(v ? std::optional<std::string_view>(*v) : std::nullopt)));
        break;
      }
      case 3: {
        const bool x = coin();
        const bool y = coin();
        const bool z = coin();
        said(std::format(" k{}{}{}={}", b(x), b(y), b(z), b(ad::keeps_for(x, y, z))));
        break;
      }
      case 4: {
        const bool x = coin();
        const bool y = coin();
        const bool z = coin();
        const u64 busy = r(12);
        const u64 workers = r(12);
        said(std::format(" m{}{}{}{}/{}={}", b(x), b(y), b(z), busy, workers,
                         b(ad::miss_to_worker_for(x, y, z, busy, workers))));
        break;
      }
      case 5: {
        const bool x = coin();
        const bool y = coin();
        said(std::format(" y{}{}={}", b(x), b(y), ad::tier(x, y)));
        break;
      }
      case 6: {
        bool v[6];
        for (bool& x : v) x = r(3) != 0;
        const bool c = ad::candidate(v[0], v[1], v[2], v[3], v[4], v[5]);
        std::string s;
        for (const bool x : v) s += std::to_string(b(x));
        said(std::format(" d{}={}", s, b(c)));
        break;
      }
      case 7: {
        const bool h = coin();
        const u64 w = coin() ? 0 : u64{r(4)};
        const u64 q = coin() ? 0 : u64{r(4000)};
        said(std::format(" s{}{}/{}={}", b(h), w, q, b(ad::stands_back(h, w, q))));
        break;
      }
      case 8: {
        const auto mib = [](u64 v) { return v << 20; };
        u64 at = 0;
        if (r(5) != 0) {
          at = mib(r(10000));
          at += r(1u << 20);
        }
        std::optional<u64> now;
        switch (r(4)) {
          case 0: break;
          case 1: {
            const u64 less = mib(r(3000));
            now = at > less ? at - less : 0;
            break;
          }
          default: {
            u64 v = at + mib(r(3000));
            v += r(1u << 20);
            now = v;
          }
        }
        const u64 budget = r(2500);
        said(std::format(" g{}/{}/{}={}", at, tag(now), budget, b(ad::grown_past(at, now, budget))));
        break;
      }
      case 9: {
        const u64 base = make::kDrawnLowCommitHeadroomBytes + ad::kResumeMargin;
        u64 h = 0;
        switch (r(3)) {
          case 0: h = base - r(3); break;
          case 1: h = base + r(3); break;
          default: h = u64{r(0xffff'ffffu)} * 4;
        }
        said(std::format(" h{}={}", h, b(ad::resumes(h))));
        break;
      }
      case 10: {
        if (!g_cap)
          g_cap = ad::cap_in(g_ram, g_env_mb ? std::optional<std::string_view>(*g_env_mb) : std::nullopt,
                             [](std::string_view t) { say_info(t); });
        said(std::format(" C={}/{}", g_cap->first, g_cap->second));
        break;
      }
      default: {
        u64 most = 0;
        switch (r(3)) {
          case 0: most = r(4); break;
          case 1: most = r(20); break;
          default: most = ~u64{0};
        }
        said(" S" + std::to_string(most));
        const auto found = ad::scan_in(
            g_all, most, [](const FakePending& p) { return p.made; },
            [](const Shaders& shaders) {
              return g_skip && std::ranges::any_of(shaders, [](const auto& s) { return s->hash == *g_skip; });
            },
            [](std::string_view t) { say_info(t); });
        std::string keys;
        for (const auto& p : found) keys += (keys.empty() ? "" : ",") + p->key();
        said(" =" + keys);
      }
    }
  }
}

}  // namespace

int gpu_pipeline_ahead_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-pipeline-ahead") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  g_mix = Mix{0x0001'a4ead};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  g_all.clear();
  return 0;
}
