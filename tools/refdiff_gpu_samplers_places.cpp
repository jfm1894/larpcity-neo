// refdiff gpu-samplers-places <n>: Neo's upstream/0102 (pipeline_samplers_win.cpp's detail::kGeneration, places_in
// and encode) against the Rust's lines (gpu-mods-a's harness, src/gpu_samplers_places.rs: samplers.rs's TITLE,
// GENERATION, places_in and encode verbatim from the patched release; a StaticSampler is its words). A case: this
// run's number, the samplers made (kTitle, a part of it as when prime was refused one, kTitle and 1-3 others, or
// none: " m<count>"), then 1-5 operations: places_in on 0-6 samplers (kTitle's, made ones, or one of kTitle's with a
// word changed), said " p<hex> r<runs asked> u<unlisted, by first.last word> m<made>", or encode on 0-4 places
// (" e<hex>").
#include <cstdio>
#include <cstdlib>
#include <format>
#include <string>
#include <vector>

#include "larp/gpu/pipeline_parts.h"

using namespace larp;
namespace sm = larp::gpu::pipeline::samplers;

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

std::string hex(const std::vector<u8>& b) {
  std::string out;
  for (const u8 x : b) out += std::format("{:02x}", x);
  return out;
}

sm::Words other(Mix& m) {
  sm::Words w = sm::kTitle[m.below(25)];
  const u32 f = m.below(10);
  w[f] = static_cast<u32>(m.next());
  return w;
}

sm::Words sampler(Mix& m, const std::vector<sm::Words>& made) {
  switch (m.below(4)) {
    case 0:
    case 1: return sm::kTitle[m.below(25)];
    case 2: return made.empty() ? sm::kTitle[0] : made[m.below(static_cast<u32>(made.size()))];
    default: return other(m);
  }
}

std::string one_case(Mix& m) {
  std::string s;
  const u64 lo = m.next();
  const u64 hi = m.next();
  const sm::detail::RunNumber run_id{lo, hi};
  std::vector<sm::Words> made;
  switch (m.below(4)) {
    case 0: made.assign(sm::kTitle.begin(), sm::kTitle.end()); break;
    case 1: {
      const u32 n = m.below(26);
      made.assign(sm::kTitle.begin(), sm::kTitle.begin() + n);
      break;
    }
    case 2: {
      made.assign(sm::kTitle.begin(), sm::kTitle.end());
      const u32 n = 1 + m.below(3);
      for (u32 i = 0; i < n; ++i) made.push_back(other(m));
      break;
    }
    default: break;
  }
  s += std::format(" m{}", made.size());
  u32 runs = 0;
  const u32 ops = 1 + m.below(5);
  for (u32 k = 0; k < ops; ++k) {
    if (m.below(5) == 4) {
      const u32 len = m.below(5);
      std::vector<sm::detail::Place> places;
      for (u32 i = 0; i < len; ++i) {
        const u32 place = m.below(40);
        sm::detail::Place p{place, std::nullopt};
        if (m.below(2) == 0) p.run = sm::detail::RunNumber{run_id[0] ^ i, run_id[1]};
        places.push_back(p);
      }
      s += " e" + hex(sm::detail::encode(places));
      continue;
    }
    const u32 len = m.below(7);
    std::vector<sm::Words> samplers;
    for (u32 i = 0; i < len; ++i) samplers.push_back(sampler(m, made));
    std::string unlisted;
    const std::vector<u8> name = sm::detail::places_in(
        made, samplers,
        [&] {
          ++runs;
          return run_id;
        },
        [&](const sm::Words& w) {
          if (!unlisted.empty()) unlisted += ",";
          unlisted += std::format("{:x}.{:x}", w[0], w[9]);
        });
    s += std::format(" p{} r{} u{} m{}", hex(name), runs, unlisted, made.size());
  }
  return s;
}

}  // namespace

int gpu_samplers_places_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-samplers-places") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  Mix m{0x0102'5a17};
  for (u64 c = 0; c < n; ++c) std::printf("%llu:%s\n", static_cast<unsigned long long>(c), one_case(m).c_str());
  return 0;
}
