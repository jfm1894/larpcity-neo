// refdiff gpu-formatviews <n>: formatviews.rs (gpu/formatviews.h, gpu-mods-a-6) against the Rust's lines
// (gpu-mods-a's harness, src/gpu_formatviews.rs: CASTS, casting, pair, casts_for, N, COUNT, add, sub verbatim, with
// resource.rs's pc_format verbatim against formats::pc_format here). Both sides run the same stand-ins, each saying
// what it is asked and drawing its answer from the case's stream at the ask: host::host() " h" (none one time in
// four), Host::format_casting " fc" (relaxed one time in two, with ID3D12Device10 two times in three, the device
// there when both), the info line " I" with its fields (said once over the run, the first time a host answers).
// A case: 1-4 operations of pair " |P", casts_for " |C" (formats from the pair's, pc_format's maps and targets, 0 or
// any below 130; flags 0-7, samples 0-2, a title list of 0-4 formats, the texture's own one time in four), casting
// " |K", add " |A" and sub " |S" on one of the twelve counts; at the case's end the counts " N" (they live over the
// whole run, as the Rust's statics). Never two draws in one expression.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/formatviews.h"

using namespace larp;
namespace fv = larp::gpu::formatviews;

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
template <class... T>
void say(std::format_string<T...> f, T&&... args) {
  g_said += std::format(f, std::forward<T>(args)...);
}

constexpr std::array<fv::N, 12> kNs{fv::N::Made,        fv::N::Alive,  fv::N::AliveBytes, fv::N::AliveViewed,
                                    fv::N::NoCap,       fv::N::Failed, fv::N::Views,      fv::N::LeftShape,
                                    fv::N::LeftNotCastable, fv::N::Copies, fv::N::OtherFamily, fv::N::TitleLists};

fv::FormatviewsCalls stand_ins() {
  fv::FormatviewsCalls c;
  c.host_casting = []() -> std::optional<fv::HostCasting> {
    say(" h");
    if (r(4) == 0) return std::nullopt;
    say(" fc");
    const bool relaxed = r(2) == 0;
    const bool device10 = r(3) != 0;
    fv::HostCasting h;
    h.device = relaxed && device10 ? reinterpret_cast<ID3D12Device10*>(usize{0x1000}) : nullptr;
    h.relaxed = relaxed;
    h.device10 = device10;
    return h;
  };
  c.said = [](bool relaxed, bool device10) { say(" I relaxed_format_casting={} device10={}", relaxed, device10); };
  return c;
}

u32 format() {
  constexpr std::array<u32, 9> kSome{42, 67, 118, 119, 120, 45, 46, 47, 0};
  const u32 k = r(16);
  if (k < 9) return kSome[k];
  return r(130);
}

std::string joined(const std::vector<u32>& v) {
  std::string s;
  for (usize i = 0; i < v.size(); ++i) s += (i == 0 ? "" : ",") + std::to_string(v[i]);
  return s;
}

void one_case() {
  const u32 ops = 1 + r(4);
  for (u32 o = 0; o < ops; ++o) {
    const u32 op = r(8);
    if (op == 0) {
      const u32 w = format();
      const u32 v = format();
      const bool p = fv::pair(w, v);
      say(" |P{}.{}={}", w, v, p ? 1 : 0);
    } else if (op <= 3) {
      const u32 f = format();
      const u32 flags = r(8);
      const u32 samples = r(3);
      const u32 n = r(5);
      std::vector<u32> title;
      for (u32 i = 0; i < n; ++i) {
        const u32 k = r(4);
        if (k == 0) {
          title.push_back(f);
        } else {
          title.push_back(format());
        }
      }
      const std::vector<u32> casts = fv::casts_for(f, flags, samples, title);
      say(" |C{}.{}.{}.[{}]=[{}]", f, flags, samples, joined(title), joined(casts));
    } else if (op == 4) {
      say(" |K");
      const bool some = fv::casting() != nullptr;
      say(" ={}", some ? 1 : 0);
    } else {
      const u32 i = r(12);
      const u64 by = r(1000);
      if (op == 7) {
        say(" |S{}.{}", i, by);
        fv::sub(kNs[i], by);
      } else {
        say(" |A{}.{}", i, by);
        fv::add(kNs[i], by);
      }
    }
  }
  say(" N");
  for (usize i = 0; i < kNs.size(); ++i) say("{}{:x}", i == 0 ? "" : ".", fv::count(kNs[i]));
}

}  // namespace

int gpu_formatviews_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-formatviews") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  const fv::FormatviewsCalls saved = fv::formatviews_calls();
  fv::set_formatviews_calls(stand_ins());
  g_mix = Mix{0xf0a7'51e6};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  fv::set_formatviews_calls(saved);
  return 0;
}
