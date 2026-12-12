// refdiff gpu-draw-indirect <n>: draw.rs's State::execute_indirect
// (gpu/draw_indirect.h, gpu-draw-9c) against the Rust's lines (refdiff-rs
// src/gpu_draw_indirect.rs: execute_indirect and program_text verbatim).
// Both sides run the same stand-ins, each saying what it is asked and drawing
// its answer from the case's stream at the ask: pipeline::is_skipped " ks",
// is_builder " kb", host_pipeline " hp", masked_out " mo", the once line
// " once<…>", the memo's find " mf", host_signature " hs", group_base " gb",
// indirect::bounded " ib", a copy's refresh " rf", indirect::bound_split
// " bs", prepare " pp", prepare_for " pf", bind " bd",
// HostList::note_program " np" (its text "<…>" where asked), the commands
// SetComputeRoot32BitConstant " RC" and ExecuteIndirect " EI", Sent::forget
// " sf", the counters DRAWN " dn" and DISPATCHED " dd". After each call the
// answer and the state's host pipeline and roots " =… H…".
// A case: 1-3 pipelines (compute, mesh or graphics; rectangles completed or
// not; 0-2 inputs per vertex or instance; a stage or none), the bound
// pipeline, then 1-4 calls of every kind (unknown ones too), stride, record
// count (1 often), arguments and count or none, the topology rectangles or
// not. No hash map. Never two draws in one expression.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "larp/gpu/draw_indirect.h"

using namespace larp;
namespace dr = larp::gpu::draw;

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
unsigned b(bool v) { return v ? 1u : 0u; }

struct InputSI {
  bool per_instance = false;
};
struct ShaderSI {
  std::string hash;
};
struct StageSI {
  std::shared_ptr<ShaderSI> shader;
};
struct PipeSI {
  bool compute = false;
  bool mesh = false;
  bool rects = false;
  std::vector<InputSI> inputs;
  std::vector<StageSI> stages;
  std::string name;
};
std::vector<PipeSI> g_pipes;

// A host copy as the memo answers it: where it starts and its buffer.
struct CopySI {
  u64 start = 0;
  u32 buffer = 0;
  u64 offset(u64 address) const { return address - start; }
};

struct MemoSI {
  std::shared_ptr<CopySI> find(u64 address, u64 len, dr::Asker) {
    say(" mf{:x}.{}", address, len);
    if (r(8) == 0) return nullptr;
    const u32 back = r(64);
    const u32 buf = r(4);
    return std::make_shared<CopySI>(CopySI{address - u64{back}, buf});
  }
};

struct SentSI {
  void forget(bool compute, u32 param) { say(" sf{}.{}", b(compute), param); }
};

struct StSI {
  usize pipeline = 0;
  u32 topology = 0;
  usize host_pipeline = 0;
  std::array<usize, 2> host_roots{};
  MemoSI memo;
  SentSI sent;
  bool masked_out() {
    say(" mo");
    return r(6) == 0;
  }
  bool prepare(const dr::HostList*, bool indexed) {
    say(" pp{}", b(indexed));
    return r(4) != 0;
  }
  bool prepare_for(const dr::HostList*, bool indexed, bool mesh) {
    say(" pf{}{}", b(indexed), b(mesh));
    return r(4) != 0;
  }
};

struct AskSI {
  static bool is_skipped(usize p) {
    say(" ks{:x}", p);
    return r(8) == 0;
  }
  static bool is_builder(usize p) {
    say(" kb{:x}", p);
    return r(10) == 0;
  }
  static const PipeSI* host_pipeline(usize p) {
    say(" hp{:x}", p);
    if (r(6) == 0) return nullptr;
    const u32 k = r(static_cast<u32>(g_pipes.size()));
    return &g_pipes[k];
  }
  static void once_made_rects() { say(" once<rectangles: indirect ones without vertex inputs drawn as their first triangle>"); }
  static std::optional<u32> host_signature(u32 kind, u32 stride) {
    say(" hs{}.{}", kind, stride);
    if (r(6) == 0) return std::nullopt;
    return r(100);
  }
  static std::optional<std::pair<u32, u32>> group_base(const PipeSI&) {
    say(" gb");
    if (r(3) == 0) return std::nullopt;
    const u32 param = r(16);
    const u32 dword = r(8);
    return std::pair<u32, u32>{param, dword};
  }
  static bool bounded(const std::string& hash) {
    say(" ib{}", hash);
    return r(3) == 0;
  }
  static void refresh(const std::shared_ptr<CopySI>& copy, const dr::HostList*, u64 address, u64 len) {
    say(" rf{}.{:x}.{}", copy->buffer, address, len);
  }
  static std::optional<std::pair<u32, u64>> bound_split(const dr::HostList*, u32 buffer, u64 offset) {
    say(" bs{}.{:x}", buffer, offset);
    if (r(5) == 0) return std::nullopt;
    const u32 nb = r(4);
    const u32 off = r(1000);
    return std::pair<u32, u64>{10 + nb, u64{off} * 4};
  }
  static bool bind(StSI&, const dr::HostList*, const PipeSI& p, bool compute) {
    say(" bd{}.{}", p.name, b(compute));
    return r(4) != 0;
  }
  template <class F>
  static void note_program(const dr::HostList*, F&& what) {
    say(" np");
    if (r(2) == 1) {
      const std::string t = what();
      say("<{}>", t);
    }
  }
  static void compute_root_constant(const dr::HostList*, u32 param, u32 value, u32 dword) {
    say(" RC{}.{:x}.{}", param, value, dword);
  }
  static void execute_indirect(const dr::HostList*, u32 sig, u32 max, u32 buffer, u64 at, const u32* count,
                               u64 count_at) {
    if (count != nullptr) {
      say(" EI{}.{}.b{}.{:x}.b{}.{:x}", sig, max, buffer, at, *count, count_at);
    } else {
      say(" EI{}.{}.b{}.{:x}.-.{:x}", sig, max, buffer, at, count_at);
    }
  }
  static void drawn() { say(" dn"); }
  static void dispatched() { say(" dd"); }
};

void one_case() {
  const u32 np = 1 + r(3);
  g_pipes.clear();
  std::string text;
  for (u32 i = 0; i < np; ++i) {
    const u32 shape = r(4);
    const bool compute = shape == 0 || shape == 1;
    const bool mesh = shape == 2;
    const bool rects = r(3) == 0;
    const u32 ni = r(3);
    PipeSI p;
    for (u32 k = 0; k < ni; ++k) {
      const bool per_instance = r(2) == 1;
      p.inputs.push_back(InputSI{per_instance});
      text += per_instance ? "i" : "v";
    }
    const u32 ns = std::min(r(4), 1u);
    if (ns == 1) p.stages.push_back(StageSI{std::make_shared<ShaderSI>(ShaderSI{std::format("h{}", i)})});
    text += std::format("{}{}{}{},", b(compute), b(mesh), b(rects), ns);
    p.compute = compute;
    p.mesh = mesh;
    p.rects = rects;
    p.name = std::format("p{}", i);
    g_pipes.push_back(std::move(p));
  }
  AskSI a;
  StSI st;
  const u32 pc = r(16);
  st.pipeline = 0x1000 + usize{pc} * 0x40;
  st.host_pipeline = 0x77;
  st.host_roots = {0x55, 0x66};
  say(" P[{}] S{:x}", text, st.pipeline);
  const auto* list = reinterpret_cast<const dr::HostList*>(usize{0x10});
  const u32 calls = 1 + r(4);
  for (u32 c = 0; c < calls; ++c) {
    if (r(4) == 0) {
      const u32 pn = r(16);
      st.pipeline = 0x1000 + usize{pn} * 0x40;
      say(" sp{:x}", st.pipeline);
    }
    const u32 tc = r(3);
    st.topology = tc == 0 ? dr::kRectangles : tc + 3;
    if (r(3) == 0) {
      st.host_pipeline = 0x77;
      st.host_roots = {0x55, 0x66};
    }
    const u32 kc = r(8);
    u32 kind = 0;
    if (kc == 0 || kc == 1) {
      kind = 0;
    } else if (kc == 2) {
      kind = 1;
    } else if (kc <= 5) {
      kind = 2;
    } else if (kc == 6) {
      kind = 10;
    } else {
      kind = 3 + r(8);
    }
    const u32 sc = r(4);
    const u32 stride = sc == 0 ? 4 * r(16) : 12 + 4 * sc;
    const u32 mc = r(2);
    const u32 max = mc == 0 ? 1 : r(8);
    const u64 arguments = 0x1'0000 + u64{r(0x1'0000)} * 4;
    const u32 cc = r(3);
    std::optional<u64> count;
    if (cc == 0) count = 0x8'0000 + u64{r(1000)} * 4;
    if (count) {
      say(" |E{}.{}.{}.{:x}.{:x}.t{}", kind, stride, max, arguments, *count, st.topology);
    } else {
      say(" |E{}.{}.{}.{:x}.-.t{}", kind, stride, max, arguments, st.topology);
    }
    const bool ran = dr::execute_indirect_by(a, st, list, kind, stride, max, arguments, count);
    say(" ={} H{:x}.{:x}.{:x}", b(ran), st.host_pipeline, st.host_roots[0], st.host_roots[1]);
  }
}

}  // namespace

int gpu_draw_indirect_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-draw-indirect") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  g_mix = Mix{0x9c73'e5a1};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  return 0;
}
