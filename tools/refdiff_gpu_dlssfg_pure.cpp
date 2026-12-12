// refdiff mode gpu-dlssfg-pure: dlssfg.rs's pure side (larp-gpu 06c7b857: generators, ask/offered/wanted/status,
// the model's texts, give-up texts, View, ran_in_order, take_due, the pacer's steps, pace_from_made, Streamline's
// projection) against the Rust's own lines on stand-ins (gpu-mods-c rs/ crate). Per case: the module's state drawn
// (offers, give-ups, FSR's versions and run, what is asked), every answer said; then the texts, a camera and the
// dispatch's planes (View), and the rest. Every call the module makes outside itself (DlssfgCalls) says itself where
// the Rust's stand-in does; nothing in the stand-ins draws. Floats are said by their bits. Never two draws of the Mix
// in one expression.
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/dlssfg.h"

using namespace larp;
namespace fg = larp::gpu::dlssfg;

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
std::string g_out;
u32 g_way = 0;
u32 g_add = 0;
std::optional<std::string> g_note;
std::optional<std::string> g_slfg;
bool g_on = false;
std::optional<std::string> g_env;
std::optional<fg::View> g_last;

u32 r(u32 n) { return g_mix.below(n); }

template <class... A>
void said(std::format_string<A...> f, A&&... a) {
  g_out += std::format(f, std::forward<A>(a)...);
}

void set_calls() {
  fg::DlssfgCalls c;
  c.effective_max_generated = [](u32 raw) {
    const u32 v = g_way == 0 ? raw : g_way == 1 ? std::min(raw, 1u) : g_way == 2 ? raw + g_add : 0;
    said(" emg{}={}", raw, v);
    return v;
  };
  c.mfg_status_note = []() -> std::optional<std::string> {
    said(" note{}", g_note ? 1 : 0);
    return g_note;
  };
  c.slfg_status = []() -> std::optional<std::string> {
    said(" slfg{}", g_slfg ? 1 : 0);
    return g_slfg;
  };
  c.upscaler_on = [] {
    said(" on{}", g_on ? 1 : 0);
    return g_on;
  };
  c.env = [](const char* name) -> std::optional<std::string> {
    said(" env{}={}", name, g_env ? *g_env : std::string("-"));
    return g_env;
  };
  c.i18n_text = [](std::string_view key) { return std::format("<{}>", key); };
  c.i18n_format = [](std::string_view key, std::span<const std::string> args) {
    std::string s = std::format("<{}", key);
    for (const std::string& a : args) s += std::format("|{}", a);
    s += '>';
    return s;
  };
  c.dlssg_version = [] { return std::string("unused"); };
  c.log = [](int level, const std::string& text) { said(" {}<{}>", level >= 3 ? "error" : "other", text); };
  fg::set_dlssfg_calls(c);
}

std::string res(const std::expected<u32, std::string>& v) {
  return v ? std::format("ok{}", *v) : std::format("err[{}]", v.error());
}
std::string opt(const std::optional<std::string>& o) { return o ? std::format("[{}]", *o) : std::string("-"); }
std::string m4(const fg::M4& m) {
  std::string s;
  for (const auto& row : m) {
    for (const f64 v : row) s += std::format("{:x},", std::bit_cast<u64>(v));
  }
  return s;
}
std::string f4(const fg::F4& m) {
  std::string s;
  for (const auto& row : m) {
    for (const f32 v : row) s += std::format("{:x},", std::bit_cast<u32>(v));
  }
  return s;
}
u32 bits(f32 v) { return std::bit_cast<u32>(v); }

void state_case() {
  fg::detail::State& s = fg::detail::state();
  for (usize g = 0; g < 4; ++g) {
    const u32 k = r(6);
    if (k == 1) {
      s.offered[g].set(std::unexpected(std::format("not there {}", g)));
    } else if (k >= 2) {
      const u32 v = r(8);
      s.offered[g].set(v);
    }
    const u32 u = r(7);
    if (u == 0) s.gave_up[g].set(std::format("failed {}", g));
  }
  const u32 fv = r(4);
  if (fv == 1) {
    s.fsr_versions.set({});
  } else if (fv >= 2) {
    std::vector<std::string> v;
    const u32 n = r(3) + 1;
    for (u32 i = 0; i < n; ++i) {
      const u32 m = r(10);
      v.push_back(std::format("{}.{}.{}", fv, m, i));
    }
    s.fsr_versions.set(std::move(v));
  }
  const u32 fr = r(3);
  if (fr == 0) {
    const u32 k = r(100);
    std::lock_guard held(s.fsr_runs_lock);
    s.fsr_runs = std::format("fsr run {}", k);
  }
  g_way = r(4);
  g_add = r(3);
  const u32 nt = r(3);
  g_note = nt == 0 ? std::optional<std::string>("a note") : std::nullopt;
  const u32 sl = r(10);
  g_slfg = sl == 0 ? std::optional<std::string>("slfg said") : std::nullopt;
  const u32 on = r(5);
  g_on = on != 0;
  const u32 w = r(8);
  fg::ask_generator(w == 7 ? std::nullopt : std::optional<u32>(w));
  const u32 c = r(9);
  const u32 got = fg::ask(c);
  said(" ask{}={}", c, got);
  const u32 each = r(6);
  s.generated_each.store(each);
  const u32 run = r(6);
  s.running.store(run);
  const u32 mk = r(3);
  if (mk == 0) {
    const auto [g, n] = fg::wanted();
    s.running.store(static_cast<u32>(fg::index(g)) + 1);
    s.generated_each.store(n);
    said(" mk{}", n);
  }
  for (const fg::Generator g : fg::kAllGenerators) {
    const gpu::ffx::Library lib = fg::library(g);
    const bool can = fg::can(g);
    const auto by = fg::offered_by(g);
    said(" {}|{}|{}|can{}|{}", fg::name(g), fg::card_name(g), lib == gpu::ffx::Library::Ditto ? "Ditto" : "Amd",
         can ? 1 : 0, res(by));
  }
  const fg::Generator ch = fg::chosen();
  said(" chosen{}", fg::name(ch));
  if (const auto o = fg::offered()) {
    said(" offered {} {}", fg::name(o->first), o->second);
  } else {
    said(" offered err[{}]", o.error());
  }
  const u32 a = fg::asked();
  const auto [wg, wn] = fg::wanted();
  said(" asked{} wanted{}{}", a, fg::name(wg), wn);
  const std::string st = fg::status();
  said(" status[{}]", st);
  const std::string fs = fg::fsr_version();
  said(" fsr[{}]", fs);
  const u32 ge = fg::generated_each();
  const auto rn = fg::running();
  const u32 ac = fg::asked_count();
  said(" each{} running{} ac{}", ge, rn ? fg::name(*rn) : std::string_view("-"), ac);
}

void texts_case() {
  const u32 m = r(3);
  std::optional<u32> most;
  if (m != 0) {
    const u32 v = r(5);
    most = v;
  }
  const u32 f = r(2);
  const auto note = fg::count_note(most, f == 1, [] {
    said(" [v]");
    return std::string("ver x");
  });
  said(" cn{}", opt(note));
  said(" mp[{}]", fg::models_place(f == 0));
  const u32 len = r(24);
  std::vector<u8> file;
  for (u32 i = 0; i < len; ++i) {
    const u32 b = r(256);
    file.push_back(static_cast<u8>(b));
  }
  const u32 sig = r(4);
  if (sig != 0) {
    const u32 at = r(len + 1);
    std::vector<u8> put = {0xBD, 0x04, 0xEF, 0xFE, 0x00, 0x00, static_cast<u8>(sig == 2 ? 0x02 : 0x01), 0x00};
    const u32 t = r(17);
    for (u32 i = 0; i < t; ++i) {
      const u32 b = r(256);
      put.push_back(static_cast<u8>(b));
    }
    if (sig == 3) {
      std::vector<u8> again = put;
      again[6] = 0x01;
      put[6] = 0x02;
      put.resize(8);
      put.insert(put.end(), again.begin(), again.end());
    }
    file.insert(file.begin() + at, put.begin(), put.end());
  }
  if (const auto v = fg::file_version(file)) {
    said(" fv{}.{}.{}.{}", (*v)[0], (*v)[1], (*v)[2], (*v)[3]);
  } else {
    said(" fv-");
  }
  std::array<std::optional<std::array<u16, 4>>, 2> ver;
  for (auto& slot : ver) {
    const u32 k = r(2);
    if (k == 1) {
      const u32 a = r(9);
      const u32 b = r(99);
      const u32 c = r(65536);
      const u32 d = r(9);
      slot = std::array<u16, 4>{static_cast<u16>(a), static_cast<u16>(b), static_cast<u16>(c), static_cast<u16>(d)};
    }
  }
  said(" vs[{}]", fg::dlssg_version_said(ver[0], ver[1]));
  const u32 k = r(4);
  u32 code = 0;
  if (k == 0) {
    const u32 v = r(24);
    code = 0xBAD0'0000u + v;
  } else if (k == 1) {
    code = 1;
  } else if (k == 2) {
    code = 0xBAD0'0005u;
  } else {
    const u32 v = r(1u << 20);
    code = 0xBAD0'0000u | v;
  }
  said(" ef[{}]", fg::evaluation_failure(code));
  const fg::Generator g = fg::kAllGenerators[r(4)];
  const u32 named = r(2);
  const u32 t = r(2);
  const std::string line =
      fg::give_up_line(g, "why here", named == 1, t == 1 ? std::optional<std::string_view>("try this") : std::nullopt);
  said(" gl[{}]", line);
  const u32 fails = r(12);
  said(" gu{} [{}]", fg::gives_up(fails) ? 1 : 0, fg::failures_in_a_row("the last"));
  const fg::Generator g2 = fg::kAllGenerators[r(4)];
  const u32 f2 = r(2);
  const auto tt = fg::to_try(g2, f2 == 1, [] {
    said(" [v2]");
    return std::string("ver y");
  });
  said(" tt{}", opt(tt));
  const u32 gu = r(5);
  if (gu == 0) {
    const fg::Generator g3 = fg::kAllGenerators[r(4)];
    const u32 x = r(10);
    const u32 how = r(3);
    const u32 f3 = r(2);
    fg::give_up(g3, std::format("why {}", x), [&]() -> std::optional<std::string> {
      said(" [t]");
      if (how == 0) return std::nullopt;
      if (how == 1) return std::string("try this");
      return fg::to_try(g3, f3 == 1, [] { return std::string("ver z"); });
    });
    const auto by = fg::offered_by(g3);
    said(" after{}", res(by));
  }
}

constexpr f32 kRots[6][3][3] = {
    {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}},
    {{0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}},
    {{0.6f, 0.8f, 0.0f}, {-0.8f, 0.6f, 0.0f}, {0.0f, 0.0f, 1.0f}},
    {{1.0f, 0.0f, 0.0f}, {0.0f, 0.6f, -0.8f}, {0.0f, 0.8f, 0.6f}},
    {{0.6f, 0.0f, 0.8f}, {0.0f, 1.0f, 0.0f}, {-0.8f, 0.0f, 0.6f}},
    {{0.36f, 0.48f, -0.8f}, {-0.8f, 0.6f, 0.0f}, {0.48f, 0.64f, 0.6f}},
};
constexpr f32 kInf = std::numeric_limits<f32>::infinity();
constexpr f32 kNears[5] = {0.1f, 0.5f, 1.0f, 0.0f, -1.0f};
constexpr f32 kFars[5] = {1000.0f, 50.0f, 0.05f, kInf, 1e30f};
constexpr f32 kFovs[6] = {60.0f, 90.0f, 45.5f, 0.1f, 179.0f, 200.0f};
constexpr f32 kAspects[5] = {1.7777778f, 1.0f, 0.05f, 20.0f, 1.3333334f};

void view_case() {
  const u32 ri = r(6);
  fg::Camera camera;
  auto& m = camera.matrix;
  for (usize i = 0; i < 3; ++i) {
    for (usize j = 0; j < 3; ++j) m[i][j] = kRots[ri][i][j];
  }
  for (usize j = 0; j < 3; ++j) {
    const u32 p = r(200);
    m[3][j] = (static_cast<f32>(p) - 100.0f) * 0.25f;
  }
  const u32 e = r(8);
  if (e == 0) m[0][0] += 0.005f;
  if (e == 1) m[1][1] += 0.05f;
  if (e == 2) m[2][0] += 0.015f;
  if (e == 3) m[3][1] = std::numeric_limits<f32>::quiet_NaN();
  if (e == 4) m[3][2] = kInf;
  const u32 ni = r(5);
  const u32 fi = r(5);
  const u32 vi = r(6);
  const u32 ai = r(5);
  const u32 sw = r(4);
  camera.near_plane = sw == 0 ? kFars[fi] : kNears[ni];
  camera.far_plane = sw == 0 ? kNears[ni] : kFars[fi];
  camera.fov_degrees = kFovs[vi];
  camera.aspect = kAspects[ai];
  const u32 pk = r(4);
  fg::ViewInputs inputs;
  if (pk == 0) inputs.planes = {kNears[ni], kFars[fi]};
  if (pk == 1) inputs.planes = {kFars[fi], kNears[ni]};
  if (pk == 2) inputs.planes = {kNears[ni] * 1.01f, kFars[fi]};
  if (pk == 3) inputs.planes = {kNears[ni], kFars[fi] * 0.9999f};
  const u32 fk = r(4);
  if (fk == 0) inputs.fov = kFovs[vi] * 0.017453292f;
  if (fk == 1) inputs.fov = kFovs[vi] * 0.017453292f * 1.01f;
  if (fk == 2) inputs.fov = 0.5f;
  if (fk == 3) inputs.fov = kFovs[vi] * 0.017453292f * 0.9995f;
  const u32 inv = r(2);
  inputs.depth_inverted = inv == 1;
  said(" view r{} e{} n{} f{} v{} a{} s{} p{} k{} i{}", ri, e, ni, fi, vi, ai, sw, pk, fk, inv);
  const std::optional<fg::View> v = fg::View::of(camera, inputs);
  if (!v) {
    said(" none");
    return;
  }
  said(" w{} fw{} c{} fc{} {:x},{:x},{:x},{:x}", m4(v->to_world), m4(v->from_world), m4(v->to_clip), m4(v->from_clip),
       bits(v->near_plane), bits(v->far_plane), bits(v->fov), bits(v->aspect));
  said(" ax");
  for (const auto& a : v->axes()) {
    for (const f32 x : a) said("{:x},", bits(x));
  }
  if (g_last) {
    said(" cc{}", m4(v->clip_to_clip_of(*g_last)));
    said(" mul{}", f4(fg::single(fg::mul(v->to_clip, g_last->from_clip))));
  }
  g_last = *v;
}

constexpr f32 kPlanes[10] = {0.1f, 1000.0f, 0.0f, -1.0f, std::numeric_limits<f32>::quiet_NaN(), kInf,
                             std::numeric_limits<f32>::max(), 1e30f, 0.5f, 1e-5f};
constexpr f32 kSfovs[6] = {1.0f, 0.01f, 3.1f, 0.5f, 1.5707964f, 3.0f};
constexpr u32 kWidths[4] = {0, 1920, 1280, 3};
constexpr u32 kHeights[4] = {0, 1080, 720, 7};

void rest_case(fg::Instant base) {
  // ran_in_order.
  const u32 n = r(7);
  std::vector<u64> sent;
  for (u32 i = 0; i < n; ++i) {
    const u32 s = r(8);
    sent.push_back(s);
  }
  const u32 fin = r(8);
  const std::vector<usize> ran = fg::ran_in_order(sent, fin);
  std::string list = "[";
  for (usize i = 0; i < ran.size(); ++i) list += std::format("{}{}", i == 0 ? "" : ", ", ran[i]);
  list += ']';
  said(" rio{}:{}", fin, list);
  // take_due.
  const u32 nw = r(6);
  std::deque<std::pair<fg::Instant, fg::Shown>> waiting;
  for (u32 i = 0; i < nw; ++i) {
    const u32 at = r(10);
    const u32 k = r(4);
    fg::Shown shown;
    if (k == 0) {
      shown.kept = true;
    } else {
      const u32 g = r(5);
      shown.generated = g;
    }
    waiting.emplace_back(base + std::chrono::milliseconds(at), shown);
  }
  const u32 now = r(12);
  const auto due = fg::take_due(waiting, base + std::chrono::milliseconds(now));
  if (!due) {
    said(" td{}-", now);
  } else if (due->first.kept) {
    said(" td{}k{}", now, due->second);
  } else {
    said(" td{}g{}s{}", now, due->first.generated, due->second);
  }
  said(" left{}", waiting.size());
  // clamp_step, anchor_wait_cap.
  const u32 k = r(4);
  u64 step = 0;
  if (k == 0) {
    const u32 v = r(10);
    step = u64{v} * 1'000'000;
  } else if (k == 1) {
    const u32 v = r(300);
    step = u64{v} * 1'000'000;
  } else if (k == 2) {
    const u32 v = r(1000);
    step = v;
  } else {
    const u32 v = r(1u << 30);
    step = u64{v} * 3;
  }
  const fg::Nanos cs = fg::clamp_step(fg::Nanos(step));
  const u32 iv = r(100'000'000);
  const u32 each = r(7);
  const fg::Nanos cap = fg::anchor_wait_cap(fg::Nanos(iv), each);
  said(" cs{} cap{}", cs.count(), cap.count());
  // pace_from_made.
  const u32 ek = r(7);
  static constexpr const char* kEnvs[7] = {nullptr, "0", " 0 ", "1", "", "00", "\t0\n"};
  g_env = kEnvs[ek] ? std::optional<std::string>(kEnvs[ek]) : std::nullopt;
  const bool p1 = fg::pace_from_made();
  const bool p2 = fg::pace_from_made();
  said(" pace{}{}", p1 ? 1 : 0, p2 ? 1 : 0);
  // StreamlineProjection.
  const u32 a = r(10);
  const u32 b = r(10);
  const u32 fv = r(6);
  const u32 w = r(4);
  const u32 h = r(4);
  const u32 inv = r(2);
  said(" sp{},{},{},{},{},{}", a, b, fv, w, h, inv);
  const auto p = fg::StreamlineProjection::make({kPlanes[a], kPlanes[b]}, kSfovs[fv], {kWidths[w], kHeights[h]}, inv == 1);
  if (!p) {
    said(" none");
  } else {
    said(" c{} fc{} {:x},{:x},{:x},{:x}", f4(p->to_clip), f4(p->from_clip), bits(p->near_plane), bits(p->far_plane), bits(p->fov),
         bits(p->aspect));
  }
}

void run(u32 n) {
  set_calls();
  const fg::Instant base = std::chrono::steady_clock::now();
  for (u32 c = 0; c < n; ++c) {
    g_mix.s = 0x5eed'f1f1ull ^ (u64{c} << 20);
    fg::detail::reset_for_tests();
    said("c{}:", c);
    state_case();
    texts_case();
    view_case();
    rest_case(base);
    g_out += '\n';
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  std::fflush(stdout);
}

}  // namespace

int gpu_dlssfg_pure_run(int argc, char** argv) {
  if (argc < 3 || std::string_view(argv[1]) != "gpu-dlssfg-pure") return -1;
  run(static_cast<u32>(std::strtoul(argv[2], nullptr, 10)));
  return 0;
}
