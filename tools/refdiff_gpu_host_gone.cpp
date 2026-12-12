// `refdiff gpu-host-gone <n>` (the Rust side: host.rs 1360-1576 verbatim, the diagnostics cfg on, with the same
// driver on the same stand-ins): host_gone.cpp's Gone (attach, its query/add_ref/release), watch_shown,
// let_go_at_null and shown_after_let_go. Per case: 1-4 objects (pointer-sized ids, new each case) with their
// shapes, a script of HRESULTs for SetPrivateDataInterface and of COM counts for references, names on or off; then
// 1-8 operations, and every object still holding private data destroyed. The stand-in host keeps each object's
// private data by key, takes a reference through the Gone's method table and gives back the one it replaces; a
// destroy gives back every one in key order. LET_GO, its LOOKS and SAID counters and the frame hold across cases on
// both sides. Never two draws of the Mix in one expression.
#include "larp/gpu/host_gone.h"

#include <cstdio>
#include <cstdlib>
#include <deque>
#include <format>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace larp;

namespace {

namespace ho = larp::gpu::host;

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

std::mutex g_mu;
std::string g_out;
void say(std::string s) {
  const std::lock_guard lock(g_mu);
  g_out += s;
  g_out += '\n';
}
std::string hx(usize v) { return std::format("{:#x}", v); }

using Key = std::pair<u64, u64>;
Key key_of(const ho::Guid& g) {
  const u64 high = (static_cast<u64>(g.data1) << 32) | (static_cast<u64>(g.data2) << 16) | g.data3;
  u64 low = 0;
  for (const u8 b : g.data4) low = (low << 8) | b;
  return {high, low};
}

struct Shape {
  u64 w;
  u32 h;
  u16 d;
  u16 l;
  i32 f;
  i32 fl;
};
struct Case {
  std::deque<i32> hrs;
  std::deque<u32> refs;
  bool names_on = false;
  std::map<usize, Shape> desc;
};
Case g_case;
std::map<usize, std::map<Key, usize>> g_private;
u64 g_frame = 0;

u32 com_add_ref(void* raw) { return (*static_cast<const ho::GoneMethods**>(raw))->add_ref(raw); }
u32 com_release(void* raw) { return (*static_cast<const ho::GoneMethods**>(raw))->release(raw); }
i32 com_query(void* raw, const ho::Guid* iid, void** out) {
  return (*static_cast<const ho::GoneMethods**>(raw))->query(raw, iid, out);
}

std::expected<void, ho::WinError> set_private(ID3D12Resource* object, const ho::Guid& key, void* unknown) {
  const usize raw = reinterpret_cast<usize>(object);
  i32 h = 0;
  if (!g_case.hrs.empty()) {
    h = g_case.hrs.front();
    g_case.hrs.pop_front();
  }
  say(std::format("set_private {} key {:#x} -> {:#x}", hx(raw), key_of(key).second & 0xff, static_cast<u32>(h)));
  if (h != 0) return std::unexpected(ho::error_from_hresult(h));
  const u32 n = com_add_ref(unknown);
  say(std::format("  add_ref -> {}", n));
  auto& data = g_private[raw];
  const auto it = data.find(key_of(key));
  if (it != data.end()) {
    void* old = reinterpret_cast<void*>(it->second);
    it->second = reinterpret_cast<usize>(unknown);
    const u32 m = com_release(old);
    say(std::format("  replaced, release -> {}", m));
  } else {
    data.emplace(key_of(key), reinterpret_cast<usize>(unknown));
  }
  return {};
}

u32 references(ID3D12Resource* object) {
  u32 n = 2;
  if (!g_case.refs.empty()) {
    n = g_case.refs.front();
    g_case.refs.pop_front();
  }
  say(std::format("references {} -> {}", hx(reinterpret_cast<usize>(object)), n));
  return n;
}

ho::GoneShape desc(ID3D12Resource* object) {
  const auto it = g_case.desc.find(reinterpret_cast<usize>(object));
  const Shape d = it == g_case.desc.end() ? Shape{1, 1, 1, 1, 0, 0} : it->second;
  return ho::GoneShape{d.w, d.h, d.d, d.l, d.f, d.fl};
}

void name(ID3D12Resource* object, const std::function<std::string()>& text) {
  if (g_case.names_on) say(std::format("name {} [{}]", hx(reinterpret_cast<usize>(object)), text()));
}

u64 frame() { return g_frame; }

void shows_gone(usize object, std::string_view shape) { say(std::format("shows gone {} [{}]", hx(object), shape)); }

void log(Level level, std::string_view text) {
  const char* lv = level == Level::Warn ? "WARN" : level == Level::Debug ? "DEBUG" : level == Level::Trace ? "TRACE" : "?";
  say(std::format("{} {}", lv, text));
}

constexpr std::array<u32, 4> kHrs{0x8000'4005u, 0x8007'0057u, 0x887A'0005u, 0x8BAD'0001u};
constexpr std::array<const char*, 5> kWhats{"a texture made", "a buffer made", "an object a descriptor showed",
                                            "a texture let go at a held slot's null", "an upload buffer"};
constexpr std::array<const char*, 3> kBys{"held by a list", "kept by the slot", "a staged view"};
constexpr std::array<std::string_view, 3> kShowed{"a view of a texture", "by \"stage\", made from 3", "nothing"};
const std::array<ho::Guid, 3> kIids{ho::kIidUnknown, ho::kGoneKey, ho::Guid{}};

std::string debug_str(std::string_view s) {
  std::string out = "\"";
  for (const char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out + '"';
}

usize object(u64 c, u32 i) { return 0x10'0000 + static_cast<usize>(c) * 0x40 + static_cast<usize>(i) * 8; }

void destroy(usize raw) {
  std::map<Key, usize> data;
  if (const auto it = g_private.find(raw); it != g_private.end()) {
    data = std::move(it->second);
    g_private.erase(it);
  }
  say(std::format("destroy {}", hx(raw)));
  for (const auto& [key, gone] : data) {
    const u32 n = com_release(reinterpret_cast<void*>(gone));
    say(std::format("  key {:#x} release -> {}", key.second & 0xff, n));
  }
}

}  // namespace

int gpu_host_gone_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-gone") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1000;
  const ho::GoneCalls saved = ho::gone_calls();
  ho::GoneCalls calls;
  calls.set_private_data_interface = &set_private;
  calls.references = &references;
  calls.desc = &desc;
  calls.name = &name;
  calls.frame = &frame;
  calls.shows_gone = &shows_gone;
  calls.log = &log;
  ho::set_gone_calls(calls);
  ho::detail::gone_reset_for_tests();
  Mix m{0x60e5'1d2a};
  std::string all;
  for (u64 c = 0; c < n; ++c) {
    say(std::format("c{}:", c));
    Case k;
    u32 count = m.below(12);
    for (u32 i = 0; i < count; ++i) {
      const bool bad = m.below(5) == 0;
      const i32 h = bad ? static_cast<i32>(kHrs[m.below(4)]) : 0;
      k.hrs.push_back(h);
    }
    count = m.below(12);
    for (u32 i = 0; i < count; ++i) {
      const u32 r = m.below(6);
      k.refs.push_back(r);
    }
    k.names_on = m.below(2) == 0;
    const u32 objects = 1 + m.below(4);
    for (u32 i = 0; i < objects; ++i) {
      const u64 w = 1 + static_cast<u64>(m.below(4096));
      const u32 h = 1 + m.below(4096);
      const u16 d = static_cast<u16>(1 + m.below(6));
      const u16 l = static_cast<u16>(1 + m.below(12));
      const i32 f = static_cast<i32>(m.below(120));
      const i32 fl = m.below(8) == 0 ? -1 : static_cast<i32>(m.below(0x80));
      k.desc[object(c, i)] = Shape{w, h, d, l, f, fl};
    }
    g_case = std::move(k);
    if (m.below(3) == 0) {
      const u64 f = g_frame + m.below(3);
      g_frame = f;
    }
    const u32 ops = 1 + m.below(8);
    for (u32 o = 0; o < ops; ++o) {
      const usize raw = object(c, m.below(objects));
      auto* texture = reinterpret_cast<ID3D12Resource*>(raw);
      const u32 op = m.below(8);
      switch (op) {
        case 0:
        case 1: {
          const char* what = kWhats[m.below(5)];
          const u32 a = m.below(5000);
          const u32 b = m.below(5000);
          std::string shape = std::format("{}x{}", a, b);
          say(std::format("op attach {} {} [{}]", hx(raw), debug_str(what), shape));
          ho::gone_attach(texture, what, std::move(shape));
          break;
        }
        case 2: {
          std::string shape = std::format("shown {}", m.below(100));
          say(std::format("op watch_shown {} [{}]", hx(raw), shape));
          ho::watch_shown(texture, std::move(shape));
          break;
        }
        case 3: {
          const u32 slot = m.below(70000);
          const u64 handle = 0x7f00'0000'0000ull + static_cast<u64>(m.below(1u << 20)) * 32;
          const std::string_view showed = kShowed[m.below(3)];
          const usize others_n = m.below(5);
          const u32 firsts = m.below(4);
          std::vector<u32> first;
          for (u32 i = 0; i < firsts; ++i) {
            const u32 s = m.below(70000);
            first.push_back(s);
          }
          say(std::format("op let_go_at_null {} {} {:#x} {}", hx(raw), slot, handle, debug_str(showed)));
          ho::let_go_at_null(texture, slot, handle, showed, [others_n, first]() {
            say("  others asked");
            return std::pair<usize, std::vector<u32>>{others_n, first};
          });
          break;
        }
        case 4: {
          const u32 slot = m.below(70000);
          const char* by = kBys[m.below(3)];
          say(std::format("op shown_after_let_go {} {} {}", hx(raw), slot, debug_str(by)));
          ho::shown_after_let_go(texture, slot, by);
          break;
        }
        case 5:
          say("op destroy");
          destroy(raw);
          break;
        case 6: {
          const ho::Guid iid = kIids[m.below(3)];
          const bool null_out = m.below(4) == 0;
          const bool null_iid = m.below(6) == 0;
          std::optional<usize> gone;
          if (const auto it = g_private.find(raw); it != g_private.end() && !it->second.empty()) {
            gone = it->second.begin()->second;
          }
          say(std::format("op query {} {:#x} {} {}", hx(raw), key_of(iid).second & 0xff, null_out, null_iid));
          if (gone) {
            void* out = reinterpret_cast<void*>(usize{1});
            void** place = null_out ? nullptr : &out;
            const ho::Guid* i = null_iid ? nullptr : &iid;
            const i32 h = com_query(reinterpret_cast<void*>(*gone), i, place);
            std::string shown = "-";
            if (!null_out) {
              shown = hx(reinterpret_cast<usize>(out));
              const std::string self = hx(*gone);
              if (const auto at = shown.find(self); at != std::string::npos) shown.replace(at, self.size(), "this");
            }
            say(std::format("  -> {:#x} out {}", static_cast<u32>(h), shown));
            if (!null_out && out != nullptr) {
              const u32 r = com_release(out);
              say(std::format("  release -> {}", r));
            }
          }
          break;
        }
        default: {
          const u64 f = g_frame + 1;
          g_frame = f;
          say(std::format("op frame {}", f));
          break;
        }
      }
    }
    for (u32 i = 0; i < objects; ++i) {
      const usize raw = object(c, i);
      if (g_private.contains(raw)) destroy(raw);
    }
    say(std::format("end let_go {}", ho::let_go_count()));
    {
      const std::lock_guard lock(g_mu);
      all += g_out;
      g_out.clear();
    }
    if (all.size() > (1u << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::fwrite(all.data(), 1, all.size(), stdout);
  ho::set_gone_calls(saved);
  return 0;
}
