// `refdiff gpu-host-backs <n>` (the Rust side: rd/mk_backs.py's, host.rs's Deferred and HostList's card_constants(_at),
// defer_fill, defer_texture_backs, note_readback, readback_writes, defer_readback_backs and the card constants' part
// of the clear verbatim on stand-ins, with the same driver): host_backs.cpp. Per case 1-2 lists, 1-4 host copies (a
// quarter of 384 KiB), 1-3 texture buffers (copyback's Kept), host() there in seven of eight; 1-24 calls (1-80 in one
// case of eight), each said with its answer: defer_fill (sources in the execute-read pool, in a piece, elsewhere;
// every StepFrom), card_constants and card_constants_at (outside the copy, past it, nothing, a run of 288 KiB ones
// from the copy's start until the buffer's room runs out; the buffer's making failing in one of six), the card
// constants' reset, defer_texture_backs, note_readback (empty, saturating ends), readback_writes,
// defer_readback_backs, a dump or a clear of the Deferred; at the end each list dumped and dropped in order, then
// the texture buffers and the copies. The stand-ins (barriers, the copy, uav_buffer, name) say what they are asked;
// resources are counted boxes numbered across cases that say when they are freed. Never two draws of the Mix in
// one expression.
#include "larp/gpu/copyback.h"
#include "larp/gpu/fillclose.h"
#include "larp/gpu/host_backs.h"
#include "larp/gpu/host_defer.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_scratch.h"
#include "larp/gpu/shadow_copy.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace larp;

namespace {

namespace gp = larp::gpu;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;
namespace cb = larp::gpu::copyback;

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

std::string g_out;
void say(std::string s) {
  g_out += s;
  g_out += '\n';
}

// ---- resources: counted boxes ----
struct Res {
  usize id;
  usize refs;
};
usize g_next = 1;
Res* res(ID3D12Resource* r) { return reinterpret_cast<Res*>(r); }
ID3D12Resource* made() { return reinterpret_cast<ID3D12Resource*>(new Res{g_next++, 1}); }
usize id(ID3D12Resource* r) { return res(r)->id; }
void add_ref(ID3D12Resource* r) { res(r)->refs += 1; }
void release(ID3D12Resource* r) {
  Res* x = res(r);
  x->refs -= 1;
  if (x->refs == 0) {
    say(std::format("free b{}", x->id));
    delete x;
  }
}

// ---- host copies: shared_ptrs aliasing an owner (never dereferenced), their facts by address ----
constexpr usize kShadowBase = 0x5000'0000;
struct Copy {
  u64 start;
  u64 len;
  ID3D12Resource* buffer;
};
std::vector<Copy> g_copies;
usize copy_id(const gp::shadow::Shadow* s) { return (reinterpret_cast<usize>(s) - kShadowBase) / 0x40; }
const Copy& facts(const gp::shadow::Shadow& s) { return g_copies[copy_id(&s)]; }
std::shared_ptr<gp::shadow::Shadow> stand(const std::shared_ptr<int>& owner, usize k) {
  return std::shared_ptr<gp::shadow::Shadow>(owner, reinterpret_cast<gp::shadow::Shadow*>(kShadowBase + k * 0x40));
}

bool g_host_on = true;
bool g_make_ok = true;

void install() {
  ho::ScratchCalls sc;
  sc.add_ref = [](ID3D12Resource* r) { add_ref(r); };
  sc.release = [](ID3D12Resource* r) { release(r); };
  ho::set_scratch_calls(sc);
  ho::BacksCalls b;
  b.pieces_readable = [](u64 at, u64) { return (at >> 28) == 3 ? at ^ 0x0800'0000 : at; };
  b.host = []() { return g_host_on ? reinterpret_cast<ho::Host*>(usize{0x10}) : nullptr; };
  b.constants_buffer = [](ho::Host*, u64 size) -> ID3D12Resource* {
    const bool ok = g_make_ok;
    say(std::format("uav_buffer {} {}", size, ok ? 1 : 0));
    if (!ok) return nullptr;
    ID3D12Resource* const r = made();
    say(std::format("name b{} list constants on the card", id(r)));
    return r;
  };
  b.offset_in = [](const gp::shadow::Shadow& s, u64 address) -> std::optional<u64> {
    const Copy& c = facts(s);
    return address >= c.start && address - c.start < c.len ? std::optional<u64>(address - c.start) : std::nullopt;
  };
  b.left = [](const gp::shadow::Shadow& s, u64 address) -> u64 {
    const Copy& c = facts(s);
    return c.start + c.len > address ? c.start + c.len - address : 0;
  };
  b.shadow_buffer = [](const gp::shadow::Shadow& s) { return facts(s).buffer; };
  b.gpu_address = [](ID3D12Resource* r) { return static_cast<u64>(id(r)) << 32; };
  ho::set_backs_calls(b);
  ho::HostListCalls hl = ho::host_list_calls();
  hl.resource_barrier = [](ID3D12GraphicsCommandList*, std::span<const ho::Transition> t) {
    for (const ho::Transition& x : t) say(std::format("barrier b{} {:#x} {:#x}", id(x.resource), x.before, x.after));
  };
  hl.uav_barrier = [](ID3D12GraphicsCommandList*) { say("barrier uav 2"); };
  hl.copy_buffer_region = [](ID3D12GraphicsCommandList*, ID3D12Resource* to, u64 to_at, ID3D12Resource* from,
                             u64 from_at, u64 bytes) {
    say(std::format("copy b{} {} b{} {} {}", id(to), to_at, id(from), from_at, bytes));
  };
  ho::set_host_list_calls(hl);
  gp::fillclose::FillcloseCalls f;
  f.in_execute_read = [](usize at, usize len) { return (at >> 28) == 2 && ((at + len) >> 28) == 2; };
  gp::fillclose::set_fillclose_calls(f);
  cb::CopybackCalls k = cb::copyback_calls();
  k.release = [](ID3D12Resource* r) { release(r); };
  cb::set_copyback_calls(k);
  cb::readbacks::ReadbacksCalls r = cb::readbacks::readbacks_calls();
  r.release = [](ID3D12Resource* x) { release(x); };
  cb::readbacks::set_readbacks_calls(r);
}

void dump(const ls::HostList& l, usize j) {
  std::string s = std::format("dump l{} steps", j);
  {
    std::lock_guard lock(l.deferred_mu);
    const ho::Deferred& d = l.deferred;
    for (const ho::Step& st : d.copies) {
      if (st.kind == ho::Step::Kind::Fill) {
        s += std::format(" fill {:#x} {:#x} {} {}", st.dst, st.src, st.len, static_cast<int>(st.from));
      } else {
        s += " other";
      }
    }
    s += " held";
    for (const gp::fillclose::Fill& f : d.at_close.fills()) s += std::format(" {:#x} {:#x} {}", f.dst, f.src, f.len);
    s += " tb";
    for (const cb::Back& b : d.texture_backs) s += std::format(" k{}f{}", id(b.kept->buffer), b.frame);
    s += " rw";
    for (const cb::readbacks::Writes& w : d.readbacks) {
      s += std::format(" c{}", copy_id(w.shadow.get()));
      for (const auto& [a, e] : w.ranges) s += std::format(" {:#x}-{:#x}", a, e);
    }
    s += " rbb";
    for (const cb::readbacks::Back& b : d.readback_backs) {
      s += std::format(" c{}b{}f{}", copy_id(b.copy.shadow.get()), id(b.copy.buffer), b.frame);
    }
  }
  s += " reads";
  {
    std::lock_guard lock(l.card_reads_mu);
    for (const auto& [p, a, e] : l.card_reads) {
      const usize k = copy_id(reinterpret_cast<const gp::shadow::Shadow*>(p));
      s += std::format(" c{} {:#x}-{:#x}", k < g_copies.size() ? k : 999, a, e);
    }
  }
  {
    std::lock_guard lock(l.card_constants_mu);
    const ho::CardConstants& c = l.card_constants_;
    if (c.buffer != nullptr) {
      s += std::format(" cc b{} {} {}", id(c.buffer), c.used, c.readable ? 1 : 0);
    } else {
      s += " cc none";
    }
  }
  say(s);
}

constexpr std::array<ls::StepFrom, 6> kFroms{ls::StepFrom::CopyRegion, ls::StepFrom::CopyResource,
                                              ls::StepFrom::FillTable,  ls::StepFrom::FillRoot,
                                              ls::StepFrom::FillUpload, ls::StepFrom::FillFootprint};

}  // namespace

int gpu_host_backs_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-backs") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  install();
  Mix m{0x4057'9b2b};
  std::string all;
  for (u64 i = 0; i < n; ++i) {
    say(std::format("case {}", i));
    const u32 lists_n = 1 + m.below(2);
    const u32 shadows_n = 1 + m.below(4);
    const auto owner = std::make_shared<int>(0);
    std::vector<std::shared_ptr<gp::shadow::Shadow>> pool;
    g_copies.clear();
    for (u32 k = 0; k < shadows_n; ++k) {
      const u64 shift = m.below(4);
      const u64 start = 0x1000'0000ull + u64{k} * 0x10'0000 + shift * 0x100;
      const bool big = m.below(4) == 0;
      u64 len = 0x6'0000;
      if (!big) len = 256 * (1 + u64{m.below(64)});
      g_copies.push_back(Copy{start, len, made()});
      pool.push_back(stand(owner, k));
    }
    const u32 kept_n = 1 + m.below(3);
    std::vector<std::shared_ptr<cb::Kept>> kept;
    for (u32 k = 0; k < kept_n; ++k) {
      kept.push_back(std::make_shared<cb::Kept>(cb::Case::Item, made(), 0, 0, gp::resource::PlacedFootprint{}));
    }
    g_host_on = m.below(8) != 0;
    std::vector<std::unique_ptr<ls::HostList>> lists;
    for (u32 j = 0; j < lists_n; ++j) lists.push_back(std::make_unique<ls::HostList>());
    const bool many = m.below(8) == 0;
    u32 ops = 0;
    if (many) {
      ops = 1 + m.below(80);
    } else {
      ops = 1 + m.below(24);
    }
    for (u32 o = 0; o < ops; ++o) {
      const usize j = m.below(lists_n);
      const ls::HostList& l = *lists[j];
      const u32 op = m.below(10);
      if (op <= 1) {
        const usize dst = 0x9000'0000 + usize{m.below(64)} * 0x40;
        const u32 area = m.below(3);
        const usize off = usize{m.below(256)} * 0x10;
        const usize src = (area == 0 ? 0x2000'0000 : area == 1 ? 0x3000'0000 : 0x4000'0000) + off;
        const usize len = 1 + usize{m.below(512)};
        const ls::StepFrom from = kFroms[m.below(6)];
        l.defer_fill(reinterpret_cast<u8*>(dst), reinterpret_cast<const u8*>(src), len, from);
        std::lock_guard lock(l.deferred_mu);
        say(std::format("fill l{} {:#x} {:#x} {} {} -> {} {}", j, dst, src, len, static_cast<int>(from),
                        l.deferred.at_close.fills().size(), l.deferred.copies.size()));
      } else if (op <= 3) {
        const usize k = m.below(shadows_n);
        const Copy& s = g_copies[k];
        const u32 at = m.below(8);
        u64 address = 0;
        if (at == 0) {
          address = s.start - 0x10;
        } else if (at == 1) {
          address = s.start + s.len;
        } else {
          address = s.start + 64 * u64{m.below(static_cast<u32>(s.len / 64))};
        }
        const u32 lk = m.below(8);
        u64 clen = 0;
        if (lk == 1) {
          clen = 0x4'8000;
        } else if (lk != 0) {
          clen = 1 + u64{m.below(700)};
        }
        // A run of large ones from the copy's start: the buffer's room runs out.
        if (lk == 1) address = s.start;
        u32 reps = 1;
        if (lk == 1) reps = 1 + m.below(5);
        g_make_ok = m.below(6) != 0;
        const u32 which = m.below(2);
        for (u32 r = 0; r < reps; ++r) {
          if (which == 0) {
            const std::optional<u64> g = l.card_constants(*pool[k], address, clen);
            if (g) {
              say(std::format("cc l{} c{} {:#x} {} -> {:#x}", j, k, address, clen, *g));
            } else {
              say(std::format("cc l{} c{} {:#x} {} -> none", j, k, address, clen));
            }
          } else {
            const std::optional<std::pair<ID3D12Resource*, u64>> g = l.card_constants_at(*pool[k], address, clen);
            if (g) {
              say(std::format("cca l{} c{} {:#x} {} -> b{} {}", j, k, address, clen, id(g->first), g->second));
              release(g->first);
            } else {
              say(std::format("cca l{} c{} {:#x} {} -> none", j, k, address, clen));
            }
          }
        }
      } else if (op == 4) {
        l.card_constants_reset();
        say(std::format("reset l{}", j));
      } else if (op == 5) {
        const u32 nb = m.below(3);
        std::vector<cb::Back> backs;
        for (u32 b = 0; b < nb; ++b) {
          const usize kk = m.below(kept_n);
          const u64 frame = m.below(100);
          backs.push_back(cb::Back{kept[kk], frame});
        }
        l.defer_texture_backs(std::move(backs));
        say(std::format("tb l{} {}", j, nb));
      } else if (op == 6) {
        const usize k = m.below(shadows_n);
        const bool far = m.below(64) == 0;
        const usize a1 = m.below(16);
        const usize address = far ? std::numeric_limits<usize>::max() - 8 : static_cast<usize>(g_copies[k].start) + a1 * 16;
        const u32 lz = m.below(4);
        usize len = 0;
        if (lz != 0) len = m.below(64);
        l.note_readback(pool[k], address, len);
        say(std::format("nr l{} c{} {:#x} {}", j, k, address, len));
      } else if (op == 7) {
        const std::vector<cb::readbacks::Writes> w = l.readback_writes();
        std::string s = std::format("rw l{}", j);
        for (const cb::readbacks::Writes& x : w) {
          s += std::format(" c{}", copy_id(x.shadow.get()));
          for (const auto& [a, e] : x.ranges) s += std::format(" {:#x}-{:#x}", a, e);
        }
        say(s);
      } else if (op == 8) {
        const u32 nb = m.below(3);
        std::vector<cb::readbacks::Back> backs;
        for (u32 b = 0; b < nb; ++b) {
          const usize k = m.below(shadows_n);
          const u64 frame = m.below(100);
          backs.push_back(cb::readbacks::Back{cb::readbacks::Copy(nullptr, pool[k], made(), {}), frame});
        }
        l.defer_readback_backs(std::move(backs));
        say(std::format("rbb l{} {}", j, nb));
      } else {
        if (m.below(2) == 0) {
          dump(l, j);
        } else {
          say(std::format("clear l{}", j));
          std::lock_guard lock(l.deferred_mu);
          l.deferred.clear();
        }
      }
    }
    for (usize j = 0; j < lists.size(); ++j) dump(*lists[j], j);
    for (usize j = 0; j < lists.size(); ++j) {
      say(std::format("drop l{}", j));
      lists[j].reset();
    }
    for (auto& k : kept) k.reset();
    say("kept gone");
    pool.clear();
    for (const Copy& c : g_copies) release(c.buffer);
    say("end");
    all += g_out;
    g_out.clear();
    if (all.size() > (usize{1} << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::fwrite(all.data(), 1, all.size(), stdout);
  return 0;
}
