// texture.rs without alias (gpu/texture.h, gpu-mods-a-3): host_written notes
// where a texture the host wrote lies only the first time and only with
// memory and a size; placed_in_host_written finds the texture whose memory
// holds an address and says the first 200; forget drops a released texture's
// entries; readable asks the kernel in batches of 256 pages and reads a page
// not in the working set, stopping at the first missing with `all`; committed
// on memory of ours and on a reserved page. The refdiff mode gpu-texture runs
// these against the Rust's lines.
#include <windows.h>

#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/texture.h"

using namespace larp;
namespace tx = larp::gpu::texture;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Asks {
  bool fresh = true;
  const u8* at = reinterpret_cast<const u8*>(usize{0x10000});
  std::optional<u64> bytes = 0x8000;
  int memory_asked = 0, said = 0;
  bool memory = true;
  bool note_host_written(tx::This) { return fresh; }
  std::optional<std::pair<const u8*, tx::Words>> texture_memory(tx::This) {
    ++memory_asked;
    if (!memory) return std::nullopt;
    tx::Words w{};
    w[4] = 64;
    w[6] = 32;
    w[7] = 0x10001;
    w[8] = 28;
    return std::pair(at, w);
  }
  std::optional<u64> placed_bytes(const tx::Words&) { return bytes; }
  void say(u64, const tx::Words&, u64, const tx::WrittenAt&) { ++said; }
};

tx::This as_this(usize r) { return reinterpret_cast<tx::This>(r); }

// Pages: valid where `in_set`, readable through the kernel where `there`.
struct Pages {
  std::vector<bool> in_set, there;
  bool answers = true;
  std::vector<usize> batches;
  int reads = 0;
  bool query(const usize* addresses, u64* flags, usize n) {
    batches.push_back(n);
    for (usize i = 0; i < n; ++i) flags[i] = in_set[addresses[i] / tx::kKernelPage] ? 3 : 2;
    return answers;
  }
  bool read_byte(usize address) {
    ++reads;
    return there[address / tx::kKernelPage];
  }
};

}  // namespace

TEST(texture_host_written_and_placed) {
  tx::Held h;
  {
    Asks a;
    a.fresh = false;
    tx::host_written_by(a, h, as_this(1));
    CK(a.memory_asked == 0 && h.written.empty());
  }
  {
    Asks a;
    a.bytes = std::nullopt;
    tx::host_written_by(a, h, as_this(1));
    a.bytes = 0x8000;
    a.at = nullptr;
    tx::host_written_by(a, h, as_this(1));
    a.memory = false;
    tx::host_written_by(a, h, as_this(1));
    CK(a.memory_asked == 3 && h.written.empty());
  }
  Asks a;
  tx::host_written_by(a, h, as_this(7));
  CK(h.written.size() == 1);
  const tx::WrittenAt& d = h.written.at(0x10000);
  CK(d.bytes == 0x8000 && d.width == 64 && d.height == 32 && d.layers_levels == 0x10001 && d.format == 28 &&
     d.resource == 7);
  const tx::Words desc{};
  tx::placed_in_host_written_by(a, h, 0xFFFF, desc);
  tx::placed_in_host_written_by(a, h, 0x18000, desc);
  CK(a.said == 0);
  tx::placed_in_host_written_by(a, h, 0x10000, desc);
  tx::placed_in_host_written_by(a, h, 0x17FFF, desc);
  CK(a.said == 2);
  h.said = 199;
  tx::placed_in_host_written_by(a, h, 0x10000, desc);
  tx::placed_in_host_written_by(a, h, 0x10000, desc);
  CK(a.said == 3 && h.said == 201);
  tx::forget_by(h, 8);
  CK(h.written.size() == 1);
  h.through.emplace(7, nullptr);
  tx::forget_by(h, 7);
  CK(h.written.empty() && h.through.empty());
}

TEST(texture_readable) {
  Pages p;
  p.in_set.assign(1024, true);
  p.there.assign(1024, true);
  // 600 pages from page 3: three questions, no reads.
  auto [there, of] = tx::readable_by(p, 3 * tx::kKernelPage + 5, 600 * tx::kKernelPage - 10, true);
  CK(there == 600 && of == 600 && (p.batches == std::vector<usize>{256, 256, 88}) && p.reads == 0);
  // Not in the set: read; missing: with `all` it stops there.
  p.batches.clear();
  p.in_set[10] = false;
  p.in_set[11] = false;
  p.there[11] = false;
  p.in_set[12] = false;
  p.there[12] = false;
  std::tie(there, of) = tx::readable_by(p, 0, 20 * tx::kKernelPage, true);
  CK(there == 11 && of == 20 && p.reads == 2);
  std::tie(there, of) = tx::readable_by(p, 0, 20 * tx::kKernelPage, false);
  CK(there == 18 && of == 20 && p.reads == 5);
  // The kernel did not answer: every page is read.
  p.answers = false;
  p.reads = 0;
  CK(tx::committed_by(p, reinterpret_cast<const u8*>(usize{0}), 5 * tx::kKernelPage) && p.reads == 5);
  CK(tx::committed_by(p, nullptr, 0) && p.reads == 5);
  CK(!tx::committed_by(p, reinterpret_cast<const u8*>(usize{12 * tx::kKernelPage}), 1));
}

TEST(texture_committed_real) {
  std::vector<u8> ours(3 * 4096, 1);
  CK(tx::committed(ours.data(), ours.size()));
  CK(tx::committed(ours.data(), 0));
  void* gone = VirtualAlloc(nullptr, 4096, MEM_RESERVE, PAGE_NOACCESS);
  CK(gone != nullptr);
  CK(!tx::committed(static_cast<const u8*>(gone), 16));
  VirtualFree(gone, 0, MEM_RELEASE);
}
