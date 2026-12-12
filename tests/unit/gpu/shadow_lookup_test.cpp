// The lookup of title buffers' host copies (gpu/shadow_lookup.h) with
// stand-ins for the host's buffers; the refdiff mode gpu-shadow-lookup runs it
// against the Rust's lines.
#include <cstdlib>
#include <memory>
#include <vector>

#include "check.h"
#include "larp/gpu/shadow_lookup.h"

using namespace larp;
namespace sh = larp::gpu::shadow;
namespace st = larp::gpu::staging;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

// Host memory the stand-ins hand out, let go at the next fresh().
std::vector<std::unique_ptr<u8[]>> g_memory;
u8* memory(u64 bytes) {
  g_memory.push_back(std::make_unique<u8[]>(static_cast<usize>(bytes)));
  return g_memory.back().get();
}

void fresh() {
  sh::detail::lookup_reset();
  sh::detail::reset();
  sh::detail::copy_reset();
  sh::LookupHooks h;
  h.shared_buffer = [](u64 size) { return sh::Made{std::make_shared<int>(1), memory(size)}; };
  h.uav_buffer = [](u64) -> sh::HostRef { return std::make_shared<int>(2); };
  h.card_ready = [] { return true; };
  h.host_ram_ok = [] { return true; };
  h.may_place = [](u64) { return true; };
  h.long_ago = [](u64, u64, u64) { return true; };
  h.references = [](const sh::HostRef&) { return u32{1}; };
  h.read_title = [](u64, std::span<u8> into) {
    for (u8& b : into) b = 0x5a;
    return true;
  };
  h.owned = [](usize, usize) { return true; };
  h.owned_title_buffer = [](u64, void*, u64) -> sh::HostRef { return std::make_shared<int>(3); };
  sh::set_lookup_hooks(h);
  st::StagingHooks s;
  s.host_upload_buffer = [](u64 bytes, ID3D12Resource** buffer, u8** data) {
    *buffer = nullptr;
    *data = memory(bytes);
    return true;
  };
  st::set_staging_hooks(s);
}

void done() {
  sh::detail::lookup_reset();
  sh::detail::reset();
  sh::detail::copy_reset();
  st::set_staging_hooks({});
  g_memory.clear();
}

}  // namespace

TEST(gpu_shadow_lookup_null_page_ask_gets_none_and_counts) {
  fresh();
  CK(sh::find(0x100, 16) == nullptr);
  CK(sh::null_asks() == 1);
  CK(sh::windows_alive().empty());
  done();
}

TEST(gpu_shadow_lookup_two_asks_in_one_window_share_it) {
  fresh();
  auto h = sh::lookup_hooks();
  h.owned = nullptr;
  sh::set_lookup_hooks(h);
  const sh::ShadowRef a = sh::find(0x1000'0010, 16);
  const sh::ShadowRef b = sh::find(0x1000'1000, 64);
  CK(a != nullptr);
  CK(a == b);
  CK(a->window);
  CK(a->start == 0x1000'0000 && a->len == sh::kWindow);
  CK(sh::windows_alive().size() == 1);
  CK(sh::windows_over(0x1000'0000, 0x1000'0001) == 1);
  done();
}

TEST(gpu_shadow_lookup_let_go_idle_only_what_nothing_names) {
  fresh();
  auto h = sh::lookup_hooks();
  h.owned = nullptr;
  sh::set_lookup_hooks(h);
  sh::ShadowRef held = sh::find(0x2000'0000, 256);
  CK(held != nullptr);
  sh::let_go_idle();
  CK(sh::windows_alive().size() == 1);
  CK(sh::let_go()[0] == 0);
  held.reset();
  sh::let_go_idle();
  CK(sh::windows_alive().empty());
  CK(sh::let_go()[0] == 1 && sh::let_go()[1] == sh::kWindow);
  done();
}

TEST(gpu_shadow_lookup_mirrored_copy_goes_on_the_card) {
  fresh();
  auto h = sh::lookup_hooks();
  h.owned = nullptr;
  sh::set_lookup_hooks(h);
  constexpr u64 kStart = 0x3000'0000, kLen = u64{2} << 20;
  sh::register_buffer(1, kStart, kLen);
  const sh::ShadowRef s = sh::find(kStart + 0x100, 16);
  CK(s != nullptr);
  CK(!s->window);
  CK(s->card != nullptr);
  CK(s->card && s->card->size == kLen);
  CK(sh::counters().card_bytes[0].load() == kLen);
  CK(sh::find(kStart + 0x200, 16) == s);
  done();
}

TEST(gpu_shadow_lookup_owned_upload_queues_one_send) {
  fresh();
  constexpr u64 kStart = 0x4000'0000, kLen = 0x3000;
  sh::register_buffer(1, kStart, kLen);
  const sh::ShadowRef s = sh::find(kStart, 16);
  CK(s != nullptr);
  CK(s->owned_memory);
  CK(!sh::owned_sends_waiting());
  sh::owned_upload(s, sh::Upload::Written);
  CK(sh::owned_sends_waiting());
  const auto sends = sh::owned_sends(1);
  CK(sends.size() == 1);
  CK(sends.size() == 1 && sends[0].copy == s && sends[0].len == kLen);
  CK(sh::owned_uploads()[2] == 1 && sh::owned_uploads()[3] == kLen);
  CK(!sh::owned_sends_waiting());
  done();
}

namespace {
int g_refused = 0;
bool g_host = false;
}  // namespace

// shadow.rs's owned_copy: the title-buffer pool's buffer refused (poolheap::refused) only when there is a host that
// did not make it; with none the Rust's closure returns at `host()?` first.
TEST(gpu_shadow_lookup_owned_pool_refused_only_with_a_host) {
  for (const int hosted : {0, 1, 2}) {
    fresh();
    auto h = sh::lookup_hooks();
    g_refused = 0;
    g_host = hosted == 1;
    h.pool_buffer = [](usize, u64, void** heap, u64* offset) {
      *heap = nullptr;
      *offset = 0;
      return true;
    };
    h.owned_title_buffer = [](u64, void*, u64) -> sh::HostRef { return nullptr; };
    h.pool_refused = [] { ++g_refused; };
    if (hosted != 2) h.host_present = [] { return g_host; };
    sh::set_lookup_hooks(h);
    constexpr u64 kStart = 0x5000'0000, kLen = 0x3000;
    sh::register_buffer(1, kStart, kLen);
    CK(sh::find(kStart, 16) == nullptr);
    // No host: not refused; a host (or no answer, as before): refused once.
    CK(g_refused == (hosted == 0 ? 0 : 1));
    done();
  }
}
