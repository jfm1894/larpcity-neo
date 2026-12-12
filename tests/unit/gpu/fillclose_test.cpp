// fillclose.rs's AtClose (gpu/fillclose.h, gpu-mods-a-5): only a FillTable fill whose source is in the transient
// pool is held; run copies the held fills in order, each inside a safecopy step, and empties them; reuse lets a
// capacity past kKeepBytes go and keeps a smaller one; install() fills BatchCalls at_close_empty/at_close_run and
// HostListCalls::deferred_at_close from the Deferred's at_close and keeps the other entries; the Deferred's clear
// and empty see it. On stand-ins; every table is put back. The refdiff mode gpu-fillclose runs AtClose against the
// Rust's lines.
#include "larp/gpu/fillclose.h"

#include <cstring>
#include <mutex>
#include <string>

#include "check.h"
#include "larp/gpu/host_batch.h"
#include "larp/gpu/host_list.h"

using namespace larp;
namespace fc = larp::gpu::fillclose;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::string g_said;
usize g_pool_at = 0;
usize g_pool_len = 0;

struct Saved {
  fc::FillcloseCalls calls = fc::fillclose_calls();
  ho::BatchCalls batch = ho::batch_calls();
  ho::HostListCalls lists = ho::host_list_calls();
  Saved() {
    g_said.clear();
    fc::FillcloseCalls c;
    c.in_execute_read = [](usize at, usize len) { return at >= g_pool_at && at + len <= g_pool_at + g_pool_len; };
    c.stepped = [](void (*body)(void*), void* context) {
      g_said += " (";
      body(context);
      g_said += " )";
    };
    c.copy_mapped = [](u8* dst, const u8* src, usize len, bool title_dst) {
      g_said += title_dst ? " t" : " c";
      std::memcpy(dst, src, len);
    };
    fc::set_fillclose_calls(c);
  }
  ~Saved() {
    fc::set_fillclose_calls(calls);
    ho::set_batch_calls(batch);
    ho::set_host_list_calls(lists);
  }
  Saved(const Saved&) = delete;
  Saved& operator=(const Saved&) = delete;
};

}  // namespace

TEST(gpu_fillclose_holds_pool_table_fills_and_runs_them) {
  const Saved saved;
  u8 pool[64];
  u8 other[16];
  u8 scratch[64] = {};
  for (int i = 0; i < 64; ++i) pool[i] = static_cast<u8>(i + 1);
  for (int i = 0; i < 16; ++i) other[i] = 0xEE;
  g_pool_at = reinterpret_cast<usize>(pool);
  g_pool_len = sizeof(pool);
  const auto at = [](const void* p) { return reinterpret_cast<usize>(p); };
  fc::AtClose a;
  CK(a.is_empty());
  CK(!a.hold(at(scratch), at(pool), 16, ls::StepFrom::FillRoot));
  CK(!a.hold(at(scratch), at(other), 16, ls::StepFrom::FillTable));
  CK(!a.hold(at(scratch), at(pool) + 60, 16, ls::StepFrom::FillTable));
  CK(a.is_empty());
  CK(a.hold(at(scratch), at(pool) + 16, 16, ls::StepFrom::FillTable));
  CK(a.hold(at(scratch) + 32, at(pool), 8, ls::StepFrom::FillTable));
  CK(!a.is_empty() && a.fills().size() == 2 && a.fills()[1].len == 8);
  a.run(true);
  CK(a.is_empty() && g_said == " ( c ) ( c )");
  CK(scratch[0] == 17 && scratch[15] == 32 && scratch[16] == 0 && scratch[32] == 1 && scratch[39] == 8 &&
     scratch[40] == 0);
  g_said.clear();
  a.run(false);
  CK(g_said.empty());
}

TEST(gpu_fillclose_reuse_keeps_capacity_up_to_keep_bytes) {
  const Saved saved;
  g_pool_at = 0x1000;
  g_pool_len = usize{1} << 30;
  fc::AtClose a;
  for (usize i = 0; i < 100; ++i) CK(a.hold(i * 64, 0x1000 + i * 16, 16, ls::StepFrom::FillTable));
  const usize small = a.fills().capacity();
  a.reuse();
  CK(a.is_empty() && a.fills().capacity() == small);
  const usize many = fc::kKeepBytes / sizeof(fc::Fill) + 1;
  for (usize i = 0; i < many; ++i) (void)a.hold(i * 64, 0x1000 + i * 16, 16, ls::StepFrom::FillTable);
  CK(a.fills().size() == many && a.fills().capacity() > fc::kKeepBytes / sizeof(fc::Fill));
  a.reuse();
  CK(a.is_empty() && a.fills().capacity() == 0);
}

TEST(gpu_fillclose_install_fills_the_deferreds_entries) {
  const Saved saved;
  ho::BatchCalls b = ho::batch_calls();
  b.at_close_empty = nullptr;
  b.at_close_run = nullptr;
  ho::set_batch_calls(b);
  ho::HostListCalls h = ho::host_list_calls();
  h.deferred_at_close = nullptr;
  ho::set_host_list_calls(h);
  const auto copy_mapped = ho::batch_calls().copy_mapped;
  const auto scratch_reset = ho::host_list_calls().scratch_reset;
  fc::install();
  CK(ho::batch_calls().at_close_empty != nullptr && ho::batch_calls().at_close_run != nullptr);
  CK(ho::host_list_calls().deferred_at_close != nullptr);
  CK(ho::batch_calls().copy_mapped == copy_mapped && ho::host_list_calls().scratch_reset == scratch_reset);
  u8 pool[32];
  u8 scratch[32] = {};
  for (int i = 0; i < 32; ++i) pool[i] = static_cast<u8>(0x40 + i);
  g_pool_at = reinterpret_cast<usize>(pool);
  g_pool_len = sizeof(pool);
  ls::HostList list;
  {
    const std::lock_guard lock(list.deferred_mu);
    CK(ho::batch_calls().at_close_empty(list) && list.deferred.empty());
    CK(list.deferred.at_close.hold(reinterpret_cast<usize>(scratch), reinterpret_cast<usize>(pool), 4,
                                   ls::StepFrom::FillTable));
    CK(!ho::batch_calls().at_close_empty(list) && !list.deferred.empty());
    ho::host_list_calls().deferred_at_close(list);
    CK(ho::batch_calls().at_close_empty(list) && scratch[0] == 0x40 && scratch[3] == 0x43 && scratch[4] == 0);
    CK(list.deferred.at_close.hold(reinterpret_cast<usize>(scratch) + 8, reinterpret_cast<usize>(pool) + 8, 4,
                                   ls::StepFrom::FillTable));
    ho::batch_calls().at_close_run(list, false);
    CK(ho::batch_calls().at_close_empty(list) && scratch[8] == 0x48);
    CK(list.deferred.at_close.hold(reinterpret_cast<usize>(scratch), reinterpret_cast<usize>(pool), 4,
                                   ls::StepFrom::FillTable));
    list.deferred.clear();
    CK(list.deferred.at_close.is_empty() && list.deferred.empty());
  }
  CK(g_said == " ( c ) ( c )");
}
