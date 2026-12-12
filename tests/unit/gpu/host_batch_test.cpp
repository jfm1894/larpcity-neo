// host.rs's Batch and HostList::run_deferred (host_batch.cpp, gpu-host-10): refreshes merge per copy into one span,
// flush_one leaves the others pending with the last entry in the flushed one's place, a step that writes title memory
// flushes all first, a planned title buffer copy goes to the card (declared, its card copy noted), a list with nothing
// deferred runs nothing. On stand-ins; the table is put back.
#include "larp/gpu/host_batch.h"

#include <format>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include "check.h"
#include "larp/gpu/host_list.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;
namespace sh = larp::gpu::shadow;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::string g_said;
constexpr usize kBase = 0x5000'0000;
usize id_of(const sh::Shadow& s) { return (reinterpret_cast<usize>(&s) - kBase) / 0x40; }
std::shared_ptr<sh::Shadow> stand(usize id) {
  const auto owner = std::make_shared<int>(0);
  return std::shared_ptr<sh::Shadow>(owner, reinterpret_cast<sh::Shadow*>(kBase + id * 0x40));
}

struct Saved {
  ho::BatchCalls calls = ho::batch_calls();
  Saved() {
    g_said.clear();
    ho::BatchCalls c;
    c.now_us = [] { return u64{0}; };
    c.update = [](sh::Shadow& s, usize a, usize n) {
      g_said += std::format(" u{}:{:#x}+{:#x}", id_of(s), a, n);
      return n;
    };
    c.take_exact = [](sh::Shadow& s, std::span<const std::pair<usize, usize>> r) {
      g_said += std::format(" e{}:{}", id_of(s), r.size());
      return std::array<usize, 3>{r.size(), 0, 0};
    };
    c.writing = [](sh::Shadow& s, usize a, usize) { g_said += std::format(" w{}:{:#x}", id_of(s), a); };
    c.closing = [](sh::Shadow&, usize, usize) {};
    // Copy 0 holds 0x1000.., copy 1 0x2000..; 0x1000 bytes each.
    c.offset_in = [](const sh::Shadow& s, u64 a) -> std::optional<u64> {
      const u64 base = 0x1000 * (id_of(s) + 1);
      if (a >= base && a < base + 0x1000) return a - base;
      return std::nullopt;
    };
    c.carded = [](const sh::Shadow&) { return true; };
    c.unwatched = [](const sh::Shadow&) { return false; };
    c.wide_run = [](std::vector<std::move_only_function<void()>> jobs) {
      g_said += " wide";
      for (auto& j : jobs) j();
    };
    c.copy_mapped = [](u8*, const u8*, usize n, bool) { g_said += std::format(" copy{}", n); };
    c.stepped = [](void (*body)(void*), void* context) { body(context); };
    ho::set_batch_calls(c);
  }
  ~Saved() {
    ho::set_batch_calls(calls);
    ho::late_plan().planned.clear();
    ho::late_plan().card_copies.clear();
  }
};

}  // namespace

TEST(gpu_host_batch_merges_and_flushes_one) {
  const Saved saved;
  const auto a = stand(0);
  const auto b = stand(1);
  const auto c = stand(2);
  ho::Batch batch;
  batch.add(a, 0x1100, 0x10, 0);
  batch.add(b, 0x2000, 0x10, 0);
  batch.add(a, 0x1040, 0x100, 0);
  batch.add_exact(c, 0x3000, 0x8, 0);
  CK(batch.gathered().size() == 3 && batch.gathered()[0].from == 0x1040 && batch.gathered()[0].to == 0x1140);
  batch.flush_one(a);
  CK(g_said == " u0:0x1040+0x100");
  // The last (c) took a's place; b and c are still pending and found.
  CK(batch.gathered().size() == 2 && batch.has(c) && batch.has(b) && !batch.has(a));
  batch.flush_one(c);
  CK(g_said == " u0:0x1040+0x100 e2:1" && batch.has(b));
  batch.flush();
  CK(g_said == " u0:0x1040+0x100 e2:1 u1:0x2000+0x10" && batch.gathered().empty() && !batch.has(b));
}

TEST(gpu_host_batch_run_deferred_steps) {
  const Saved saved;
  const auto a = stand(0);
  const auto b = stand(1);
  ls::HostList list;
  ho::Batch batch;
  CK(!list.run_deferred(batch) && g_said.empty());
  {
    const std::lock_guard lock(list.deferred_mu);
    ho::Step refresh;
    refresh.kind = ho::Step::Kind::Refresh;
    refresh.copy = a;
    refresh.src = 0x1000;
    refresh.len = 0x20;
    list.deferred.copies.push_back(std::move(refresh));
    ho::Step copy;
    copy.kind = ho::Step::Kind::Copy;
    copy.dst = 0x2100;
    copy.src = 0x1100;
    copy.len = 0x40;
    list.deferred.copies.push_back(std::move(copy));
    ho::Step plain;
    plain.kind = ho::Step::Kind::Copy;
    plain.len = 7;
    list.deferred.copies.push_back(std::move(plain));
    ho::Planned plan;
    plan.kind = ho::Planned::Kind::Copy;
    plan.source = a;
    plan.dest = b;
    ho::late_plan().planned.emplace(reinterpret_cast<usize>(&list.deferred.copies[1]), std::move(plan));
  }
  CK(list.run_deferred(batch));
  // The planned copy: b's range flushed alone and declared written; the plain copy flushes a's refresh first.
  CK(g_said == " u1:0x2100+0x40 w1:0x2100 u0:0x1000+0x140 copy7");
  {
    const std::lock_guard lock(list.card_declared_mu);
    CK(list.card_declared.size() == 1 && std::get<1>(list.card_declared[0]) == 0x2100);
  }
  CK(ho::late_plan().card_copies.size() == 1 && ho::late_plan().card_copies[0].from == 0x100 &&
     ho::late_plan().card_copies[0].to == 0x100 && ho::late_plan().card_copies[0].len == 0x40);
}
