// host.rs's HostList card constants, defer_fill and copyback's parts of the Deferred (host_backs.cpp, gpu-host-9b2):
// the card constants' buffer made once, its room, its reset and its release after the Deferred's contents; a fill
// held for the close or a step; fill_backs_hooks()'s wiring. Every table set is put back.
#include "larp/gpu/host_backs.h"

#include <format>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/copyback.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/fillclose.h"
#include "larp/gpu/host_defer.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_scratch.h"
#include "larp/gpu/list.h"
#include "larp/gpu/shadow_copy.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;
namespace sh = larp::gpu::shadow;
namespace cb = larp::gpu::copyback;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Box {
  int id;
  int refs;
};
std::string g_said;
int g_boxes = 0;
Box* box(void* p) { return static_cast<Box*>(p); }
ID3D12Resource* made() { return reinterpret_cast<ID3D12Resource*>(new Box{++g_boxes, 1}); }
void let_go(void* p) {
  Box* b = box(p);
  b->refs -= 1;
  if (b->refs == 0) {
    g_said += std::format(" free{}", b->id);
    delete b;
  }
}

// One host copy at 0x1000 of 4096 bytes, its buffer a box.
ID3D12Resource* g_copy_buffer = nullptr;

void install() {
  g_said.clear();
  g_boxes = 0;
  ho::ScratchCalls c;
  c.add_ref = [](ID3D12Resource* r) { box(r)->refs += 1; };
  c.release = [](ID3D12Resource* r) { let_go(r); };
  ho::set_scratch_calls(c);
  ho::BacksCalls b;
  b.pieces_readable = [](u64 at, u64) { return at; };
  b.host = []() { return reinterpret_cast<ho::Host*>(usize{0x10}); };
  b.constants_buffer = [](ho::Host*, u64) { return made(); };
  b.offset_in = [](const sh::Shadow&, u64 a) -> std::optional<u64> {
    return a >= 0x1000 && a < 0x2000 ? std::optional<u64>(a - 0x1000) : std::nullopt;
  };
  b.left = [](const sh::Shadow&, u64 a) -> u64 { return a < 0x2000 ? 0x2000 - a : 0; };
  b.shadow_buffer = [](const sh::Shadow&) { return g_copy_buffer; };
  b.gpu_address = [](ID3D12Resource*) { return u64{0x100000}; };
  ho::set_backs_calls(b);
  ho::HostListCalls h;
  h.resource_barrier = [](ID3D12GraphicsCommandList*, std::span<const ho::Transition> t) {
    g_said += std::format(" t{:x}>{:x}", t[0].before, t[0].after);
  };
  h.uav_barrier = [](ID3D12GraphicsCommandList*) { g_said += " uav"; };
  h.copy_buffer_region = [](ID3D12GraphicsCommandList*, ID3D12Resource*, u64 at, ID3D12Resource*, u64 from, u64 n) {
    g_said += std::format(" copy{}:{}:{}", at, from, n);
  };
  ho::set_host_list_calls(h);
  cb::readbacks::ReadbacksCalls r = cb::readbacks::readbacks_calls();
  r.release = [](ID3D12Resource* x) { let_go(x); };
  cb::readbacks::set_readbacks_calls(r);
}
void restore(const cb::readbacks::ReadbacksCalls& saved) {
  ho::set_scratch_calls(ho::ScratchCalls{});
  ho::set_backs_calls(ho::BacksCalls{});
  ho::set_host_list_calls(ho::HostListCalls{});
  cb::readbacks::set_readbacks_calls(saved);
}

std::shared_ptr<sh::Shadow> copy_at(const std::shared_ptr<int>& owner, usize at) {
  return std::shared_ptr<sh::Shadow>(owner, reinterpret_cast<sh::Shadow*>(at));
}

}  // namespace

TEST(gpu_host_backs_padded_table_constants) {
  const auto saved = cb::readbacks::readbacks_calls();
  install();
  auto* source = made();
  {
    ls::HostList l;
    // A list upload of zeros, already reserved. Only the first 12 bytes
    // may come from the raw view, even when more bytes follow it.
    l.padding_zeros_ = ls::ScratchPlace{nullptr, 256, 0, nullptr};
    CK(l.padded_constants(source, 48, 12, 32) == 0x100000);
    CK(g_said == " uav copy0:48:12 copy12:256:20 t400>c1");
    g_said.clear();
    CK(l.padded_constants(source, 48, 12, 65536) == 0x100100);
    CK(g_said == " tc1>400 uav copy256:48:12 copy268:256:65524 t400>c1");
    l.card_constants_reset();
    CK(l.padded_.empty() && !l.padding_zeros_);
  }
  let_go(source);
  restore(saved);
}

TEST(gpu_host_backs_card_constants) {
  const cb::readbacks::ReadbacksCalls saved = cb::readbacks::readbacks_calls();
  install();
  g_copy_buffer = made();
  const auto owner = std::make_shared<int>(0);
  const auto copy = copy_at(owner, 0x5000'0040);
  {
    ls::HostList l;
    // The first: the buffer made, no transition to the copy state; its GPU address plus 0.
    CK(l.card_constants(*copy, 0x1000, 100) == std::optional<u64>(0x100000));
    CK(g_said == " uav copy0:0:100 t400>c1");
    g_said.clear();
    // The second: on 256 bytes, from the read state first.
    const auto at = l.card_constants_at(*copy, 0x1100, 300);
    CK(at.has_value() && at->second == 256);
    CK(g_said == " tc1>400 uav copy256:256:300 t400>c1");
    let_go(at->first);
    // Outside the copy, past its end, nothing: none, nothing recorded.
    g_said.clear();
    CK(!l.card_constants(*copy, 0x2000, 4) && !l.card_constants(*copy, 0x1ff0, 32) && !l.card_constants(*copy, 0x1000, 0));
    CK(g_said.empty());
    // The reset: from the start, not in the read state.
    l.card_constants_reset();
    CK(l.card_constants(*copy, 0x1000, 16) == std::optional<u64>(0x100000));
    CK(g_said == " uav copy0:0:16 t400>c1");
    {
      std::lock_guard lock(l.card_reads_mu);
      CK(l.card_reads.size() == 3 && std::get<1>(l.card_reads[1]) == 0x1100 && std::get<2>(l.card_reads[1]) == 0x122c);
    }
    // A readback copy behind: let go with the Deferred, before the constants' buffer (box 2).
    std::vector<cb::readbacks::Back> backs;
    backs.push_back(cb::readbacks::Back{cb::readbacks::Copy(nullptr, copy, made(), {}), 7});
    l.defer_readback_backs(std::move(backs));
    g_said.clear();
  }
  CK(g_said == " free3 free2");
  let_go(g_copy_buffer);
  restore(saved);
}

TEST(gpu_host_backs_defer_fill_and_readbacks) {
  const cb::readbacks::ReadbacksCalls saved = cb::readbacks::readbacks_calls();
  install();
  gpu::fillclose::FillcloseCalls f;
  f.in_execute_read = [](usize at, usize) { return at >= 0x2000'0000 && at < 0x3000'0000; };
  gpu::fillclose::set_fillclose_calls(f);
  const auto owner = std::make_shared<int>(0);
  const auto a = copy_at(owner, 0x5000'0040);
  const auto b = copy_at(owner, 0x5000'0080);
  {
    ls::HostList l;
    // A table's fill from the execute-read pool: held for the close; else (another source or maker) a step.
    l.defer_fill(reinterpret_cast<u8*>(0x9000), reinterpret_cast<const u8*>(0x2000'0100), 64, ls::StepFrom::FillTable);
    l.defer_fill(reinterpret_cast<u8*>(0x9040), reinterpret_cast<const u8*>(0x4000'0100), 64, ls::StepFrom::FillTable);
    l.defer_fill(reinterpret_cast<u8*>(0x9080), reinterpret_cast<const u8*>(0x2000'0100), 64, ls::StepFrom::FillRoot);
    {
      std::lock_guard lock(l.deferred_mu);
      CK(l.deferred.at_close.fills().size() == 1 && l.deferred.copies.size() == 2);
      CK(l.deferred.copies[0].kind == ho::Step::Kind::Fill && l.deferred.copies[1].dst == 0x9080);
    }
    // Readback ranges: grouped by copy, joined, an empty one skipped.
    l.note_readback(a, 0x100, 0x10);
    l.note_readback(b, 0x200, 0x10);
    l.note_readback(a, 0x110, 0x10);
    l.note_readback(a, 0x300, 0);
    const std::vector<cb::readbacks::Writes> w = l.readback_writes();
    CK(w.size() == 2 && w[0].shadow == a && w[0].ranges.size() == 1 && w[0].ranges[0].second == 0x120);
    std::lock_guard lock(l.deferred_mu);
    l.deferred.clear();
    CK(l.deferred.readbacks.empty() && l.deferred.at_close.is_empty() && l.deferred.copies.empty());
  }
  gpu::fillclose::set_fillclose_calls(gpu::fillclose::FillcloseCalls{});
  restore(saved);
}

TEST(gpu_host_backs_fill_backs_hooks) {
  const gpu::draw::DrawHooks draw_saved = gpu::draw::draw_hooks();
  const ls::ListHooks list_saved = ls::list_hooks();
  const sh::CopyHooks copy_saved = sh::copy_hooks();
  const cb::readbacks::ReadbacksCalls readbacks_saved = cb::readbacks::readbacks_calls();
  const cb::CopiesCalls copies_saved = cb::copies_calls();
  ho::fill_backs_hooks();
  const gpu::draw::DrawHooks d = gpu::draw::draw_hooks();
  const ls::ListHooks l = ls::list_hooks();
  const sh::CopyHooks s = sh::copy_hooks();
  const cb::readbacks::ReadbacksCalls r = cb::readbacks::readbacks_calls();
  const cb::CopiesCalls c = cb::copies_calls();
  CK(d.host_list_defer_fill != nullptr && d.host_list_card_constants != nullptr &&
     d.host_list_card_constants_at != nullptr && l.host_list_defer_fill != nullptr && s.note_readback != nullptr &&
     r.readback_writes != nullptr && r.defer_backs != nullptr && c.defer_texture_backs != nullptr);
  // The others kept.
  CK(d.host_list_scratch == draw_saved.host_list_scratch && l.host_list_defer_copy == list_saved.host_list_defer_copy &&
     s.hold_copy == copy_saved.hold_copy && r.release == readbacks_saved.release);
  // The entries reach the list.
  {
    const auto owner = std::make_shared<int>(0);
    const auto a = copy_at(owner, 0x5000'0040);
    ls::HostList h;
    s.note_readback(&h, a, 0x40, 8);
    CK(r.readback_writes(&h).size() == 1);
    std::vector<cb::Back> backs(1);
    c.defer_texture_backs(h, std::move(backs));
    std::lock_guard lock(h.deferred_mu);
    CK(h.deferred.texture_backs.size() == 1);
  }
  gpu::draw::set_draw_hooks(draw_saved);
  ls::set_list_hooks(list_saved);
  sh::set_copy_hooks(copy_saved);
  cb::readbacks::set_readbacks_calls(readbacks_saved);
  cb::set_copies_calls(copies_saved);
}
