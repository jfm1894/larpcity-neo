// The entries of every hook table of the C++ GPU layer still null after gpu::switch_on (gpu/switch_on.h), so that
// none is missed. A process of its own (larp_switch_test). The tables are structs of function pointers alone; an
// entry's name is read from the header the table is in, so an entry added to a table is seen with no change here
// (a new table gets a line in the list below). An entry that is null on purpose has a line, with the reason, in
// kOnPurpose. The test prints the rest and passes; with LARP_SWITCH_NULLS=strict it fails on any.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"
#include "larp/gpu/shadow_table.h"
#include "larp/gpu/shader_replace.h"
#include "larp/gpu/switch_on.h"

// host_memory.h's struct and host_adapter.h's alias have one name; no file but this one takes both.
#define MemoryInfo RegionMemoryInfo
#include "larp/gpu/host_memory.h"
#undef MemoryInfo

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "check.h"
#include "larp/gpu/allocators.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/bvh.h"
#include "larp/gpu/capture.h"
#include "larp/gpu/cardmem.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/copyback.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/dlss.h"
#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/draw_lists.h"
#include "larp/gpu/fence.h"
#include "larp/gpu/fillclose.h"
#include "larp/gpu/formatviews.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/fsr.h"
#include "larp/gpu/fsrfg.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/heaps.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_adapter.h"
#include "larp/gpu/host_backs.h"
#include "larp/gpu/host_batch.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_cardwork.h"
#include "larp/gpu/host_clock.h"
#include "larp/gpu/host_defer.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_execute.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_gone.h"
#include "larp/gpu/host_land.h"
#include "larp/gpu/host_late.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_lists.h"
#include "larp/gpu/host_meter.h"
#include "larp/gpu/host_order.h"
#include "larp/gpu/host_pix.h"
#include "larp/gpu/host_plan.h"
#include "larp/gpu/host_planes.h"
#include "larp/gpu/host_present.h"
#include "larp/gpu/host_relay.h"
#include "larp/gpu/host_relayback.h"
#include "larp/gpu/host_relayland.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/host_scratch.h"
#include "larp/gpu/host_sends.h"
#include "larp/gpu/host_settle.h"
#include "larp/gpu/host_show.h"
#include "larp/gpu/host_texsends.h"
#include "larp/gpu/host_touch.h"
#include "larp/gpu/host_window.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/hudless.h"
#include "larp/gpu/list.h"
#include "larp/gpu/memory.h"
#include "larp/gpu/mips.h"
#include "larp/gpu/mvfg.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/neo_blobs.h"
#include "larp/gpu/neo_card.h"
#include "larp/gpu/object.h"
#include "larp/gpu/ownedslab.h"
#include "larp/gpu/pager.h"
#include "larp/gpu/pieces.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/pix.h"
#include "larp/gpu/poolheap.h"
#include "larp/gpu/present_hooks.h"
#include "larp/gpu/query_record.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/rt.h"
#include "larp/gpu/rt_jobs.h"
#include "larp/gpu/rt_map.h"
#include "larp/gpu/rt_memory.h"
#include "larp/gpu/rt_ready.h"
#include "larp/gpu/rt_record.h"
#include "larp/gpu/rt_show.h"
#include "larp/gpu/safecopy.h"
#include "larp/gpu/shader_cache.h"
#include "larp/gpu/sharpen.h"
#include "larp/gpu/slfg.h"
#include "larp/gpu/slotfree.h"
#include "larp/gpu/sparse.h"
#include "larp/gpu/staging.h"
#include "larp/gpu/streamed.h"
#include "larp/gpu/tablefill.h"
#include "larp/gpu/texevents.h"
#include "larp/gpu/texheap.h"
#include "larp/gpu/texture.h"
#include "larp/gpu/titleviews.h"
#include "larp/gpu/watch.h"
#include "larp/gpu/wcdemand.h"
#include "larp/gpu/wcheap.h"
#include "larp/hle/gpu_hooks.h"

using namespace larp;
namespace lg = larp::gpu;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

// Every table: its header, its namespace, the struct, the function that gives it.
#define SWITCH_TABLES(X) \
  X("gpu/allocators.h", lg::allocators, AllocatorsHooks, allocators_hooks)                      \
  X("gpu/barriers.h", lg::barriers, BarriersHooks, barriers_hooks)                              \
  X("gpu/bvh.h", lg::bvh, BvhCalls, bvh_calls)                                                  \
  X("gpu/capture.h", lg::capture, CaptureCalls, capture_calls)                                  \
  X("gpu/cardmem.h", lg::cardmem, CardmemHooks, cardmem_hooks)                                  \
  X("gpu/cardzones.h", lg::cardzones, CardzonesCalls, cardzones_calls)                          \
  X("gpu/copyback.h", lg::copyback, CopybackCalls, copyback_calls)                              \
  X("gpu/copyback.h", lg::copyback::readbacks, ReadbacksCalls, readbacks_calls)                 \
  X("gpu/copyback.h", lg::copyback, CopiesCalls, copies_calls)                                  \
  X("gpu/descriptor.h", lg::descriptor, DescriptorHooks, descriptor_hooks)                      \
  X("gpu/descriptor_host.h", lg::descriptor::host, HostHooks, host_hooks)                       \
  X("gpu/descriptor_stage.h", lg::descriptor::stage, StageHooks, stage_hooks)                   \
  X("gpu/dlss.h", lg::dlss, DlssCalls, dlss_calls)                                              \
  X("gpu/dlss_ngx.h", lg::dlss, NgxCalls, ngx_calls)                                            \
  X("gpu/dlssfg.h", lg::dlssfg, DlssfgCalls, dlssfg_calls)                                      \
  X("gpu/draw.h", lg::draw, DrawHooks, draw_hooks)                                              \
  X("gpu/draw_lists.h", lg::draw, ListsHooks, lists_hooks)                                      \
  X("gpu/fence.h", lg::fence, FenceHooks, fence_hooks)                                          \
  X("gpu/fillclose.h", lg::fillclose, FillcloseCalls, fillclose_calls)                          \
  X("gpu/formatviews.h", lg::formatviews, FormatviewsCalls, formatviews_calls)                  \
  X("gpu/frame.h", lg::frame, FrameHooks, frame_hooks)                                          \
  X("gpu/fsr.h", lg::fsr, FsrCalls, fsr_calls)                                                  \
  X("gpu/fsrfg.h", lg::fsrfg, FsrfgCalls, fsrfg_calls)                                          \
  X("gpu/heapfeed.h", lg::heapfeed, HeapfeedHooks, heapfeed_hooks)                              \
  X("gpu/heaps.h", lg::heaps, HeapsHooks, heaps_hooks)                                          \
  X("gpu/host.h", lg::host, CreateCalls, create_calls)                                          \
  X("gpu/host_adapter.h", lg::host, AdapterCalls, adapter_calls)                                \
  X("gpu/host_backs.h", lg::host, BacksCalls, backs_calls)                                      \
  X("gpu/host_batch.h", lg::host, BatchCalls, batch_calls)                                      \
  X("gpu/host_buffers.h", lg::host, BufferCalls, buffer_calls)                                  \
  X("gpu/host_cardwork.h", lg::host, CardCalls, card_calls)                                     \
  X("gpu/host_clock.h", lg::host, ClockCalls, clock_calls)                                      \
  X("gpu/host_defer.h", lg::host, DeferCalls, defer_calls)                                      \
  X("gpu/host_device.h", lg::host, DeviceCalls, device_calls)                                   \
  X("gpu/host_execute.h", lg::host, ExecuteCalls, execute_calls)                                \
  X("gpu/host_flights.h", lg::host, FlightCalls, flight_calls)                                  \
  X("gpu/host_gone.h", lg::host, GoneCalls, gone_calls)                                         \
  X("gpu/host_land.h", lg::host, LandCalls, land_calls)                                         \
  X("gpu/host_late.h", lg::host, LateCalls, late_calls)                                         \
  X("gpu/host_list.h", lg::host, HostListCalls, host_list_calls)                                \
  X("gpu/host_lists.h", lg::host, ListsCalls, lists_calls)                                      \
  X("gpu/host_memory.h", lg::host, MemoryCalls, memory_calls)                                   \
  X("gpu/host_meter.h", lg::host, MeterCalls, meter_calls)                                      \
  X("gpu/host_order.h", lg::host, OrderCalls, order_calls)                                      \
  X("gpu/host_pix.h", lg::host, PixQueueCalls, pix_queue_calls)                                 \
  X("gpu/host_plan.h", lg::host, PlanCalls, plan_calls)                                         \
  X("gpu/host_planes.h", lg::host, PlanesCalls, planes_calls)                                   \
  X("gpu/host_present.h", lg::host, PresentCalls, present_calls)                                \
  X("gpu/host_relay.h", lg::host, RelayCalls, relay_calls)                                      \
  X("gpu/host_relayback.h", lg::host, RelayBackCalls, relay_back_calls)                         \
  X("gpu/host_relayland.h", lg::host, RelayLandCalls, relay_land_calls)                         \
  X("gpu/host_report.h", lg::host, ReportHooks, report_hooks)                                   \
  X("gpu/host_retire.h", lg::host, GoneHooks, gone_hooks)                                       \
  X("gpu/host_scratch.h", lg::host, ScratchCalls, scratch_calls)                                \
  X("gpu/host_sends.h", lg::host, SendCalls, send_calls)                                        \
  X("gpu/host_settle.h", lg::host, SettleCalls, settle_calls)                                   \
  X("gpu/host_show.h", lg::host, ShowCalls, show_calls)                                         \
  X("gpu/host_texsends.h", lg::host, TexSendCalls, texsend_calls)                               \
  X("gpu/host_touch.h", lg::host, TouchCalls, touch_calls)                                      \
  X("gpu/host_window.h", lg::host, WindowCalls, window_calls)                                   \
  X("gpu/hostmem.h", lg::hostmem, HostmemHooks, hostmem_hooks)                                  \
  X("gpu/hudless.h", lg::hudless, HudlessHooks, hudless_hooks)                                  \
  X("gpu/list.h", lg::list, ListHooks, list_hooks)                                              \
  X("gpu/memory.h", lg::memory, MemoryCalls, memory_calls)                                      \
  X("gpu/mips.h", lg::mips, MipsHooks, mips_hooks)                                              \
  X("gpu/mvfg.h", lg::mvfg, MvfgCalls, mvfg_calls)                                              \
  X("gpu/neo.h", lg::neo, NeoCalls, neo_calls)                                                  \
  X("gpu/neo_blobs.h", lg::neo::blobs, BlobsCalls, blobs_calls)                                 \
  X("gpu/neo_card.h", lg::neo::card, CardCalls, card_calls)                                     \
  X("gpu/object.h", lg::object, ObjectHooks, object_hooks)                                      \
  X("gpu/ownedslab.h", lg::ownedslab, OwnedslabHooks, ownedslab_hooks)                          \
  X("gpu/pager.h", lg::pager, PagerHooks, pager_hooks)                                          \
  X("gpu/pieces.h", lg::pieces, PiecesCalls, pieces_calls)                                      \
  X("gpu/pipeline.h", lg::pipeline, PipelineHooks, pipeline_hooks)                              \
  X("gpu/pix.h", lg::pix, PixHooks, pix_hooks)                                                  \
  X("gpu/poolheap.h", lg::poolheap, PoolheapHooks, poolheap_hooks)                              \
  X("gpu/present_hooks.h", lg::present, PresentHooks, present_hooks)                            \
  X("gpu/query_record.h", lg::query, RecordCalls, record_calls)                                 \
  X("gpu/queue.h", lg::queue, QueueHooks, queue_hooks)                                          \
  X("gpu/regions.h", lg::regions, RegionsHooks, regions_hooks)                                  \
  X("gpu/resource.h", lg::resource, ResourceHooks, resource_hooks)                              \
  X("gpu/rt.h", lg::rt, RtCalls, rt_calls)                                                      \
  X("gpu/rt_jobs.h", lg::rt, JobCalls, job_calls)                                               \
  X("gpu/rt_map.h", lg::rt, MapCalls, map_calls)                                                \
  X("gpu/rt_memory.h", lg::rt, PoolCalls, pool_calls)                                           \
  X("gpu/rt_ready.h", lg::rt, ReadyCalls, ready_calls)                                          \
  X("gpu/rt_record.h", lg::rt, RecordCalls, record_calls)                                       \
  X("gpu/rt_show.h", lg::rt, ShowCalls, show_calls)                                             \
  X("gpu/safecopy.h", lg::safecopy, SafecopyHooks, safecopy_hooks)                              \
  X("gpu/shader_cache.h", lg::shader_cache, TranslatorHooks, translator_hooks)                  \
  X("gpu/shader_replace.h", lg::shader_replace, ReplaceCalls, replace_calls)                    \
  X("gpu/shadow_copy.h", lg::shadow, CopyHooks, copy_hooks)                                     \
  X("gpu/shadow_copy.h", lg::shadow, WideHooks, wide_hooks)                                     \
  X("gpu/shadow_lookup.h", lg::shadow, LookupHooks, lookup_hooks)                               \
  X("gpu/shadow_table.h", lg::shadow, ShadowHooks, shadow_hooks)                                \
  X("gpu/sharpen.h", lg::sharpen, SharpenCalls, sharpen_calls)                                  \
  X("gpu/slfg.h", lg::slfg, SlfgCalls, slfg_calls)                                              \
  X("gpu/slotfree.h", lg::slotfree, SlotfreeCalls, slotfree_calls)                              \
  X("gpu/sparse.h", lg::sparse, SparseCalls, sparse_calls)                                      \
  X("gpu/staging.h", lg::staging, StagingHooks, staging_hooks)                                  \
  X("gpu/streamed.h", lg::streamed, StreamedHooks, streamed_hooks)                              \
  X("gpu/tablefill.h", lg::tablefill, TablefillCalls, tablefill_calls)                          \
  X("gpu/texevents.h", lg::texevents, TexeventsHooks, texevents_hooks)                          \
  X("gpu/texheap.h", lg::texheap, TexheapHooks, texheap_hooks)                                  \
  X("gpu/texture.h", lg::texture, AliasCalls, alias_calls)                                      \
  X("gpu/titleviews.h", lg::titleviews, TitleviewsCalls, titleviews_calls)                      \
  X("gpu/watch.h", lg::watch, WatchCalls, watch_calls)                                          \
  X("gpu/wcdemand.h", lg::wcdemand, WcCalls, wc_calls)                                          \
  X("gpu/wcheap.h", lg::wcheap, WcheapCalls, wcheap_calls)                                      \
  X("hle/gpu_hooks.h", hle, GpuHooks, gpu_hooks)

struct OnPurpose {
  std::string_view entry;  // "gpu/list.h ListHooks::name"; a name ending in '*' is each that starts so
  std::string_view why;
};
constexpr OnPurpose kOnPurpose[] = {
    {"hle/gpu_hooks.h GpuHooks::passrec_*", "the pass recorder: diagnostics builds only"},
};

// The names of the function pointers of `struct name {`, in order, from the header's text.
std::vector<std::string> entries(const std::string& header, std::string_view name) {
  std::ifstream in(std::string(LARP_SOURCE_ROOT) + "/include/larp/" + header, std::ios::binary);
  std::string text;
  for (std::string line; std::getline(in, line);) {
    text += std::string_view(line).substr(0, line.find("//"));
    text += '\n';
  }
  std::vector<std::string> out;
  const usize at = text.find("\nstruct " + std::string(name) + " {");
  if (at == std::string::npos) return out;
  std::string member;
  int deep = 0;
  for (usize i = text.find('{', at) + 1; i < text.size(); ++i) {
    const char c = text[i];
    if (c == '}' && deep == 0) break;
    if (c == '(' || c == '{' || c == '[') ++deep;
    if (c == ')' || c == '}' || c == ']') --deep;
    if (c != ';' || deep != 0) {
      member += c;
      continue;
    }
    // `type (*name)(...)`: the member's first parenthesis holds the star and the name.
    usize p = member.find('(');
    if (p != std::string::npos) {
      ++p;
      while (p < member.size() && (std::isspace(static_cast<unsigned char>(member[p])) || member[p] == '*')) ++p;
      usize e = p;
      while (e < member.size() && (std::isalnum(static_cast<unsigned char>(member[e])) || member[e] == '_')) ++e;
      if (member.find('*', member.find('(')) < p && e != p) out.push_back(member.substr(p, e - p));
    }
    member.clear();
  }
  return out;
}

std::string_view why_null(std::string_view entry) {
  for (const OnPurpose& o : kOnPurpose) {
    const bool starts = o.entry.ends_with('*');
    if (starts ? entry.starts_with(o.entry.substr(0, o.entry.size() - 1)) : entry == o.entry) return o.why;
  }
  return {};
}

struct Count {
  int tables = 0, entries = 0, null = 0, on_purpose = 0, unread = 0;
};

template <class Table>
void look(const char* header, const char* name, const Table& table, Count& n) {
  static_assert(std::is_trivially_copyable_v<Table>);
  constexpr usize kWords = sizeof(Table) / sizeof(void*);
  uptr words[kWords];
  static_assert(sizeof words == sizeof table);
  std::memcpy(words, &table, sizeof table);
  const std::vector<std::string> names = entries(header, name);
  ++n.tables;
  if (names.size() != kWords) {
    ++n.unread;
    std::printf("  UNREAD %s %s: %zu names for %zu entries\n", header, name, names.size(), kWords);
  }
  for (usize i = 0; i < kWords; ++i) {
    ++n.entries;
    if (words[i] != 0) continue;
    const std::string entry = std::string(header) + " " + name +
                              "::" + (names.size() == kWords ? names[i] : "#" + std::to_string(i));
    if (const std::string_view why = why_null(entry); !why.empty()) {
      ++n.on_purpose;
      std::printf("  on purpose %s: %.*s\n", entry.c_str(), static_cast<int>(why.size()), why.data());
    } else {
      ++n.null;
      std::printf("  NULL %s\n", entry.c_str());
    }
  }
}

}  // namespace

TEST(switch_on_null_entries) {
  CK(_putenv("LARP_GPU=cpp") == 0);
  CK(lg::switch_on_if_selected());
  Count n;
#define SWITCH_LOOK(header, ns, type, get)    \
  {                                           \
    const ns::type table = ns::get();         \
    look<ns::type>(header, #type, table, n);  \
  }
  SWITCH_TABLES(SWITCH_LOOK)
#undef SWITCH_LOOK
  std::printf("switch_on: %d tables, %d entries, %d null, %d null on purpose, %d tables unread\n", n.tables, n.entries,
              n.null, n.on_purpose, n.unread);
  const char* strict = std::getenv("LARP_SWITCH_NULLS");  // NOLINT(concurrency-mt-unsafe)
  if (strict != nullptr && std::string_view(strict) == "strict") {
    CK(n.null == 0);
    CK(n.unread == 0);
  }
}
