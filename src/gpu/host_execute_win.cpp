// host_execute.h's real calls (D3D12 and the functions of other steps on master) and fill_execute_hooks().
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_execute.h"

#include <d3d12.h>

#include "larp/gpu/cardzones.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/host_clock.h"
#include "larp/gpu/host_land.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_order.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/host_sends.h"
#include "larp/gpu/host_settle.h"
#include "larp/gpu/host_show.h"
#include "larp/gpu/host_texsends.h"
#include "larp/gpu/list.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/queues.h"
#include "larp/gpu/submitzones.h"

namespace larp::gpu::host {

namespace {

ID3D12CommandQueue* q(void* queue) { return static_cast<ID3D12CommandQueue*>(queue); }

std::expected<void, WinError> checked(HRESULT hr) {
  if (FAILED(hr)) return std::unexpected(error_from_thread(static_cast<i32>(hr)));
  return {};
}

// The host lists of taken lists in the order they run.
std::vector<const list::HostList*> in_order(const queue::Taken& taken) {
  const std::vector<const list::HostList*> hosts = list::hosts_of(taken);
  std::vector<const list::HostList*> runs;
  runs.reserve(taken.order().size());
  for (const usize i : taken.order()) runs.push_back(hosts[i]);
  return runs;
}

}  // namespace

ExecuteCalls real_execute_calls() noexcept {
  ExecuteCalls r;
  r.order = [](Host& host, usize queue, u64 value, usize why) { return order(host, queue, value, why); };
  r.flights = [](Host& host, usize of, u64 floor, const std::function<void(std::span<const FlightAt>, u64)>& f) {
    return flights(host, of, floor, f);
  };
  r.send_lists = [](Host& host, std::array<u64, 2>& submitted, usize queue,
                    std::span<ID3D12CommandList* const> lists) { return send_lists(host, submitted, queue, lists); };
  r.across = [](usize queue, const Touch& t, std::span<const FlightAt> flights, u64 waited, u64 floor) {
    return across(queue, t, flights, waited, floor);
  };
  r.card_sent = [](Host& host, usize queue) { card_sent(host, queue); };
  r.object_send = [](Host& host, u64 number) { object_send(host, number); };
  r.completed = [](ID3D12Fence* fence) -> u64 { return fence->GetCompletedValue(); };
  r.retain = [](ID3D12Fence* fence) {
    fence->AddRef();
    return fence;
  };
  r.wait = [](void* queue, ID3D12Fence* fence, u64 value) { return checked(q(queue)->Wait(fence, value)); };
  r.signal = [](void* queue, ID3D12Fence* fence, u64 value) { return checked(q(queue)->Signal(fence, value)); };
  r.execute = [](void* queue, std::span<ID3D12CommandList* const> lists) {
    q(queue)->ExecuteCommandLists(static_cast<UINT>(lists.size()), lists.data());
  };
  r.cast = [](ID3D12GraphicsCommandList* list) -> std::expected<ID3D12CommandList*, WinError> {
    ID3D12CommandList* out = nullptr;
    if (auto c = checked(list->QueryInterface(IID_PPV_ARGS(&out))); !c) return std::unexpected(c.error());
    return out;
  };
  r.let_go = [](ID3D12CommandList* list) {
    if (list != nullptr) list->Release();
  };
  r.list_of = [](const list::HostList& list) { return list.list; };
  r.hosts = [](const queue::Taken& lists) { return list::hosts_of(lists); };
  r.recycle = [](queue::Taken lists) { list::recycle(std::move(lists)); };
  r.late_threads = [] { late_threads(); };
  r.relay_wait = [](usize why, const std::function<bool(const Line&)>& done) { relay_wait(why, done); };
  r.late = [] { return late(); };
  r.in_air_changed = [](std::span<const shadow::Range> written,
                        std::span<const std::tuple<usize, usize, usize>> by_copy) { in_air_changed(written, by_copy); };
  r.flying = [] { return flying(); };
  r.working = [](bool on) { return working(on); };
  r.submitting = [](u64 phase, usize lists) { submitting(phase, lists); };
  r.finished = [] { return finished(); };
  r.untold_textures = [](usize queue, std::array<u32, 2> found, bool waited) {
    queues::untold_textures(queue, found, waited);
  };
  r.behind = [](usize queue, u8 what) { cardzones::behind(queue, what); };
  r.layers_sent = [](usize runs, usize queue) { return cardzones::layers_sent(runs, queue); };
  r.sent_at = [] { return cardzones::sent_at(); };
  r.tick = [] { tick(); };
  r.now_ms = [] { return now_ms(); };
  r.stage_sweep = [] { descriptor::stage::sweep(); };
  r.save_lists_soon = [] { pipeline::save_lists_soon(); };
  r.let_go_idle = [] { shadow::let_go_idle(); };
  r.shadow_trim = [](u64 finished, u64 now) { shadow::trim_uploads(finished, now); };
  r.heapfeed_trim = [](u64 finished, u64 now) { heapfeed::trim_uploads(finished, now); };
  r.submit_zone = [](const std::function<void()>& run) { submitzones::host([&] { run(); }); };
  r.fail = [](std::string what) { fail(std::move(what)); };
  return r;
}

void fill_execute_hooks() noexcept {
  queue::QueueHooks qh = queue::queue_hooks();
  qh.host_execute = [](std::span<const queue::This> lists) {
    Host* h = host();
    if (h == nullptr) return;
    std::vector<const list::HostList*> runs;
    for (const queue::This l : lists)
      for (const list::HostList* x : list::host_lists_of(l)) runs.push_back(x);
    execute(*h, runs);
  };
  qh.host_execute_taken = [](const queue::Taken& taken) {
    Host* h = host();
    if (h == nullptr) return;
    execute(*h, in_order(taken));
  };
  qh.host_execute_late = [](queue::Taken taken, u32 kind, std::array<u64, 2> after) {
    Host* h = host();
    if (h == nullptr) return;
    execute_late(*h, std::move(taken), queues::for_kind(kind), after);
  };
  queue::set_queue_hooks(qh);

  ShowCalls show = show_calls();
  show.settle_now = [](usize why) { settle_now(why); };
  show.execute_own = [](const Host& host, list::HostList* list, std::span<const usize> textures) {
    return execute_own(const_cast<Host&>(host), *list, textures);
  };
  show.execute = [](const Host& host, list::HostList* list) {
    const list::HostList* const one[] = {list};
    execute(const_cast<Host&>(host), one);
  };
  set_show_calls(show);

  dlssfg::DlssfgCalls fg = dlssfg::dlssfg_calls();
  fg.run_own = [](ID3D12GraphicsCommandList* list, void* fence, u64 value) -> std::expected<void, std::string> {
    Host* h = host();
    if (h == nullptr) return std::unexpected(std::string(dlssfg::kNoHostDevice));
    if (auto r = run_own(*h, list, static_cast<ID3D12Fence*>(fence), value); !r) {
      return std::unexpected(error_text(r.error()));
    }
    return {};
  };
  dlssfg::set_dlssfg_calls(fg);

  // host.rs's settle_now: with a host, its submission lock taken (in submitzones' Lock zone) and Host::settle.
  SettleCalls s = settle_calls();
  s.settle = [](usize why) {
    Host* h = host();
    if (h == nullptr) return;
    std::optional<submitzones::Zone> locking(submitzones::within(submitzones::Kind::Lock));
    const std::lock_guard lock(h->submitted.lock);
    locking.reset();
    settle(*h, h->submitted.value, why);
  };
  set_settle_calls(s);
}

}  // namespace larp::gpu::host
