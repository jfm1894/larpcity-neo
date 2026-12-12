// host.rs's device-removed report, debug layer messages and target views (host_removal.h) on stand-ins: from_utf8_lossy
// and Debug for str as the Rust's, removal_data without device-removed data, log_messages' first error, rtv's slot and
// typed null view, fill_removal_hooks' entries. Tables are put back.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#if defined(_WIN32)

#include "larp/gpu/host_planes.h"
#include "larp/gpu/host_removal.h"

#include <cstring>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/host_relayland.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/list.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/present_hooks.h"

using namespace larp;
namespace ho = larp::gpu::host;

namespace {
std::vector<std::string> g_said;
std::vector<std::string> g_messages;
}  // namespace

TEST(gpu_host_removal_utf8_lossy_and_debug) {
  // Rust: String::from_utf8_lossy(b"a\xff\xc3\xa4\xe2\x82 \xf0\x9f\x98\x80\xed\xa0\x80z")
  //   == "a\u{fffd}ä\u{fffd} 😀\u{fffd}\u{fffd}\u{fffd}z"
  CHECK(ho::detail::utf8_lossy("a\xff\xc3\xa4\xe2\x82 \xf0\x9f\x98\x80\xed\xa0\x80z") ==
        "a\xef\xbf\xbd\xc3\xa4\xef\xbf\xbd \xf0\x9f\x98\x80\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbdz");
  CHECK(ho::detail::utf8_lossy(std::string_view("\xf4\x90\x80", 3)) == "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd");
  CHECK(ho::detail::utf8_lossy(std::string_view("ab\xf0\x9f", 4)) == "ab\xef\xbf\xbd");
  // Rust: format!("{:?}", "a\"b\\c\t\u{1b}\u{7f}\0'ä") == "\"a\\\"b\\\\c\\t\\u{1b}\\u{7f}\\0'ä\""
  CHECK(ho::detail::debug_str(std::string_view("a\"b\\c\t\x1b\x7f\0'\xc3\xa4", 12)) ==
        "\"a\\\"b\\\\c\\t\\u{1b}\\u{7f}\\0'\xc3\xa4\"");
}

TEST(gpu_host_removal_no_dred) {
  const ho::RemovalCalls saved = ho::removal_calls();
  ho::RemovalCalls k;
  k.has_dred = [](ID3D12Device*) { return false; };
  k.dred_on = [] { return true; };
  ho::set_removal_calls(k);
  ho::Host host;
  CHECK(ho::removal_data(host, {}) == "; no device-removed data from this D3D12");
  k.dred_on = [] { return false; };
  ho::set_removal_calls(k);
  CHECK(ho::removal_data(host, {}).empty());
  ho::set_removal_calls(saved);
}

TEST(gpu_host_removal_log_messages_first_error) {
  const ho::RemovalCalls saved = ho::removal_calls();
  ho::RemovalCalls k;
  g_said.clear();
  g_messages = {std::string("a warning\0", 10), std::string("an error\0\0", 10), "a later error"};
  k.stored = [](void*) -> u64 { return g_messages.size(); };
  k.get_message = [](void*, u64 i, D3D12_MESSAGE* m, usize* size) -> i32 {
    const std::string& t = g_messages[i];
    if (m == nullptr) {
      *size = sizeof(D3D12_MESSAGE) + t.size();
      return 0;
    }
    char* text = reinterpret_cast<char*>(m) + sizeof(D3D12_MESSAGE);
    std::memcpy(text, t.data(), t.size());
    m->Severity = i == 0 ? D3D12_MESSAGE_SEVERITY_WARNING : D3D12_MESSAGE_SEVERITY_ERROR;
    m->ID = static_cast<D3D12_MESSAGE_ID>(7);
    m->pDescription = text;
    m->DescriptionByteLength = t.size();
    return 0;
  };
  k.clear_messages = [](void*) { g_said.push_back("cleared"); };
  k.warn = [](std::string_view t) { g_said.emplace_back(t); };
  ho::set_removal_calls(k);
  ho::Host host;
  CHECK(!ho::log_messages(host).has_value());  // no queue: nothing asked
  CHECK(g_said.empty());
  host.messages = reinterpret_cast<void*>(usize{1});
  const std::optional<std::string> first = ho::log_messages(host);
  host.messages = nullptr;
  CHECK(first == std::optional<std::string>("an error"));
  CHECK(g_said.size() == 4);
  CHECK(g_said[0] == "D3D12 debug layer: a warning id=7 severity=2");
  CHECK(g_said[3] == "cleared");
  ho::set_removal_calls(saved);
}

TEST(gpu_host_removal_rtv_slot_and_null_view) {
  const ho::RemovalCalls saved = ho::removal_calls();
  ho::detail::reset_target_views_for_tests();
  ho::RemovalCalls k;
  g_said.clear();
  k.create_heap = [](ID3D12Device*, D3D12_DESCRIPTOR_HEAP_TYPE type, u32) -> std::expected<void*, ho::WinError> {
    return reinterpret_cast<void*>(static_cast<usize>(type));
  };
  k.heap_start = [](void* heap) -> usize { return reinterpret_cast<usize>(heap) * 0x1000; };
  k.release_heap = [](void*) { g_said.push_back("release"); };
  k.in_texture = [](ID3D12Resource*, const std::array<u32, 10>&, usize, bool) { return false; };
  k.create_rtv = [](ID3D12Device*, ID3D12Resource* r, const D3D12_RENDER_TARGET_VIEW_DESC*, usize) {
    g_said.push_back(r == nullptr ? "null" : "view");
  };
  ho::set_removal_calls(k);
  ho::Host host;
  host.rtv_size = 32;
  D3D12_RENDER_TARGET_VIEW_DESC desc{};
  auto* texture = reinterpret_cast<ID3D12Resource*>(usize{5});
  // Slot 9 is slot 1; a description naming what the texture does not have: a typed null view.
  CHECK(ho::rtv(host, 9, texture, &desc) == 2 * 0x1000 + 32);
  CHECK(ho::rtv(host, 0, texture, nullptr) == 2 * 0x1000);
  CHECK(g_said == (std::vector<std::string>{"null", "view"}));
  ho::detail::reset_target_views_for_tests();
  CHECK(g_said.size() == 4);
  ho::set_removal_calls(saved);
}

TEST(gpu_host_removal_fill_sets_its_entries) {
  const ho::RelayLandCalls saved = ho::relay_land_calls();
  const ho::ReportHooks saved_report = ho::report_hooks();
  const larp::gpu::pipeline::PipelineHooks saved_pipeline = larp::gpu::pipeline::pipeline_hooks();
  const larp::gpu::list::ListHooks saved_list = larp::gpu::list::list_hooks();
  const larp::gpu::present::PresentHooks saved_present = larp::gpu::present::present_hooks();
  ho::RelayLandCalls none;
  ho::set_relay_land_calls(none);
  const auto before = ho::relay_land_calls();
  ho::fill_removal_hooks();
  const auto after = ho::relay_land_calls();
  CHECK(after.removal_data != before.removal_data);
  CHECK(after.log_messages != before.log_messages);
  CHECK(after.signal == before.signal);
  CHECK(ho::report_hooks().removal_data != nullptr && ho::report_hooks().log_messages != nullptr);
  CHECK(ho::report_hooks().dred_on == saved_report.dred_on);
  CHECK(larp::gpu::list::list_hooks().host_rtv != nullptr && larp::gpu::list::list_hooks().host_dsv != nullptr);
  CHECK(larp::gpu::list::list_hooks().host_new_list == saved_list.host_new_list);
  CHECK(larp::gpu::present::present_hooks().host_rtv != nullptr);
  CHECK(larp::gpu::pipeline::pipeline_hooks().host_log_messages != nullptr);
  ho::set_relay_land_calls(saved);
  ho::report_hooks() = saved_report;
  larp::gpu::pipeline::set_pipeline_hooks(saved_pipeline);
  larp::gpu::list::set_list_hooks(saved_list);
  larp::gpu::present::set_present_hooks(saved_present);
}

#endif
