// pix/ (gpu/pix_module.h): the Rust's own tests of wire.rs, format.rs and mod.rs, the hooks install() sets, and
// texevents.rs's placed_in on given textures.
#include "larp/gpu/pix_module.h"

#include <algorithm>
#include <array>
#include <bit>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/texevents.h"

using namespace larp;
namespace px = larp::gpu::pix;
namespace own = larp::gpu::pix::own;
using px::EventKind;
using Color = px::MarkerColor::Kind;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

// A PIX3 blob, as qwords; wire() writes its PIXEncodeEventInfo.
struct Blob {
  std::vector<u64> q{0};
  Blob& word(u64 v) {
    q.push_back(v);
    return *this;
  }
  Blob& bytes(std::string_view b) {
    for (usize i = 0; i < b.size(); i += 8) {
      u64 v = 0;
      for (usize k = 0; k < 8 && i + k < b.size(); ++k) v |= u64{static_cast<u8>(b[i + k])} << (8 * k);
      q.push_back(v);
    }
    return *this;
  }
  Blob& ansi(std::string_view s) { return bytes(std::string(s) + '\0'); }
  Blob& utf16(std::string_view s) {
    std::string b;
    for (const char c : s) (b += c) += '\0';
    return bytes(b + std::string(2, '\0'));
  }
  Blob& info(bool is_ansi, u64 chunk, u64 alignment) {
    return word(alignment << 60 | chunk << 55 | (is_ansi ? u64{1} << 54 : 0));
  }
  [[nodiscard]] std::vector<u8> wire(u8 type, u8 meta, u64 timestamp = 0) {
    q[0] = timestamp << 20 | u64{meta} << 12 | u64{type} << 7 | (q.size() & 0x7F);
    std::vector<u8> out;
    for (const u64 v : q)
      for (int k = 0; k < 8; ++k) out.push_back(static_cast<u8>(v >> (8 * k)));
    return out;
  }
};
std::vector<u8> cue_sun() { return Blob().utf16("Cue:%ls").info(false, 8, 0).utf16("Sun").wire(own::kEventMarker, 0x31); }
std::vector<u8> end_42() { return Blob().wire(own::kEventEnd, 0, 0x42); }
std::span<const u8> text(std::string_view s) { return {reinterpret_cast<const u8*>(s.data()), s.size()}; }
std::string name_of(const std::optional<px::DecodedMarker>& m) { return m ? m->name : "(none)"; }

}  // namespace

TEST(gpu_pix_the_blobs_of_the_wire_format) {
  auto wire = Blob()
                  .word(0xFF11'2233)
                  .ansi("Pass %s #%d %.1f")
                  .info(true, 8, 0)
                  .ansi("Sky")
                  .word(u64{0} - 7)
                  .word(std::bit_cast<u64>(2.5))
                  .wire(own::kEventBegin, 0xF3, 0x0123'4567'89AB);
  // The documented header of these fields.
  CK(wire.size() == 72 && wire[0] == 0x89 && wire[1] == 0x30 && wire[2] == 0xBF && wire[7] == 0x12);
  const auto begin = own::decode_marker(EventKind::BeginEvent, own::kMetadataPix3BlobV2, wire);
  CK(begin && begin->kind == EventKind::BeginEvent && begin->name == "Pass Sky #-7 2.5");
  CK(begin && begin->color == px::MarkerColor{Color::Argb, 0xFF11'2233} && begin->timestamp == 0x0123'4567'89AB);
  // Bytes after the blob's size are not read.
  wire.insert(wire.end(), 24, u8{0xAA});
  CK(own::decode_marker(EventKind::BeginEvent, own::kMetadataPix3BlobV2, wire) == begin);

  const auto marker = own::decode_marker(EventKind::SetMarker, own::kMetadataPix3Blob, cue_sun());
  CK(marker && marker->name == "Cue:Sun" && marker->color == px::MarkerColor{Color::Indexed, 3});
  // With D3D12_EVENT_METADATA a blob of a command list is known by its shape.
  CK(own::decode_marker(EventKind::SetMarker, own::kMetadataUnicode, cue_sun()) == marker);
  const auto end = own::decode_gpu_marker(own::kEventEnd, end_42());
  CK(end && end->kind == EventKind::EndEvent && end->name.empty() && end->timestamp == 0x42);
}

TEST(gpu_pix_the_call_decides_the_kind) {
  const auto gpu_end = Blob().wire(own::kEventEnd, 0);
  for (const u32 meta : {2u, 6'345'127u, 0u, 999u}) {
    const auto m = own::decode_marker(EventKind::SetMarker, meta, gpu_end);
    CK(m && m->kind == EventKind::SetMarker);
    const auto b = own::decode_marker(EventKind::BeginEvent, meta, cue_sun());
    CK(b && b->kind == EventKind::BeginEvent && b->name == "Cue:Sun");
  }
  const auto set = own::decode_gpu_marker(own::kEventMarker, end_42());
  CK(set && set->kind == EventKind::SetMarker && set->timestamp == 0x42);
  for (const u8 opcode : {u8{3}, u8{4}, u8{7}, u8{0x7F}, u8{0xFF}}) {
    CK(!own::decode_gpu_marker(opcode, cue_sun()) && !own::decode_gpu_marker(opcode, text("PlainLabel")));
    CK(!own::decode_gpu_marker(opcode, {}));
  }
  CK(!own::decode_marker(EventKind::SetMarker, 0, {}) && own::decode_marker(EventKind::BeginEvent, 0, {}));
  CK(own::decode_gpu_marker(own::kEventBegin, {}) && !own::decode_gpu_marker(own::kEventMarker, {}));
  CK(own::wire_bytes(nullptr, 8).empty() && own::wire_bytes("x", 0).empty());
}

TEST(gpu_pix_plain_text) {
  std::string wide;
  for (const char c : std::string_view("ShadowPass\0", 11)) (wide += c) += '\0';
  CK(name_of(own::decode_marker(EventKind::BeginEvent, own::kMetadataUnicode, text(wide))) == "ShadowPass");
  CK(name_of(own::decode_marker(EventKind::SetMarker, own::kMetadataAnsi, text({"Resolve\0garbage", 15}))) == "Resolve");
  // ASCII passed as Unicode.
  CK(name_of(own::decode_gpu_marker(own::kEventMarker, text("Plain!"))) == "Plain!");
  CK(name_of(own::decode_marker(EventKind::SetMarker, own::kMetadataAnsi, text("a\xFFz"))) == "a\xEF\xBF\xBDz");
  const std::string longest(5000, 'x');
  CK(name_of(own::decode_marker(EventKind::SetMarker, own::kMetadataAnsi, text(longest))).size() == 1024);
}

TEST(gpu_pix_formats) {
  const auto draw = Blob()
                        .word(0xFFAA'BBCC)
                        .ansi("Draw %s %S %ls d=%d i=%i u=%u hex=%#06x HEX=%X ptr=%p f=%.2f c=%c %%")
                        .info(true, 8, 0)
                        .ansi("Mesh")
                        .info(false, 8, 0)
                        .utf16("LOD0")
                        .word(0)
                        .word(u64{0} - 42)
                        .word(17)
                        .word(99)
                        .word(0x2a)
                        .word(0xDEAD'BEEF)
                        .word(0x1'4000'1000)
                        .word(std::bit_cast<u64>(3.5))
                        .word('Z')
                        .wire(own::kEventBegin, 0xF3);
  CK(name_of(own::decode_gpu_marker(own::kEventBegin, draw)) ==
     "Draw Mesh LOD0 (null) d=-42 i=17 u=99 hex=0x002a HEX=DEADBEEF ptr=0x0000000140001000 f=3.50 c=Z %");
  const auto positions = Blob()
                             .utf16("Pass %2$04d: %1$.4s (%3$lld)")
                             .info(true, 16, 3)
                             .bytes(std::string("\xEE\xEE\xEEShadows\0\xEE\xEE\xEE\xEE\xEE", 16))
                             .word(7)
                             .word(5'000'000'000)
                             .wire(own::kEventMarker, 1);
  CK(name_of(own::decode_marker(EventKind::SetMarker, own::kMetadataPix3BlobV2, positions)) ==
     "Pass 0007: Shad (5000000000)");
  const auto odd = Blob().ansi("%99999999d %n %s %d %y %").wire(own::kEventMarker, 2);
  const std::string name = name_of(own::decode_marker(EventKind::SetMarker, own::kMetadataPix3Blob, odd));
  CK(name == "<missing>  <missing> <missing> %y %");
  const auto floats = Blob()
                          .ansi("%g %e %+.0f %#g %G %08.2f")
                          .word(std::bit_cast<u64>(1e-7))
                          .word(std::bit_cast<u64>(12345.0))
                          .word(std::bit_cast<u64>(2.5))
                          .word(std::bit_cast<u64>(1.0))
                          .word(std::bit_cast<u64>(1e20))
                          .word(std::bit_cast<u64>(-1.5))
                          .wire(own::kEventMarker, 2);
  CK(name_of(own::decode_marker(EventKind::SetMarker, own::kMetadataPix3Blob, floats)) ==
     "1e-07 1.234500e+04 +2 1.00000 1E+20 -0001.50");
}

TEST(gpu_pix_switches) {
  using own::EnvMode;
  CK(own::parse_env(std::nullopt) == EnvMode::Default);
  for (const auto v : {"", " ", "\t\r\n", "garbage", "2", "1,log", "both", "trace"})
    CK(own::parse_env(v) == EnvMode::Default);
  for (const auto v : {"0", " 0 ", "0\r", "off", "OFF", "false", "No"}) CK(own::parse_env(v) == EnvMode::Disabled);
  for (const auto v : {"1", " 1 ", "on", "ON", "true", "YES"}) CK(own::parse_env(v) == EnvMode::Forward);
  for (const auto v : {"log", " LOG ", "Log\r"}) CK(own::parse_env(v) == EnvMode::LogOnly);
  for (const auto v : {"all", " ALL ", "All\r"}) CK(own::parse_env(v) == EnvMode::ForwardAndLog);
  CK(own::compute_flags(EnvMode::LogOnly, true) == own::kFlagLog);
  CK(own::compute_flags(EnvMode::Default, true) == own::kFlagForward && own::compute_flags(EnvMode::Default, false) == 0);
  CK(own::compute_flags(EnvMode::Disabled, true) == own::kFlagDisabled);
  CK(own::compute_flags(EnvMode::Forward, false) == own::kFlagForward);
  CK(own::compute_flags(EnvMode::ForwardAndLog, false) == (own::kFlagForward | own::kFlagLog));
}

TEST(gpu_pix_install_sets_the_hooks) {
  const px::PixHooks before = px::pix_hooks();
  const gpu::pipeline::PipelineHooks pipeline_before = gpu::pipeline::pipeline_hooks();
  own::install();
  own::detail::reset_for_tests(own::EnvMode::Default);
  // Nothing attached and the switch unset: no marker is looked at.
  const auto wire = cue_sun();
  CK(!px::enabled() && !px::forward_enabled() && !px::capturing());
  CK(!px::decode_marker_ptr(EventKind::SetMarker, 2, wire.data(), static_cast<u32>(wire.size())));
  CK(!px::decode_gpu_marker_ptr(own::kEventMarker, wire.data(), static_cast<u32>(wire.size())));
  own::mark_attached();
  CK(px::enabled() && px::forward_enabled() && !px::capturing());
  CK(name_of(px::decode_marker_ptr(EventKind::SetMarker, 2, wire.data(), static_cast<u32>(wire.size()))) == "Cue:Sun");
  CK(name_of(px::decode_gpu_marker_ptr(own::kEventMarker, wire.data(), static_cast<u32>(wire.size()))) == "Cue:Sun");
  own::detail::set_capturing();
  CK(px::capturing() && gpu::pipeline::pipeline_hooks().pix_capturing());
  own::detail::reset_for_tests(own::EnvMode::LogOnly);
  own::mark_attached();
  CK(px::enabled() && !px::forward_enabled());
  own::detail::reset_for_tests(own::EnvMode::Disabled);
  own::mark_attached();
  CK(!px::enabled() && !px::forward_enabled());
  own::detail::reset_for_tests(own::EnvMode::Default);
  px::set_pix_hooks(before);
  gpu::pipeline::set_pipeline_hooks(pipeline_before);
}

TEST(gpu_texevents_placed_sums) {
  using gpu::texevents::detail::placed_sums;
  const auto none = placed_sums({});
  CK(none.textures == 0 && none.bytes == 0 && none.pages == 0);
  // Two that touch make one run of whole pages; the last holds no whole page.
  const std::vector<std::pair<u64, u64>> placed{{0x10800, 0x1000}, {0x11800, 0x2000}, {0x20001, 0x1FFE}};
  const auto sums = placed_sums(placed);
  CK(sums.textures == 3 && sums.bytes == 0x4FFE && sums.pages == 0x2000);
}
