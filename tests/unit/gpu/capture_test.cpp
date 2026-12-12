// capture.rs (gpu/capture.h, gpu-mods-d-5): the stored-block zlib writer read back by formats/deflate.h; the
// frames chosen and a picture saved as a PNG on stand-in calls (the table is put back); install()'s wiring (queue's
// and the runtime's tables saved and put back). The refdiff mode gpu-capture runs these against the Rust's lines.
#include "larp/gpu/capture.h"

#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/formats/deflate.h"
#include "larp/gpu/queue.h"
#include "larp/hle/gpu_hooks.h"

using namespace larp;
namespace cp = larp::gpu::capture;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<u8> bytes_of(usize len, u32 seed) {
  std::vector<u8> out(len);
  for (usize i = 0; i < len; ++i) out[i] = static_cast<u8>((seed + i * 2'654'435'761u) >> 13);
  return out;
}

// Inflates `z` and compares with `raw`.
bool round_trips(const std::vector<u8>& raw) {
  const std::vector<u8> z = cp::zlib_stored(raw);
  std::vector<u8> out(raw.size() + 1);
  const std::optional<usize> got = deflate::zlib_inflate(z, out);
  if (!got || *got != raw.size()) return false;
  out.resize(*got);
  return out == raw;
}

// The stand-ins' state.
const char* g_folder = nullptr;
const char* g_frames = nullptr;
bool g_world = false;
u64 g_presented = 0;
bool g_now_file = false;
std::vector<std::string> g_seen;
std::vector<u8> g_written;
std::string g_written_to;

std::optional<std::string> env(std::string_view name) {
  const char* v = name == "LARP_CAPTURE" ? g_folder : name == "LARP_CAPTURE_FRAMES" ? g_frames : nullptr;
  if (v == nullptr) return std::nullopt;
  return std::string(v);
}
bool switch_on(std::string_view) { return g_world; }
u64 presented() { return g_presented; }
bool remove_file(std::string_view path) {
  g_seen.push_back("remove " + std::string(path));
  return std::exchange(g_now_file, false);
}
std::optional<std::string> write_file(std::string_view path, std::span<const u8> bytes) {
  g_written_to = path;
  g_written.assign(bytes.begin(), bytes.end());
  return std::nullopt;
}
std::optional<std::string> spawn(std::string_view name, std::function<void()> work) {
  g_seen.push_back("thread " + std::string(name));
  work();
  return std::nullopt;
}
void log_line(Level level, std::string_view text) {
  g_seen.push_back((level == Level::Warn ? "W:" : level == Level::Debug ? "D:" : "T:") + std::string(text));
}

cp::CaptureCalls stand_ins() {
  cp::CaptureCalls c;
  c.env = &env;
  c.switch_on = &switch_on;
  c.presented = &presented;
  c.remove_file = &remove_file;
  c.write_file = &write_file;
  c.compress = &cp::zlib_stored;
  c.spawn = &spawn;
  c.log = &log_line;
  return c;
}

u32 be32(const u8* p) {
  return (static_cast<u32>(p[0]) << 24) | (static_cast<u32>(p[1]) << 16) | (static_cast<u32>(p[2]) << 8) | p[3];
}

}  // namespace

TEST(gpu_capture_zlib_stored) {
  // The empty stream: one final empty block, Adler-32 of nothing (1).
  const std::vector<u8> empty = cp::zlib_stored({});
  CK(empty == std::vector<u8>{0x78, 0x01, 0x01, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01});
  CK(round_trips({}));
  // Block edges: one block, exactly one full block, one more byte, several blocks; Adler-32's sums past NMAX.
  for (const usize len : {usize{1}, usize{3}, usize{5552}, usize{5553}, usize{65535}, usize{65536}, usize{200'000}}) {
    const std::vector<u8> raw = bytes_of(len, static_cast<u32>(len));
    CK(round_trips(raw));
    const usize blocks = (len + 65534) / 65535;
    CK(cp::zlib_stored(raw).size() == 2 + blocks * 5 + len + 4);
  }
  // All 0xFF: Adler-32's sums at their largest.
  CK(round_trips(std::vector<u8>(100'000, 0xFF)));
  // Adler-32 of "Wikipedia".
  const std::string w = "Wikipedia";
  const std::vector<u8> z = cp::zlib_stored(std::vector<u8>(w.begin(), w.end()));
  CK(be32(&z[z.size() - 4]) == 300'286'872u);
  // A broken Adler-32 is refused.
  std::vector<u8> bad = z;
  bad.back() ^= 1;
  std::vector<u8> out(16);
  CK(!deflate::zlib_inflate(bad, out));
}

TEST(gpu_capture_crc32) {
  // The CRC of "IEND" with no data (every PNG's last four bytes).
  const std::string iend = "IEND";
  CK(cp::detail::crc32(std::span<const u8>(reinterpret_cast<const u8*>(iend.data()), 4)) == 2'923'585'666u);
  std::vector<u8> png;
  cp::detail::chunk(png, "IEND", {});
  CK(png == std::vector<u8>{0, 0, 0, 0, 'I', 'E', 'N', 'D', 0xAE, 0x42, 0x60, 0x82});
}

TEST(gpu_capture_frames_and_picture) {
  const cp::CaptureCalls saved = cp::capture_calls();
  cp::set_capture_calls(stand_ins());

  // Without a folder: nothing is saved, the key warns.
  g_folder = nullptr;
  g_frames = nullptr;
  g_world = false;
  cp::detail::forget_for_tests();
  CK(!cp::wanted(1) && !cp::wanted(64));
  g_seen.clear();
  cp::key();
  CK(g_seen.size() == 1 && g_seen[0].starts_with("W:capture key: no capture folder"));

  // With one: powers of two, the listed frames, the key's frame (a run of one: "3, 7,x" is not a number).
  g_folder = "C:\\cap";
  g_frames = "3, 7,x";
  g_presented = 40;
  cp::detail::forget_for_tests();
  CK(cp::wanted(1) && cp::wanted(64) && !cp::wanted(0) && !cp::wanted(5));
  CK(cp::wanted(3) && cp::wanted(7));
  cp::key();
  CK(cp::detail::now() == 43 && g_seen.back() == "D:capture key: this frame is captured with its targets frame=43");
  CK(!cp::listed(42) && cp::listed(43) && !cp::listed(44));
  // A file named `now`: removed at a new frame, which asks for that frame + 2.
  g_now_file = true;
  g_seen.clear();
  CK(!cp::listed(100));
  CK(g_seen.size() == 1 && g_seen[0] == "remove C:\\cap\\now" && cp::detail::now() == 102);
  CK(cp::listed(102));

  // LARP_CAPTURE_WORLD: every 16th frame before the world; then the 2nd/6th/30th/80th after its first and every 8th.
  g_world = true;
  cp::detail::forget_for_tests();
  CK(cp::wanted(48) && !cp::wanted(40));
  cp::frame_drew(200, 100);
  cp::frame_drew(201, 599);
  CK(cp::detail::world() == u64{~u64{0}});
  cp::frame_drew(202, 1100);
  CK(cp::detail::world() == 202 && g_seen.back().starts_with("D:capture: the first frame of 500 draws"));
  cp::frame_drew(300, 9000);
  CK(cp::detail::world() == 202);
  CK(cp::listed(204) && cp::listed(208) && cp::listed(232) && cp::listed(282) && !cp::listed(205));
  CK(cp::wanted(210) && !cp::wanted(211) && !cp::wanted(208 + 16 * 3 + 1));

  // A picture: half size, RGB from BGRA, a valid PNG whose IDAT inflates to the filtered rows.
  const u32 width = 5;
  const u32 height = 4;
  const usize pitch = 24;
  std::vector<u8> rows(pitch * height);
  for (usize i = 0; i < rows.size(); ++i) rows[i] = static_cast<u8>(i);
  g_seen.clear();
  cp::save(7, width, height, pitch, true, rows);
  CK(g_written_to == "C:\\cap\\frame-7.png");
  CK(g_seen.size() == 2 && g_seen[0] == "thread capture" && g_seen[1] == "T:capture: picture saved path=C:\\cap\\frame-7.png");
  REQUIRE(g_written.size() > 8 + 25 + 12 + 12);
  const std::vector<u8> sig{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
  CK(std::vector<u8>(g_written.begin(), g_written.begin() + 8) == sig);
  CK(be32(&g_written[8]) == 13 && be32(&g_written[16]) == 2 && be32(&g_written[20]) == 2);
  CK(g_written[24] == 8 && g_written[25] == 2);
  const u32 idat_len = be32(&g_written[33]);
  CK(std::string(reinterpret_cast<const char*>(&g_written[37]), 4) == "IDAT");
  std::vector<u8> out(16);
  const std::optional<usize> got =
      deflate::zlib_inflate(std::span<const u8>(&g_written[41], idat_len), std::span<u8>(out));
  REQUIRE(got && *got == (2 * 3 + 1) * 2);
  // Rows 0 and 2, pixels 0 and 2, BGRA to RGB.
  const std::vector<u8> want{0, 2, 1, 0, 10, 9, 8, 0, 50, 49, 48, 58, 57, 56};
  CK(std::vector<u8>(out.begin(), out.begin() + 14) == want);
  const usize iend = 41 + idat_len + 4;
  CK(iend + 12 == g_written.size() && std::string(reinterpret_cast<const char*>(&g_written[iend + 4]), 4) == "IEND");

  cp::detail::forget_for_tests();
  cp::set_capture_calls(saved);
}

TEST(gpu_capture_install) {
  const gpu::queue::QueueHooks saved_queue = gpu::queue::queue_hooks();
  const hle::GpuHooks saved_gpu = hle::gpu_hooks();
  cp::install();
  const gpu::queue::QueueHooks q = gpu::queue::queue_hooks();
  CK(q.capture_frame_drew == &cp::frame_drew);
  CK(q.draw_drawn == saved_queue.draw_drawn && q.host == saved_queue.host && q.stall_idle == saved_queue.stall_idle);
  const hle::GpuHooks& h = hle::gpu_hooks();
  CK(h.capture_key == &cp::key);
  CK(h.passrec_key == saved_gpu.passrec_key && h.kernel_wrote == saved_gpu.kernel_wrote &&
     h.on_frame_thread == saved_gpu.on_frame_thread);
  hle::GpuHooks made{};
  cp::fill_gpu_hooks(made);
  CK(made.capture_key == &cp::key && made.passrec_key == nullptr);
  gpu::queue::set_queue_hooks(saved_queue);
  hle::set_gpu_hooks(saved_gpu);
}
