// capture.rs (larp-gpu at 06c7b857, lines 1-440) but diagnostics: see gpu/capture.h.
// shader_replace.h first: its `interface` names are a macro once windows.h is in (capture.h).
#include "larp/gpu/shader_replace.h"
#include "larp/gpu/capture.h"

#include <algorithm>
#include <atomic>
#include <format>
#include <mutex>
#include <utility>

#include "larp/core/switch.h"
#include "larp/gpu/queue.h"
#include "larp/hle/gpu_hooks.h"

namespace larp::gpu::capture {

namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;
constexpr u64 kNone = ~u64{0};

#define LARP_CAPTURE_FILL(e) \
  if (out.e == nullptr) out.e = real.e;

CaptureCalls filled(const CaptureCalls& in) {
  const CaptureCalls real = real_capture_calls();
  CaptureCalls out = in;
  LARP_CAPTURE_FILL(env)
  LARP_CAPTURE_FILL(switch_on)
  LARP_CAPTURE_FILL(presented)
  LARP_CAPTURE_FILL(remove_file)
  LARP_CAPTURE_FILL(write_file)
  LARP_CAPTURE_FILL(compress)
  LARP_CAPTURE_FILL(spawn)
  LARP_CAPTURE_FILL(log)
  LARP_CAPTURE_FILL(get_desc)
  LARP_CAPTURE_FILL(copyable_footprints)
  LARP_CAPTURE_FILL(create_committed)
  LARP_CAPTURE_FILL(committed)
  LARP_CAPTURE_FILL(copy_texture_region)
  LARP_CAPTURE_FILL(map)
  LARP_CAPTURE_FILL(unmap)
  return out;
}

#undef LARP_CAPTURE_FILL

CaptureCalls& calls_cell() {
  static CaptureCalls calls = real_capture_calls();
  return calls;
}

const CaptureCalls& C() { return calls_cell(); }

// A value made once, on first use (the Rust's OnceLock). forget() makes the next use make it again; the old value
// is left alive (a caller may still hold it, as the Rust's &'static).
template <class T>
class Once {
 public:
  template <class F>
  const T& get(F&& make) {
    if (const T* v = value_.load(std::memory_order_acquire)) return *v;
    const std::lock_guard guard(mu_);
    if (const T* v = value_.load(std::memory_order_relaxed)) return *v;
    const T* made = new T(make());
    value_.store(made, std::memory_order_release);
    return *made;
  }
  void forget() noexcept { value_.store(nullptr, std::memory_order_release); }

 private:
  std::mutex mu_;
  std::atomic<const T*> value_{nullptr};
};

Once<std::optional<std::string>> g_folder;
Once<u64> g_frames;
Once<std::vector<u64>> g_list;
Once<bool> g_world_on;
Once<u64> g_every;

// NOW: the frame asked for on demand. WORLD: the first frame that ran 500 draws or more. CHECKED: listed's last
// frame. LAST: frame_drew's last count.
std::atomic<u64> g_now{kNone};
std::atomic<u64> g_world{kNone};
std::atomic<u64> g_checked{kNone};
std::atomic<u64> g_last{0};

void warn(std::string_view text) { C().log(Level::Warn, text); }

// std::env::var(name).ok(): the value if set and UTF-8.
std::optional<std::string> var(std::string_view name) {
  std::optional<std::string> v = C().env(name);
  if (v && !shader_replace::wpath::is_str(*v)) return std::nullopt;
  return v;
}

// Rust's `str::parse::<u64>()`: an optional `+`, then decimal digits only, no overflow.
std::optional<u64> parse_u64(std::string_view s) {
  if (s.empty()) return std::nullopt;
  if (s[0] == '+') {
    s.remove_prefix(1);
    if (s.empty()) return std::nullopt;
  }
  u64 n = 0;
  for (const char ch : s) {
    if (ch < '0' || ch > '9') return std::nullopt;
    const u64 d = static_cast<u64>(ch - '0');
    if (n > (kNone - d) / 10) return std::nullopt;
    n = n * 10 + d;
  }
  return n;
}

}  // namespace

const CaptureCalls& capture_calls() noexcept { return C(); }

void set_capture_calls(const CaptureCalls& calls) noexcept { calls_cell() = filled(calls); }

const std::optional<std::string>& folder() {
  return g_folder.get([] { return C().env("LARP_CAPTURE"); });
}

bool detail::on_demand(u64 frame) {
  const u64 frames = g_frames.get([] {
    const std::optional<std::string> v = var("LARP_CAPTURE_FRAMES");
    const std::optional<u64> n = v ? parse_u64(*v) : std::nullopt;
    return n && *n != 0 ? *n : u64{1};
  });
  const u64 now = g_now.load(kRelaxed);
  return now != kNone && frame >= now && frame - now < frames;
}

void key() {
  if (!folder()) {
    warn("capture key: no capture folder (LARP_CAPTURE; CAPTURE=1 at the launch); nothing captured");
    return;
  }
  const u64 frame = C().presented() + 3;
  g_now.store(frame, kRelaxed);
  C().log(Level::Debug, std::format("capture key: this frame is captured with its targets frame={}", frame));
}

bool listed(u64 n) {
  const std::vector<u64>& list = g_list.get([] {
    const std::string text = var("LARP_CAPTURE_FRAMES").value_or(std::string());
    std::vector<u64> out;
    std::string_view rest = text;
    for (;;) {
      const usize comma = rest.find(',');
      if (const std::optional<u64> f = parse_u64(switches::detail::trimmed(rest.substr(0, comma)))) out.push_back(*f);
      if (comma == std::string_view::npos) break;
      rest.remove_prefix(comma + 1);
    }
    return out;
  });
  const bool named = std::ranges::find(list, n) != list.end();
  // A file named `now` in the capture folder: a frame is captured (and the file removed), as at the capture key.
  if (g_checked.exchange(n, kRelaxed) != n) {
    if (const std::optional<std::string>& f = folder(); f && C().remove_file(shader_replace::wpath::join(*f, "now"))) {
      g_now.store(n + 2, kRelaxed);
    }
  }
  const bool on_demand = detail::on_demand(n);
  const u64 first = g_world.load(kRelaxed);
  const u64 after = n - first;
  return named || on_demand || (first != kNone && (after == 2 || after == 6 || after == 30 || after == 80));
}

bool detail::world_on() {
  return g_world_on.get([] { return C().switch_on("LARP_CAPTURE_WORLD"); });
}

void frame_drew(u64 frame, u64 drawn) {
  const u64 before = g_last.exchange(drawn, kRelaxed);
  u64 none = kNone;
  if (detail::world_on() && (drawn > before ? drawn - before : 0) >= 500 &&
      g_world.compare_exchange_strong(none, frame, kRelaxed, kRelaxed)) {
    C().log(Level::Debug,
            std::format("capture: the first frame of 500 draws or more; frames {} and {} are captured frame={}",
                        frame + 2, frame + 6, frame));
  }
}

bool wanted(u64 n) {
  // Before the world, with LARP_CAPTURE_WORLD: every 16th frame too.
  const bool before_world = detail::world_on() && n % 16 == 0 && g_world.load(kRelaxed) == kNone;
  // In the world: every 8th frame's picture, or every LARP_CAPTURE_WORLD_EVERY-th.
  const u64 every = g_every.get([] {
    const std::optional<std::string> v = var("LARP_CAPTURE_WORLD_EVERY");
    const std::optional<u64> n = v ? parse_u64(switches::detail::trimmed(*v)) : std::nullopt;
    return n && *n != 0 ? *n : u64{8};
  });
  const u64 first = g_world.load(kRelaxed);
  const bool in_world = detail::world_on() && first != kNone && n > first && (n - first) % every == 0;
  return folder().has_value() && ((n != 0 && (n & (n - 1)) == 0) || listed(n) || before_world || in_world);
}

void save(u64 n, u32 width, u32 height, usize pitch, bool bgra, std::span<const u8> rows) {
  detail::save_as(std::format("frame-{}", n), width, height, pitch, bgra, rows);
}

void detail::save_as(std::string_view name, u32 width, u32 height, usize pitch, bool bgra, std::span<const u8> rows) {
  const std::optional<std::string>& f = folder();
  if (!f) return;
  const u32 w = std::max<u32>(width / 2, 1);
  const u32 h = std::max<u32>(height / 2, 1);
  // Filter byte 0 per row, then RGB of every other pixel of every other row.
  std::vector<u8> raw;
  raw.reserve((static_cast<usize>(w) * 3 + 1) * h);
  for (usize y = 0; y < h; ++y) {
    raw.push_back(0);
    const u8* row = rows.data() + std::min<usize>(2 * y, static_cast<usize>(height) - 1) * pitch;
    for (usize x = 0; x < w; ++x) {
      const u8* p = row + std::min<usize>(2 * x, static_cast<usize>(width) - 1) * 4;
      if (bgra) {
        raw.insert(raw.end(), {p[2], p[1], p[0]});
      } else {
        raw.insert(raw.end(), p, p + 3);
      }
    }
  }
  std::string path = shader_replace::wpath::join(*f, std::format("{}.png", name));
  auto write = [w, h, raw = std::move(raw), path]() {
    static constexpr u8 kSignature[] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    std::vector<u8> png(std::begin(kSignature), std::end(kSignature));
    std::vector<u8> header;
    for (const u32 v : {w, h}) {
      for (int s = 24; s >= 0; s -= 8) header.push_back(static_cast<u8>(v >> s));
    }
    header.insert(header.end(), {8, 2, 0, 0, 0});  // 8-bit RGB
    chunk(png, "IHDR", header);
    const std::vector<u8> idat = C().compress(raw);
    chunk(png, "IDAT", idat);
    chunk(png, "IEND", {});
    if (const std::optional<std::string> e = C().write_file(path, png)) {
      warn(std::format("capture: picture not saved error={} path={}", *e, shader_replace::wpath::display(path)));
    } else {
      C().log(Level::Trace, std::format("capture: picture saved path={}", shader_replace::wpath::display(path)));
    }
  };
  if (const std::optional<std::string> e = C().spawn("capture", std::move(write))) {
    warn(std::format("capture: picture not saved; no thread for it error={}", *e));
  }
}

void detail::chunk(std::vector<u8>& png, const char (&kind)[5], std::span<const u8> data) {
  const u32 len = static_cast<u32>(data.size());
  for (int s = 24; s >= 0; s -= 8) png.push_back(static_cast<u8>(len >> s));
  const usize start = png.size();
  png.insert(png.end(), kind, kind + 4);
  png.insert(png.end(), data.begin(), data.end());
  const u32 crc = crc32(std::span<const u8>(png).subspan(start));
  for (int s = 24; s >= 0; s -= 8) png.push_back(static_cast<u8>(crc >> s));
}

u32 detail::crc32(std::span<const u8> bytes) noexcept {
  u32 crc = ~u32{0};
  for (const u8 b : bytes) {
    crc ^= b;
    for (int i = 0; i < 8; ++i) crc = (crc >> 1) ^ (0xedb8'8320u & (0u - (crc & 1)));
  }
  return ~crc;
}

std::optional<ReadBack> read_back(ID3D12Device* device, ID3D12GraphicsCommandList* list, ID3D12Resource* texture) {
  return detail::read_back_of(device, list, texture, 0);
}

std::optional<ReadBack> detail::read_back_of(ID3D12Device* device, ID3D12GraphicsCommandList* list,
                                             ID3D12Resource* texture, u32 sub) {
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
  u64 total = 0;
  const D3D12_RESOURCE_DESC desc = C().get_desc(texture);
  C().copyable_footprints(device, desc, sub, footprint, total);
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_READBACK;
  D3D12_RESOURCE_DESC buffer_desc{};
  buffer_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  buffer_desc.Width = total;
  buffer_desc.Height = 1;
  buffer_desc.DepthOrArraySize = 1;
  buffer_desc.MipLevels = 1;
  buffer_desc.SampleDesc = DXGI_SAMPLE_DESC{1, 0};
  buffer_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  ID3D12Resource* buffer = nullptr;
  if (FAILED(C().create_committed(device, heap, D3D12_HEAP_FLAG_NONE, buffer_desc, D3D12_RESOURCE_STATE_COPY_DEST,
                                  &buffer))) {
    return std::nullopt;
  }
  if (buffer == nullptr) return std::nullopt;
  C().committed(heap, buffer);
  D3D12_TEXTURE_COPY_LOCATION to{};
  to.pResource = buffer;
  to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  to.PlacedFootprint = footprint;
  D3D12_TEXTURE_COPY_LOCATION from{};
  from.pResource = texture;
  from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  from.SubresourceIndex = sub;
  C().copy_texture_region(list, to, from);
  return ReadBack{buffer, footprint};
}

void save_read_back(u64 frame, ID3D12Resource* buffer, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& footprint) {
  const D3D12_SUBRESOURCE_FOOTPRINT& f = footprint.Footprint;
  bool bgra = false;
  switch (f.Format) {
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
      bgra = false;
      break;
    case DXGI_FORMAT_B8G8R8A8_UNORM:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
      bgra = true;
      break;
    default:
      warn(std::format("capture: picture not saved; not 8-bit colour format={}", static_cast<i32>(f.Format)));
      return;
  }
  void* data = nullptr;
  if (FAILED(C().map(buffer, &data))) return;
  const usize len = static_cast<usize>(f.RowPitch) * static_cast<usize>(f.Height);
  save(frame, f.Width, f.Height, f.RowPitch, bgra, std::span<const u8>(static_cast<const u8*>(data), len));
  C().unmap(buffer);
}

std::vector<u8> zlib_stored(std::span<const u8> raw) {
  std::vector<u8> out;
  const usize blocks = raw.empty() ? 1 : (raw.size() + 65534) / 65535;
  out.reserve(raw.size() + blocks * 5 + 6);
  // CMF: deflate, 32 KiB window; FLG: no dictionary, the fastest level, check bits (0x7801 % 31 == 0).
  out.insert(out.end(), {0x78, 0x01});
  usize at = 0;
  do {
    const usize len = std::min<usize>(raw.size() - at, 65535);
    const bool last = at + len == raw.size();
    // BFINAL, BTYPE 00 (stored); the rest of the byte is the padding to the boundary.
    out.push_back(last ? 1 : 0);
    out.insert(out.end(), {static_cast<u8>(len), static_cast<u8>(len >> 8), static_cast<u8>(~len),
                           static_cast<u8>(~len >> 8)});
    out.insert(out.end(), raw.begin() + static_cast<std::ptrdiff_t>(at),
               raw.begin() + static_cast<std::ptrdiff_t>(at + len));
    at += len;
  } while (at < raw.size());
  // Adler-32, big-endian.
  u32 a = 1;
  u32 b = 0;
  usize i = 0;
  while (i < raw.size()) {
    // 5552: the most bytes before b can pass 2^32 (zlib's NMAX).
    const usize end = std::min<usize>(raw.size(), i + 5552);
    for (; i < end; ++i) {
      a += raw[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  const u32 adler = (b << 16) | a;
  for (int s = 24; s >= 0; s -= 8) out.push_back(static_cast<u8>(adler >> s));
  return out;
}

void fill_gpu_hooks(hle::GpuHooks& hooks) { hooks.capture_key = &key; }

void install() {
  queue::QueueHooks q = queue::queue_hooks();
  q.capture_frame_drew = &frame_drew;
  queue::set_queue_hooks(q);
  hle::GpuHooks h = hle::gpu_hooks();
  fill_gpu_hooks(h);
  hle::set_gpu_hooks(h);
}

u64 detail::now() noexcept { return g_now.load(kRelaxed); }

u64 detail::world() noexcept { return g_world.load(kRelaxed); }

void detail::forget_for_tests() noexcept {
  g_folder.forget();
  g_frames.forget();
  g_list.forget();
  g_world_on.forget();
  g_every.forget();
  g_now.store(kNone, kRelaxed);
  g_world.store(kNone, kRelaxed);
  g_checked.store(kNone, kRelaxed);
  g_last.store(0, kRelaxed);
}

}  // namespace larp::gpu::capture
