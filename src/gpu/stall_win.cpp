// stall's real calls (the clock, GetCurrentThreadId/GetThreadDescription, frame::current, host::tick and
// submitting_now, queue::held_report, LARP_DATA_DIR's stalls.log, LARP_STALL_S, the log, the "larp-stall" thread)
// and fill_stall_hooks (gpu-host-g2). See stall.h.
#include "larp/gpu/stall.h"

#include <chrono>
#include <cstdio>
#include <thread>

#include "larp/core/log.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/host_clock.h"
#include "larp/gpu/host_land.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/shadow_copy.h"

#include <windows.h>

namespace larp::gpu::stall {

static_assert(host::kDoingIdle == static_cast<u32>(Doing::Idle));
static_assert(host::kDoingLineWait == static_cast<u32>(Doing::LineWait));
static_assert(host::kDoingCardWait == static_cast<u32>(Doing::CardWait));

namespace {

std::optional<std::string> env(const char* name) {
  // The environment as the Rust's std::env::var: UTF-8 (the wide value converted).
  wchar_t wide[64];
  const int n = MultiByteToWideChar(CP_UTF8, 0, name, -1, wide, 64);
  if (n <= 0) return std::nullopt;
  const DWORD len = GetEnvironmentVariableW(wide, nullptr, 0);
  if (len == 0) return std::nullopt;
  std::wstring w(len, L'\0');
  const DWORD got = GetEnvironmentVariableW(wide, w.data(), len);
  w.resize(got);
  const int bytes = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
  std::string out(static_cast<usize>(bytes), '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), out.data(), bytes, nullptr, nullptr);
  return out;
}

std::string utf8(const wchar_t* text, usize n) {
  const int bytes = WideCharToMultiByte(CP_UTF8, 0, text, static_cast<int>(n), nullptr, 0, nullptr, nullptr);
  std::string out(static_cast<usize>(bytes > 0 ? bytes : 0), '\0');
  if (bytes > 0) WideCharToMultiByte(CP_UTF8, 0, text, static_cast<int>(n), out.data(), bytes, nullptr, nullptr);
  return out;
}

// The kept Noteds of the tables' begin/end entries.
void begin_end(Doing what, u64 arg, bool begins) {
  if (begins) {
    doing_begin(what, arg);
  } else {
    doing_end();
  }
}

}  // namespace

StallCalls real_stall_calls() noexcept {
  StallCalls c;
  c.now_ms = []() -> u64 {
    static const auto start = std::chrono::steady_clock::now();
    return static_cast<u64>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count());
  };
  c.thread_id = [] { return static_cast<u32>(GetCurrentThreadId()); };
  c.name_of = [](u32 thread) -> std::string {
    HANDLE handle = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, thread);
    if (handle == nullptr) return {};
    PWSTR text = nullptr;
    std::string name;
    if (SUCCEEDED(GetThreadDescription(handle, &text)) && text != nullptr) {
      usize n = 0;
      while (text[n] != 0 && n < 256) ++n;
      name = utf8(text, n);
      LocalFree(text);
    }
    CloseHandle(handle);
    return name;
  };
  c.frame_current = [] { return frame::current(); };
  c.host_tick = [] { host::tick(); };
  c.submitting_now = [] { return host::submitting_now(); };
  c.held_report = [] { return queue::held_report(); };
  c.data_dir = [] { return env("LARP_DATA_DIR"); };
  c.append_file = [](const std::string& dir, const std::vector<std::string>& lines) {
    std::FILE* f = nullptr;
    const std::string path = dir + "\\stalls.log";
    if (fopen_s(&f, path.c_str(), "ab") != 0 || f == nullptr) return false;
    for (const std::string& l : lines) {
      std::fwrite(l.data(), 1, l.size(), f);
      std::fputc('\n', f);
    }
    std::fclose(f);
    return true;
  };
  c.stall_s = [] { return env("LARP_STALL_S"); };
  c.warn = [](const std::string& text) { log_text(larp::Level::Warn, "larp_gpu::stall", text); };
  c.spawn = [](void (*body)()) {
    try {
      std::thread t([body] {
        SetThreadDescription(GetCurrentThread(), L"larp-stall");
        body();
      });
      t.detach();
    } catch (...) {
    }
  };
  c.sleep_ms = [](u32 ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); };
  return c;
}

void fill_stall_hooks() noexcept {
  frame::FrameHooks f = frame::frame_hooks();
  f.stall_start = &start;
  frame::set_frame_hooks(f);

  host::MemoryCalls m = host::memory_calls();
  m.stall_doing = [](u32 what, u64 arg) { doing_begin(static_cast<Doing>(what), arg); };
  m.stall_done = [] { doing_end(); };
  host::set_memory_calls(m);

  host::LandCalls l = host::land_calls();
  l.stall_doing = [](u32 what, u64 arg) { doing_begin(static_cast<Doing>(what), arg); };
  l.stall_done = [] { doing_end(); };
  host::set_land_calls(l);

  pipeline::PipelineHooks p = pipeline::pipeline_hooks();
  p.stall_doing = [](pipeline::Doing what, u64 frame, bool begins) {
    begin_end(what == pipeline::Doing::PipelineWait ? Doing::PipelineWait : Doing::PipelineMake, frame, begins);
  };
  pipeline::set_pipeline_hooks(p);

  queue::QueueHooks q = queue::queue_hooks();
  q.stall_idle = [](bool begins) { begin_end(Doing::Idle, 0, begins); };
  queue::set_queue_hooks(q);

  host::report_hooks().stall_idle = [](bool start) { begin_end(Doing::Idle, 0, start); };

  shadow::WideHooks w = shadow::wide_hooks();
  w.stall_doing = [](shadow::WideDoing what, u64 n, bool start) {
    begin_end(what == shadow::WideDoing::Idle ? Doing::Idle : Doing::WideWait, n, start);
  };
  shadow::set_wide_hooks(w);
}

}  // namespace larp::gpu::stall
