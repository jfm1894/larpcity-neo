// rt.rs's memory: the real PoolCalls (gpu/rt_memory.h); ready/made and buffer are rt_ready.h's, end_at, ended_in
// and gone_at rt_map.h's, arrays_end rt_record.h's.
#include <windows.h>
#include <d3d12.h>

#include <format>
#include <memory>
#include <string>
#include <utility>

#include "larp/core/log.h"
#include "larp/gpu/bvh.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/pager.h"
#include "larp/gpu/rt_map.h"
#include "larp/gpu/rt_memory.h"
#include "larp/gpu/rt_ready.h"
#include "larp/gpu/rt_record.h"
#include "larp/gpu/sparse.h"

namespace larp::gpu::rt {

namespace {

ID3D12Resource* res(const HostRef& r) { return static_cast<ID3D12Resource*>(r.get()); }
std::shared_ptr<sparse::Sparse> sp(const Reserved& r) { return std::static_pointer_cast<sparse::Sparse>(r); }

}  // namespace

PoolCalls real_pool_calls() noexcept {
  PoolCalls c;
  c.ready = [] { return rt::ready() != nullptr; };
  c.made = [] { return rt::made() != nullptr; };
  c.buffer = [](u64 size, u32 state, const char* what) { return rt::buffer(size, state, what); };
  c.end_at = [](u64 at) { rt::end_at(at); };
  c.ended_in = [](u64 at, u64 len) { rt::ended_in(at, len); };
  c.gone_at = [](u64 dest) { rt::gone_at(dest); };
  c.arrays_end = [](u64 at, u64 len) { rt::arrays_end(at, len); };
  c.sparse_make = [](u64 size, u64 chunk, u32 state, sparse::Class k) -> Reserved {
    return sparse::Sparse::make(size, chunk, state, k);
  };
  c.sparse_span = [](const Reserved& r, u64 at, u64 len) -> Held {
    std::optional<sparse::Span> s = sp(r)->span(at, len);
    if (!s) return nullptr;
    return std::make_shared<sparse::Span>(std::move(*s));
  };
  c.sparse_resource = [](const Reserved& r) { return sp(r)->resource(); };
  c.sparse_whole = [](sparse::Class k) { sparse::whole(k); };
  c.note_buffer = [](const char* what, const HostRef& b, u64 size) { host::note_buffer(what, res(b), size); };
  c.name = [](const HostRef& b, const std::string& text) { host::name(b.get(), [&text] { return text; }); };
  c.gpu = [](const HostRef& b) -> u64 { return res(b)->GetGPUVirtualAddress(); };
  c.width = [](const HostRef& b) -> u64 { return res(b)->GetDesc().Width; };
  c.meets_window = [](u64 at, u64 len) { return pager::meets_window(at, len); };
  c.in_arena = [](u64 at) { return bvh::in_arena(at); };
  c.handed_out = [](u64 at) { return bvh::handed_out(at); };
  c.retire = [](HostRef b) { host::retire(std::move(b)); };
  c.retire_block = [](HostRef b, Reserved r) { host::retire(std::pair<HostRef, Reserved>(std::move(b), std::move(r))); };
  c.said_aside = [](usize tries, u64 size) {
    LARP_LOG(Warn, "gpu",
             "host ray tracing: every structure buffer made met streamed memory's address range; none is made",
             log_arg("tries", tries), log_arg("size", size));
  };
  c.said_block_title = [](u64 size) {
    LARP_LOG(Warn, "gpu",
             "host ray tracing: no buffer for a block of the title's structure memory; the title's function makes it "
             "in title memory, and no structure is built in it",
             log_arg("size", size));
  };
  c.said_freed_neither = [](u64 at) {
    LARP_LOG(Warn, "gpu",
             "host ray tracing: the title frees structure memory at an address that is neither a range its arena "
             "handed out nor a block; the title's function frees it (the first 8 are said)",
             log_arg("at", std::format("{:#x}", at)));
  };
  c.said_larger = [](u64 at, u64 need, u64 range, const char* what) {
    LARP_LOG(Warn, "gpu",
             "host ray tracing: a structure's host size is larger than the range the title gave it; refused "
             "(the first 8 are said)",
             log_arg("at", std::format("{:#x}", at)), log_arg("host", need), log_arg("range", range),
             log_arg("what", what));
  };
  c.said_met = [](u64 n) {
    LARP_LOG(Warn, "gpu", "host ray tracing: structure buffers made before streamed memory's range was reserved meet it",
             log_arg("n", n));
  };
  c.said_block_made = [](u64 at, u64 size) {
    LARP_LOG(Trace, "gpu", "host ray tracing: a block of the title's structure memory made",
             log_arg("at", std::format("{:#x}", at)), log_arg("size", size));
  };
  c.env_pool_mb = []() -> std::optional<std::string> {
    const wchar_t* name = L"LARP_RT_POSITIONS_MB";
    const DWORD n = GetEnvironmentVariableW(name, nullptr, 0);
    if (n == 0) return std::nullopt;
    std::wstring w(n, L'\0');
    const DWORD got = GetEnvironmentVariableW(name, w.data(), n);
    if (got == 0 || got >= n) return got == 0 ? std::optional<std::string>(std::string()) : std::nullopt;
    w.resize(got);
    const int bytes = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, w.data(), static_cast<int>(w.size()), nullptr,
                                          0, nullptr, nullptr);
    if (bytes <= 0) return std::nullopt;
    std::string out(static_cast<usize>(bytes), '\0');
    WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, w.data(), static_cast<int>(w.size()), out.data(), bytes,
                        nullptr, nullptr);
    return out;
  };
  return c;
}

}  // namespace larp::gpu::rt
