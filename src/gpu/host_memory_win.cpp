// host.rs's reads and writes of title memory: the real MemoryCalls (the kernel's read and write of this process,
// VirtualQuery, WaitForSingleObject; regions, bufobj and shadow's own). pieces, watch, texture, safecopy and stall are
// not ported: their entries stay unset (host_memory.h says what that means).
#include "larp/gpu/host_memory.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "larp/gpu/bufobj.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/shadow_copy.h"

namespace larp::gpu::host {

namespace {

bool real_read_process(const u8* src, u8* dst, usize len) {
  SIZE_T done = 0;
  return ReadProcessMemory(GetCurrentProcess(), src, dst, len, &done) != 0;
}

// ntdll's NtWriteVirtualMemory(process, address, bytes, length, written out): it changes no protection, and asks
// nothing of the pages first (WriteProcessMemory does, as VirtualQuery: milliseconds a call in the title's pools).
using NtWrite = LONG(NTAPI*)(HANDLE, PVOID, const void*, SIZE_T, SIZE_T*);
i32 real_write_virtual(u8* at, const u8* from, usize len) {
  static const NtWrite write = [] {
    const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    return ntdll == nullptr ? nullptr
                            : reinterpret_cast<NtWrite>(reinterpret_cast<void*>(GetProcAddress(ntdll, "NtWriteVirtualMemory")));
  }();
  if (write == nullptr) return static_cast<i32>(0xC000'0002u);  // STATUS_NOT_IMPLEMENTED
  SIZE_T done = 0;
  return static_cast<i32>(write(GetCurrentProcess(), at, from, len, &done));
}

bool real_query(const u8* at, MemoryInfo* out) {
  MEMORY_BASIC_INFORMATION info{};
  if (VirtualQuery(at, &info, sizeof info) != sizeof info) {
    *out = MemoryInfo{};
    return false;
  }
  out->base = reinterpret_cast<usize>(info.BaseAddress);
  out->region = info.RegionSize;
  out->state = info.State;
  out->protect = info.Protect;
  return true;
}

u32 real_wait(void* event, u32 ms) { return WaitForSingleObject(static_cast<HANDLE>(event), ms); }

bool real_touches_taken(usize at, usize len) { return regions::touches_taken(at, len); }
void real_stale_read(usize at, usize len, const std::source_location& from) { regions::stale_read(at, len, from); }
void real_layer_writes(usize at, usize len) { bufobj::layer_writes(at, len); }
void real_race(usize kind, const std::string& what) { shadow::race(kind, what); }

}  // namespace

MemoryCalls real_memory_calls() noexcept {
  MemoryCalls c;
  c.read_process = real_read_process;
  c.write_virtual = real_write_virtual;
  c.query = real_query;
  c.wait = real_wait;
  c.touches_taken = real_touches_taken;
  c.stale_read = real_stale_read;
  c.layer_writes = real_layer_writes;
  c.race = real_race;
  return c;
}

}  // namespace larp::gpu::host
