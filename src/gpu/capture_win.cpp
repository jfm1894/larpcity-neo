// capture.rs's real calls (gpu-mods-d-5): the environment as OsString's (shader_replace's), larp_core::switch::on,
// queue::presented, std::fs::remove_file and std::fs::write (their io::Error Display: "<system message> (os error
// N)"), the stored-block zlib stream (gpu/capture.h's known difference), a thread named as the Rust's, the log
// (target larp_gpu::capture), and the D3D12 calls of read_back_of/save_read_back with hostmem's count.
// shader_replace.h first: its `interface` names are a macro once windows.h is in (capture.h).
#include "larp/gpu/shader_replace.h"
#include "larp/gpu/capture.h"

#include <algorithm>
#include <format>
#include <functional>
#include <string>
#include <system_error>
#include <utility>

#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/queue.h"

namespace larp::gpu::capture {

namespace {

std::string os_error(u32 code) {
  std::string text = std::system_category().message(static_cast<int>(code));
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ')) text.pop_back();
  return text + " (os error " + std::to_string(code) + ")";
}

// WTF-8 to UTF-16, a lone surrogate's three bytes kept as it (OsStr's encoding).
std::wstring wide_of(std::string_view s) {
  std::wstring out;
  usize i = 0;
  while (i < s.size()) {
    const auto c = static_cast<u8>(s[i]);
    u32 cp = c;
    usize n = 1;
    if (c >= 0xF0 && i + 3 < s.size()) {
      cp = ((c & 0x07u) << 18) | ((static_cast<u8>(s[i + 1]) & 0x3Fu) << 12) |
           ((static_cast<u8>(s[i + 2]) & 0x3Fu) << 6) | (static_cast<u8>(s[i + 3]) & 0x3Fu);
      n = 4;
    } else if (c >= 0xE0 && i + 2 < s.size()) {
      cp = ((c & 0x0Fu) << 12) | ((static_cast<u8>(s[i + 1]) & 0x3Fu) << 6) | (static_cast<u8>(s[i + 2]) & 0x3Fu);
      n = 3;
    } else if (c >= 0xC0 && i + 1 < s.size()) {
      cp = ((c & 0x1Fu) << 6) | (static_cast<u8>(s[i + 1]) & 0x3Fu);
      n = 2;
    }
    if (cp >= 0x10000) {
      out += static_cast<wchar_t>(0xD800 + ((cp - 0x10000) >> 10));
      out += static_cast<wchar_t>(0xDC00 + ((cp - 0x10000) & 0x3FF));
    } else {
      out += static_cast<wchar_t>(cp);
    }
    i += n;
  }
  return out;
}

// larp_core::switch::on: unset or an off word is off; an on word on; anything else on, with a warning.
bool switch_on(std::string_view name) {
  const std::optional<std::string> raw = shader_replace::real_replace_calls().env(name);
  if (!raw) return false;
  std::string said(switches::detail::trimmed(*raw));
  for (char& ch : said) {
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
  }
  if (said == "1" || said == "on" || said == "true" || said == "yes") return true;
  if (said.empty() || said == "0" || said == "off" || said == "false" || said == "no") return false;
  std::string quoted = "\"";
  for (const char ch : *raw) {
    if (ch == '"' || ch == '\\') quoted.push_back('\\');
    quoted.push_back(ch);
  }
  quoted.push_back('"');
  log_text(Level::Warn, "larp_core::switch",
           std::format("{}: {} is not a switch word, read as on; use 1 or 0", name, quoted));
  return true;
}

bool remove_file(std::string_view path) { return DeleteFileW(wide_of(path).c_str()) != 0; }

std::optional<std::string> write_file(std::string_view path, std::span<const u8> bytes) {
  const HANDLE file = CreateFileW(wide_of(path).c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE) return os_error(GetLastError());
  std::optional<std::string> error;
  usize at = 0;
  while (at < bytes.size()) {
    const DWORD want = static_cast<DWORD>(std::min<usize>(bytes.size() - at, 0x4000'0000));
    DWORD wrote = 0;
    if (!WriteFile(file, bytes.data() + at, want, &wrote, nullptr)) {
      error = os_error(GetLastError());
      break;
    }
    if (wrote == 0) {
      error = "failed to write whole buffer";
      break;
    }
    at += wrote;
  }
  CloseHandle(file);
  return error;
}

DWORD WINAPI run_work(void* param) {
  auto* work = static_cast<std::function<void()>*>(param);
  (*work)();
  delete work;
  return 0;
}

// std::thread::Builder::new().name(name).spawn(work): the Rust's default stack (2 MiB reserved).
std::optional<std::string> spawn(std::string_view name, std::function<void()> work) {
  auto* owned = new std::function<void()>(std::move(work));
  const HANDLE thread = CreateThread(nullptr, 2 * 1024 * 1024, &run_work, owned, STACK_SIZE_PARAM_IS_A_RESERVATION,
                                     nullptr);
  if (thread == nullptr) {
    const DWORD code = GetLastError();
    delete owned;
    return os_error(code);
  }
  SetThreadDescription(thread, wide_of(name).c_str());
  CloseHandle(thread);
  return std::nullopt;
}

}  // namespace

CaptureCalls real_capture_calls() {
  CaptureCalls c;
  c.env = shader_replace::real_replace_calls().env;
  c.switch_on = &switch_on;
  c.presented = [] { return queue::presented(); };
  c.remove_file = &remove_file;
  c.write_file = &write_file;
  c.compress = &zlib_stored;
  c.spawn = &spawn;
  c.log = [](Level level, std::string_view text) { log_text(level, "larp_gpu::capture", text); };
  c.get_desc = [](ID3D12Resource* resource) { return resource->GetDesc(); };
  c.copyable_footprints = [](ID3D12Device* device, const D3D12_RESOURCE_DESC& desc, u32 sub,
                             D3D12_PLACED_SUBRESOURCE_FOOTPRINT& footprint, u64& total) {
    device->GetCopyableFootprints(&desc, sub, 1, 0, &footprint, nullptr, nullptr, &total);
  };
  c.create_committed = [](ID3D12Device* device, const D3D12_HEAP_PROPERTIES& heap, D3D12_HEAP_FLAGS flags,
                          const D3D12_RESOURCE_DESC& desc, D3D12_RESOURCE_STATES state, ID3D12Resource** out) {
    *out = nullptr;
    return device->CreateCommittedResource(&heap, flags, &desc, state, nullptr, __uuidof(ID3D12Resource),
                                           reinterpret_cast<void**>(out));
  };
  c.committed = [](const D3D12_HEAP_PROPERTIES& heap, ID3D12Resource* resource) {
    hostmem::committed(hostmem::Pool::Diagnostics, heap, resource);
  };
  c.copy_texture_region = [](ID3D12GraphicsCommandList* list, const D3D12_TEXTURE_COPY_LOCATION& to,
                             const D3D12_TEXTURE_COPY_LOCATION& from) {
    list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
  };
  c.map = [](ID3D12Resource* resource, void** data) { return resource->Map(0, nullptr, data); };
  c.unmap = [](ID3D12Resource* resource) { resource->Unmap(0, nullptr); };
  return c;
}

}  // namespace larp::gpu::capture
