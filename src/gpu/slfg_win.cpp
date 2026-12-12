// slfg.rs's real calls and install() (frame generation f6b): the environment and the file system as the Rust's std
// reads them (shader_replace's real entries: WTF-8 text), std::path::absolute (GetFullPathNameW) and
// std::fs::canonicalize (the final path of the opened file), dlss::model_folder, WinVerifyTrust and the loader
// (wintrust.dll and dxgi.dll from System32, as the host loads dxgi), DXGI's factories and cards, the device's LUID and
// queue, AddRef/Release. install() sets them, and slfg's entries of PresentHooks, host's CreateCalls, PresentCalls and
// ShowCalls (each table read, its slfg entries set, put back). Nothing calls install() before host-21.
// shader_replace.h first: windows.h (through host_device.h) defines `interface`, a name it uses.
#include "larp/gpu/shader_replace.h"
#include "larp/gpu/slfg.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <softpub.h>
#include <wintrust.h>

#include <string>
#include <system_error>
#include <vector>

#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_present.h"
#include "larp/gpu/host_show.h"
#include "larp/gpu/present_hooks.h"

namespace larp::gpu::slfg {

namespace {

namespace wpath = shader_replace::wpath;

// Rust's io::Error Display of an OS error.
std::string os_error(u32 code) {
  std::string text = std::system_category().message(static_cast<int>(code));
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ')) text.pop_back();
  return text + " (os error " + std::to_string(code) + ")";
}

// WTF-8 to UTF-16 (an encoded surrogate kept), and back.
std::wstring wide_of(std::string_view p) {
  std::wstring out;
  for (usize i = 0; i < p.size();) {
    const auto b = static_cast<unsigned char>(p[i]);
    u32 c = b;
    usize n = 1;
    if (b >= 0xF0 && i + 3 < p.size()) {
      c = ((b & 0x07u) << 18) | ((static_cast<u32>(p[i + 1]) & 0x3Fu) << 12) |
          ((static_cast<u32>(p[i + 2]) & 0x3Fu) << 6) | (static_cast<u32>(p[i + 3]) & 0x3Fu);
      n = 4;
    } else if (b >= 0xE0 && i + 2 < p.size()) {
      c = ((b & 0x0Fu) << 12) | ((static_cast<u32>(p[i + 1]) & 0x3Fu) << 6) | (static_cast<u32>(p[i + 2]) & 0x3Fu);
      n = 3;
    } else if (b >= 0xC0 && i + 1 < p.size()) {
      c = ((b & 0x1Fu) << 6) | (static_cast<u32>(p[i + 1]) & 0x3Fu);
      n = 2;
    }
    if (c >= 0x10000) {
      c -= 0x10000;
      out += static_cast<wchar_t>(0xD800 + (c >> 10));
      out += static_cast<wchar_t>(0xDC00 + (c & 0x3FF));
    } else {
      out += static_cast<wchar_t>(c);
    }
    i += n;
  }
  return out;
}
std::string wtf8_of(std::wstring_view w) {
  std::string out;
  for (usize i = 0; i < w.size(); ++i) {
    u32 c = w[i];
    if (c >= 0xD800 && c < 0xDC00 && i + 1 < w.size() && w[i + 1] >= 0xDC00 && w[i + 1] < 0xE000) {
      c = 0x10000 + ((c - 0xD800) << 10) + (static_cast<u32>(w[i + 1]) - 0xDC00);
      ++i;
    }
    if (c < 0x80) {
      out += static_cast<char>(c);
    } else if (c < 0x800) {
      out += static_cast<char>(0xC0 | (c >> 6));
      out += static_cast<char>(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
      out += static_cast<char>(0xE0 | (c >> 12));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (c & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (c >> 18));
      out += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (c & 0x3F));
    }
  }
  return out;
}

template <class F>
F system_entry(const wchar_t* dll, const char* name) {
  HMODULE m = LoadLibraryExW(dll, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (m == nullptr) return nullptr;
  return reinterpret_cast<F>(GetProcAddress(m, name));
}

std::optional<std::string> real_env(std::string_view name) {
  return shader_replace::real_replace_calls().env(name);
}
std::optional<std::string> real_exe_dir() {
  const auto exe = shader_replace::real_replace_calls().current_exe();
  if (!exe) return std::nullopt;
  const auto parent = wpath::parent(*exe);
  if (!parent) return std::nullopt;
  return std::string(*parent);
}
bool real_is_file(const std::string& p) { return shader_replace::real_replace_calls().is_file(p); }
bool real_is_dir(const std::string& p) { return shader_replace::real_replace_calls().is_dir(p); }

// std::path::absolute on Windows: an empty path refused, a verbatim one as it is, else GetFullPathNameW.
std::expected<std::string, std::string> real_absolute(const std::string& p) {
  if (p.empty()) return std::unexpected(std::string("cannot make an empty path absolute"));
  if (p.starts_with("\\\\?\\")) return p;
  const std::wstring w = wide_of(p);
  std::wstring buf(512, L'\0');
  for (;;) {
    SetLastError(0);
    const DWORD n = GetFullPathNameW(w.c_str(), static_cast<DWORD>(buf.size()), buf.data(), nullptr);
    if (n == 0) return std::unexpected(os_error(GetLastError()));
    if (n < buf.size()) return wtf8_of(std::wstring_view(buf.data(), n));
    buf.resize(n);
  }
}

// std::fs::canonicalize on Windows: the opened file's final path (verbatim, as GetFinalPathNameByHandleW gives it).
std::optional<std::string> real_canonicalize(const std::string& p) {
  const std::wstring w = wide_of(p);
  HANDLE f = CreateFileW(w.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                         FILE_FLAG_BACKUP_SEMANTICS, nullptr);
  if (f == INVALID_HANDLE_VALUE) return std::nullopt;
  std::wstring buf(512, L'\0');
  std::optional<std::string> out;
  for (;;) {
    const DWORD n = GetFinalPathNameByHandleW(f, buf.data(), static_cast<DWORD>(buf.size()), VOLUME_NAME_DOS);
    if (n == 0) break;
    if (n < buf.size()) {
      out = wtf8_of(std::wstring_view(buf.data(), n));
      break;
    }
    buf.resize(n);
  }
  CloseHandle(f);
  return out;
}

std::optional<std::string> real_model_folder() { return dlss::model_folder(); }

// WinVerifyTrust (WINTRUST_ACTION_GENERIC_VERIFY_V2, no UI, no revocation, cache-only URLs), then its state closed.
i32 real_verify_trust(const std::u16string& file) {
  using Verify = LONG(WINAPI*)(HWND, GUID*, LPVOID);
  static const Verify verify = system_entry<Verify>(L"wintrust.dll", "WinVerifyTrust");
  if (verify == nullptr) return static_cast<i32>(TRUST_E_PROVIDER_UNKNOWN);
  WINTRUST_FILE_INFO info{};
  info.cbStruct = sizeof info;
  info.pcwszFilePath = reinterpret_cast<const wchar_t*>(file.c_str());
  WINTRUST_DATA data{};
  data.cbStruct = sizeof data;
  data.dwUIChoice = WTD_UI_NONE;
  data.fdwRevocationChecks = WTD_REVOKE_NONE;
  data.dwUnionChoice = WTD_CHOICE_FILE;
  data.pFile = &info;
  data.dwStateAction = WTD_STATEACTION_VERIFY;
  data.dwProvFlags = WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE;
  GUID action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
  const LONG code = verify(nullptr, &action, &data);
  data.dwStateAction = WTD_STATEACTION_CLOSE;
  (void)verify(nullptr, &action, &data);
  return static_cast<i32>(code);
}

std::expected<void*, std::string> real_load_library(const std::u16string& file) {
  HMODULE m = LoadLibraryExW(reinterpret_cast<const wchar_t*>(file.c_str()), nullptr,
                             LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (m == nullptr) return std::unexpected(os_error(GetLastError()));
  return static_cast<void*>(m);
}
void* real_get_proc(void* module, const char* name) {
  return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(module), name));
}
void real_free_library(void* module) { FreeLibrary(static_cast<HMODULE>(module)); }

AdapterDesc desc_of(const DXGI_ADAPTER_DESC1& d) {
  AdapterDesc a;
  a.description.assign(reinterpret_cast<const char16_t*>(d.Description), 128);
  a.flags = d.Flags;
  a.luid = Luid{d.AdapterLuid.LowPart, d.AdapterLuid.HighPart};
  return a;
}

std::optional<std::vector<std::optional<AdapterDesc>>> real_adapters_by_preference() {
  using Create = HRESULT(WINAPI*)(UINT, REFIID, void**);
  static const Create create = system_entry<Create>(L"dxgi.dll", "CreateDXGIFactory2");
  IDXGIFactory6* factory = nullptr;
  if (create == nullptr || FAILED(create(0, IID_PPV_ARGS(&factory)))) return std::nullopt;
  std::vector<std::optional<AdapterDesc>> listed;
  for (;;) {
    IDXGIAdapter1* adapter = nullptr;
    if (FAILED(factory->EnumAdapterByGpuPreference(static_cast<UINT>(listed.size()),
                                                   DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)))) {
      break;
    }
    DXGI_ADAPTER_DESC1 d{};
    if (SUCCEEDED(adapter->GetDesc1(&d))) {
      listed.push_back(desc_of(d));
    } else {
      listed.push_back(std::nullopt);
    }
    adapter->Release();
  }
  factory->Release();
  return listed;
}

std::optional<AdapterDesc> real_first_adapter() {
  using Create = HRESULT(WINAPI*)(REFIID, void**);
  static const Create create = system_entry<Create>(L"dxgi.dll", "CreateDXGIFactory1");
  IDXGIFactory1* factory = nullptr;
  if (create == nullptr || FAILED(create(IID_PPV_ARGS(&factory)))) return std::nullopt;
  std::optional<AdapterDesc> out;
  IDXGIAdapter1* adapter = nullptr;
  if (SUCCEEDED(factory->EnumAdapters1(0, &adapter))) {
    DXGI_ADAPTER_DESC1 d{};
    if (SUCCEEDED(adapter->GetDesc1(&d))) out = desc_of(d);
    adapter->Release();
  }
  factory->Release();
  return out;
}

Luid real_adapter_luid(ID3D12Device* device) {
  const LUID l = device->GetAdapterLuid();
  return Luid{l.LowPart, l.HighPart};
}

std::expected<void*, WinError> real_create_queue(void* device) {
  D3D12_COMMAND_QUEUE_DESC desc{};
  desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  ID3D12CommandQueue* queue = nullptr;
  const HRESULT hr = static_cast<ID3D12Device*>(device)->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue));
  if (FAILED(hr)) return std::unexpected(host::error_from_thread(hr));
  return static_cast<void*>(queue);
}

void real_add_ref(void* object) { static_cast<IUnknown*>(object)->AddRef(); }
void real_release(void* object) { static_cast<IUnknown*>(object)->Release(); }

}  // namespace

void install() {
  SlfgCalls c = slfg_calls();
  c.env = &real_env;
  c.exe_dir = &real_exe_dir;
  c.is_file = &real_is_file;
  c.is_dir = &real_is_dir;
  c.absolute = &real_absolute;
  c.canonicalize = &real_canonicalize;
  c.model_folder = &real_model_folder;
  c.verify_trust = &real_verify_trust;
  c.load_library = &real_load_library;
  c.get_proc = &real_get_proc;
  c.free_library = &real_free_library;
  c.adapters_by_preference = &real_adapters_by_preference;
  c.first_adapter = &real_first_adapter;
  c.adapter_luid = &real_adapter_luid;
  c.create_queue = &real_create_queue;
  c.add_ref = &real_add_ref;
  c.release = &real_release;
  // log, asked_count, for_streamline and mfg's stay as they are (core log; dlssfg's are f7's; mfg's own).
  set_slfg_calls(c);

  present::PresentHooks hooks = present::present_hooks();
  hooks.slfg_live = [] { return live(); };
  hooks.slfg_shown_per_frame = [] { return shown_per_frame(); };
  hooks.slfg_reflex_ready = [] { return reflex_ready(); };
  hooks.slfg_reflex_set = &reflex_set;
  hooks.slfg_pcl_marker = &pcl_marker;
  hooks.slfg_reflex_sleep = &reflex_sleep;
  present::set_present_hooks(hooks);

  host::CreateCalls create = host::create_calls();
  create.streamline = &backend_streamline;
  create.slfg_init = &init;
  create.slfg_device_made = &device_made;
  host::set_create_calls(create);

  host::PresentCalls present = host::present_calls();
  present.slfg_ready = [] { return ready(); };
  present.slfg_buffers = &buffers;
  present.slfg_swap_chain_factory = &swap_chain_factory;
  present.slfg_swap_chain_made = &swap_chain_made;
  host::set_present_calls(present);

  host::ShowCalls show = host::show_calls();
  show.slfg_resizing = &resizing;
  show.slfg_live = [] { return live(); };
  show.slfg_before_present = &before_present;
  show.slfg_after_present = &after_present;
  host::set_show_calls(show);
}

}  // namespace larp::gpu::slfg
