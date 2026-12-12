// Buffer shader resource views by byte offset: the device's ID3D12Device15 and the view (byteviews.rs 35-41, 55-162;
// gpu-host-g7). See byteviews.h.
#include "larp/gpu/byteviews.h"

#include <windows.h>

#include <d3d12.h>

#include <atomic>
#include <format>
#include <mutex>
#include <string>

#include "larp/core/log.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/host_device.h"

namespace larp::gpu::byteviews {

namespace {

static_assert(sizeof(ByteDesc) == sizeof(D3D12_SHADER_RESOURCE_VIEW_DESC));

// ID3D12Device15.
constexpr GUID kDevice15 = {0x76cff76f, 0x1e9b, 0x4450, {0x8c, 0xdc, 0x34, 0xf1, 0xaf, 0x78, 0x8e, 0x5b}};
// D3D12_FEATURE_D3D12_OPTIONS22.
constexpr D3D12_FEATURE kOptions22 = static_cast<D3D12_FEATURE>(65);

using TryCreate = HRESULT(STDMETHODCALLTYPE*)(void* self, ID3D12Resource* buffer, const ByteDesc* desc,
                                              D3D12_CPU_DESCRIPTOR_HANDLE at);

// The device as ID3D12Device15, with its TryCreateShaderResourceView (the reference kept for the process, as the
// Rust's OnceLock keeps it).
struct ByOffset {
  IUnknown* device = nullptr;
  TryCreate create = nullptr;
};

void info(const std::string& text) { log_text(Level::Info, "larp_gpu::byteviews", text); }

// The Rust's {:?} of a String: quoted, with \" \\ and the control characters escaped.
std::string debug_quoted(std::string_view s) {
  std::string out = "\"";
  for (const char ch : s) {
    switch (ch) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(ch) < 0x20 || ch == 0x7f) {
          out += std::format("\\u{{{:x}}}", static_cast<unsigned char>(ch));
        } else {
          out += ch;
        }
    }
  }
  return out + "\"";
}

std::string message_of(const host::WinError& e) { return e.info ? *e.info : host::system_message(e.code()); }

// LARP_BYTE_VIEWS as std::env::var reads it: none if unset or not valid Unicode (an empty value is taken as unset:
// either way the views stay on).
std::optional<std::string> env_value() {
  const DWORD n = GetEnvironmentVariableW(L"LARP_BYTE_VIEWS", nullptr, 0);
  if (n == 0) return std::nullopt;
  std::wstring w(n, L'\0');
  const DWORD got = GetEnvironmentVariableW(L"LARP_BYTE_VIEWS", w.data(), n);
  if (got == 0 || got >= n) return std::nullopt;
  w.resize(got);
  const int len = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, w.data(), static_cast<int>(w.size()), nullptr, 0,
                                      nullptr, nullptr);
  if (len <= 0) return std::nullopt;
  std::string s(static_cast<usize>(len), '\0');
  WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, w.data(), static_cast<int>(w.size()), s.data(), len, nullptr,
                      nullptr);
  return s;
}

// Asked of the host device once, and said.
const ByOffset* by_offset(ID3D12Device* device) {
  static std::once_flag once;
  static std::optional<ByOffset> made;
  std::call_once(once, [&] {
    const std::optional<std::string> value = env_value();
    if (off_by(value ? std::optional<std::string_view>(*value) : std::nullopt)) {
      info("buffer views by byte offset: off (LARP_BYTE_VIEWS=0), every buffer view is made by element");
      return;
    }
    // D3D12_FEATURE_DATA_D3D12_OPTIONS22: BOOL ShaderExecutionReorderingActuallyReorders,
    // BOOL CreateByteOffsetViewsSupported, UINT Max1DDispatchSize, UINT Max1DDispatchMeshSize.
    i32 options[4] = {};
    const HRESULT asked_hr = device->CheckFeatureSupport(kOptions22, options, sizeof options);
    std::optional<host::WinError> asked;
    if (FAILED(asked_hr)) asked = host::error_from_thread(asked_hr);
    const bool supported = !asked && options[1] != 0;
    void* raw = nullptr;
    const HRESULT q = device->QueryInterface(kDevice15, &raw);
    IUnknown* device15 = SUCCEEDED(q) && raw != nullptr ? static_cast<IUnknown*>(raw) : nullptr;
    const std::string asked_text =
        asked ? std::format("Some(Error {{ code: HRESULT({}), message: {} }})", host::hresult_text(asked->code()),
                            debug_quoted(message_of(*asked)))
              : std::string("None");
    info(std::format(
        "buffer views by byte offset (ID3D12Device15, D3D12_OPTIONS22): without them a view ending past a buffer's "
        "first 4 GiB is refused by Microsoft's runtime, which removes the device device15={} asked={} supported={}",
        device15 != nullptr, asked_text, supported));
    if (device15 == nullptr) return;
    if (!supported) {
      device15->Release();
      return;
    }
    // ID3D12Device15 adds RegisterTrimNotificationCallback, UnregisterTrimNotificationCallback and then
    // TryCreateShaderResourceView to ID3D12Device14's methods. A COM object's first word is its table of methods.
    const auto* table = *reinterpret_cast<TryCreate* const*>(device15);
    made = ByOffset{device15, table[kTryCreateIndex]};
  });
  return made ? &*made : nullptr;
}

}  // namespace

void srv(ID3D12Device* device, ID3D12Resource* buffer, const D3D12_SHADER_RESOURCE_VIEW_DESC* desc, u64 element,
         usize at) {
  // The device is asked at the first call whatever the element (the Rust filters by_offset's answer).
  const ByOffset* const by = element > 0 ? by_offset(device) : (static_cast<void>(by_offset(device)), nullptr);
  const D3D12_CPU_DESCRIPTOR_HANDLE handle{at};
  if (by == nullptr) {
    device->CreateShaderResourceView(buffer, desc, handle);
    return;
  }
  const BufferView view{static_cast<u32>(desc->Format),      desc->Shader4ComponentMapping,
                        desc->Buffer.FirstElement,           desc->Buffer.NumElements,
                        desc->Buffer.StructureByteStride,    static_cast<u32>(desc->Buffer.Flags)};
  const ByteDesc by_bytes_desc = by_bytes(view, element);
  const HRESULT made = by->create(by->device, buffer, &by_bytes_desc, handle);
  if (FAILED(made)) {
    static std::atomic<bool> said{false};
    if (!said.exchange(true)) {
      const host::WinError e = host::error_from_thread(made);
      log_text(Level::Warn, "larp_gpu::byteviews",
               std::format("buffer view by byte offset: refused, its slot is left as it was error={} format={} "
                           "offset={:#x} size={:#x} stride={} flags={}",
                           host::error_text(e), by_bytes_desc.format, by_bytes_desc.offset, by_bytes_desc.size,
                           by_bytes_desc.stride, by_bytes_desc.flags));
    }
  }
}

void fill_byteviews_hooks() noexcept {
  descriptor::host::HostHooks h = descriptor::host::host_hooks();
  h.byteviews_srv = &srv;
  descriptor::host::set_host_hooks(h);
}

}  // namespace larp::gpu::byteviews
