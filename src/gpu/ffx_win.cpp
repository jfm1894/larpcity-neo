// ffx.rs: the FidelityFX loader's entry points, the versions it has, and a
// host texture as the API takes it.
#include "larp/gpu/ffx.h"

#include <windows.h>
#include <d3d12.h>

#include <atomic>
#include <format>
#include <mutex>

#include "env_win.h"
#include "larp/core/switch.h"
#include "larp/gpu/host_planes.h"
#include "larp/gpu/present_hooks.h"

namespace larp::gpu::ffx {

namespace {

std::array<std::atomic<const Api*>, 2> g_api{};

usize index(Library library) noexcept { return static_cast<usize>(library); }

// ffxQueryDescGetVersions.
struct GetVersions {
  Header header;
  u64 create_desc_type = 0;
  void* device = nullptr;
  u64* count = nullptr;
  u64* ids = nullptr;
  const char** names = nullptr;
};
static_assert(sizeof(GetVersions) == 56);

ID3D12Device* host_device() {
  const auto device = present::present_hooks().host_device;
  return device != nullptr ? device() : nullptr;
}

std::wstring wide(std::string_view s) {
  std::wstring out(static_cast<usize>(MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0)),
                   L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), static_cast<int>(out.size()));
  return out;
}

std::string narrow(std::wstring_view s) {
  std::string out(static_cast<usize>(WideCharToMultiByte(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0,
                                                         nullptr, nullptr)),
                  '\0');
  WideCharToMultiByte(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), static_cast<int>(out.size()), nullptr,
                      nullptr);
  return out;
}

bool is_file(const std::string& path) {
  const DWORD attributes = GetFileAttributesW(wide(path).c_str());
  return attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_DIRECTORY) == 0;
}

// The folder `dir_name` beside the executable.
std::expected<std::string, std::string> beside_exe(std::wstring_view dir_name) {
  std::wstring exe(32768, L'\0');
  const DWORD len = GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size()));
  if (len == 0 || len >= exe.size())
    return std::unexpected(std::format("the executable's folder is not known (error {})", GetLastError()));
  exe.resize(len);
  const usize slash = exe.find_last_of(L"\\/");
  if (slash == std::wstring::npos) return std::unexpected(std::string("the executable has no folder"));
  exe.resize(slash + 1);
  exe += dir_name;
  return narrow(exe);
}

// A variable's value unless it is blank.
std::optional<std::string> named(const wchar_t* var) {
  auto value = env::var(var);
  if (value && switches::detail::trimmed(*value).empty()) return std::nullopt;
  return value;
}

std::expected<std::string, std::string> load(Library library) {
  if (host_device() == nullptr) return std::unexpected(std::string("no host D3D12 device"));
  const bool amd = library == Library::Amd;
  const auto path = detail::library_path(library, named(amd ? L"LARP_FSR_PATH" : L"LARP_DITTOSR_PATH"),
                                         beside_exe(amd ? L"fsr" : L"dittosr"), is_file);
  if (!path) return std::unexpected(path.error());
  if (!is_file(*path)) return std::unexpected(std::format("no {}", *path));
  const HMODULE module = LoadLibraryExW(wide(*path).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
  if (module == nullptr) return std::unexpected(std::format("{} could not be loaded", *path));
  void* found[5] = {};
  constexpr const char* kNames[5] = {"ffxCreateContext", "ffxDestroyContext", "ffxConfigure", "ffxQuery", "ffxDispatch"};
  for (usize i = 0; i < 5; ++i) {
    found[i] = reinterpret_cast<void*>(GetProcAddress(module, kNames[i]));
    if (found[i] == nullptr) return std::unexpected(std::format("the FidelityFX loader has no {}", kNames[i]));
  }
  Api* const made = new Api;  // kept for the run
  made->create = reinterpret_cast<decltype(Api::create)>(found[0]);
  made->destroy = reinterpret_cast<decltype(Api::destroy)>(found[1]);
  made->configure = reinterpret_cast<decltype(Api::configure)>(found[2]);
  made->query = reinterpret_cast<decltype(Api::query)>(found[3]);
  made->dispatch = reinterpret_cast<decltype(Api::dispatch)>(found[4]);
  const Api* none = nullptr;
  if (!g_api[index(library)].compare_exchange_strong(none, made)) delete made;
  const auto names = [&](u64 kind) {
    std::vector<std::string> v;
    for (auto& [id, text] : versions(library, kind)) v.push_back(std::move(text));
    return v;
  };
  const std::vector<std::string> upscaler = names(kCreateUpscale);
  return detail::loaded_text(library, *path, upscaler, amd ? names(kCreateFramegeneration) : std::vector<std::string>{});
}

}  // namespace

u32 surface_format(u32 dxgi_format) noexcept {
  switch (static_cast<DXGI_FORMAT>(dxgi_format)) {
    case DXGI_FORMAT_R32G32B32A32_TYPELESS:
      return 1;
    case DXGI_FORMAT_R32G32B32A32_UINT:
      return 2;
    case DXGI_FORMAT_R32G32B32A32_FLOAT:
      return 3;
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
      return 4;
    case DXGI_FORMAT_R32G32_FLOAT:
      return 6;
    case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:
    case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
    case DXGI_FORMAT_R8_UINT:
      return 7;
    case DXGI_FORMAT_R24G8_TYPELESS:
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
    case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
    case DXGI_FORMAT_R32_UINT:
      return 8;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
      return 9;
    case DXGI_FORMAT_R8G8B8A8_UNORM:
      return 10;
    case DXGI_FORMAT_R8G8B8A8_SNORM:
      return 11;
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
      return 12;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
      return 13;
    case DXGI_FORMAT_B8G8R8A8_UNORM:
      return 14;
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
      return 15;
    case DXGI_FORMAT_R11G11B10_FLOAT:
      return 16;
    case DXGI_FORMAT_R10G10B10A2_UNORM:
      return 17;
    case DXGI_FORMAT_R16G16_FLOAT:
      return 18;
    case DXGI_FORMAT_R16G16_UINT:
      return 19;
    case DXGI_FORMAT_R16_FLOAT:
      return 21;
    case DXGI_FORMAT_R16_UINT:
      return 22;
    case DXGI_FORMAT_D16_UNORM:
    case DXGI_FORMAT_R16_UNORM:
      return 23;
    case DXGI_FORMAT_R16_SNORM:
      return 24;
    case DXGI_FORMAT_R8_UNORM:
    case DXGI_FORMAT_A8_UNORM:
      return 25;
    case DXGI_FORMAT_R8G8_UNORM:
      return 26;
    case DXGI_FORMAT_R8G8_UINT:
      return 27;
    case DXGI_FORMAT_R32G8X24_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
    case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT:
    case DXGI_FORMAT_R32_FLOAT:
      return 28;
    case DXGI_FORMAT_R9G9B9E5_SHAREDEXP:
      return 29;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
      return 30;
    case DXGI_FORMAT_R32G32_TYPELESS:
      return 31;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS:
      return 32;
    case DXGI_FORMAT_R16G16_TYPELESS:
      return 33;
    case DXGI_FORMAT_R16_TYPELESS:
      return 34;
    case DXGI_FORMAT_R8_TYPELESS:
      return 35;
    case DXGI_FORMAT_R8G8_TYPELESS:
      return 36;
    case DXGI_FORMAT_R32_TYPELESS:
      return 37;
    case DXGI_FORMAT_R8_SNORM:
      return 39;
    default:
      return 0;
  }
}

Resource resource(ID3D12Resource* texture, u32 state) {
  const D3D12_RESOURCE_DESC desc = texture->GetDesc();
  return Resource{texture,
                  detail::description_of(static_cast<u32>(desc.Dimension), static_cast<u32>(desc.Format),
                                         static_cast<u32>(desc.Flags), desc.Width, desc.Height, desc.DepthOrArraySize,
                                         desc.MipLevels),
                  state};
}

std::string_view name(Library library) noexcept { return library == Library::Amd ? "FSR" : "DittoSR"; }

const Api* api(Library library) noexcept { return g_api[index(library)].load(std::memory_order_acquire); }

std::optional<BackendDx12> backend() {
  ID3D12Device* const device = host_device();
  if (device == nullptr) return std::nullopt;
  return BackendDx12{Header{kCreateBackendDx12, nullptr}, device};
}

std::vector<std::pair<u64, std::string>> versions(Library library, u64 create_desc_type) {
  const Api* const a = api(library);
  ID3D12Device* const device = host_device();
  if (a == nullptr || device == nullptr) return {};
  u64 count = 0;
  GetVersions q;
  q.header.kind = kQueryGetVersions;
  q.create_desc_type = create_desc_type;
  q.device = device;
  q.count = &count;
  if (a->query(nullptr, &q.header) != kOk || count == 0) return {};
  std::vector<u64> ids(static_cast<usize>(count), 0);
  std::vector<const char*> names(static_cast<usize>(count), nullptr);
  q.ids = ids.data();
  q.names = names.data();
  if (a->query(nullptr, &q.header) != kOk) return {};
  std::vector<std::pair<u64, std::string>> out;
  for (usize i = 0; i < ids.size() && i < static_cast<usize>(count); ++i)
    out.emplace_back(ids[i], names[i] != nullptr ? std::string(names[i]) : std::string("?"));
  return out;
}

std::optional<std::string> provider(Library library, Context* context) {
  const Api* const a = api(library);
  if (a == nullptr) return std::nullopt;
  ProviderVersion q;
  q.header.kind = kQueryGetProviderVersion;
  if (a->query(context, &q.header) != kOk || q.name == nullptr) return std::nullopt;
  // CStr::to_string_lossy, as ffx.rs.
  return host::detail::utf8_lossy(q.name);
}

std::expected<std::string, std::string> prepare(Library library) {
  static std::mutex lock;
  static std::array<std::optional<std::expected<std::string, std::string>>, 2> answer;
  const std::lock_guard guard(lock);
  auto& slot = answer[index(library)];
  if (!slot) slot = load(library);
  return *slot;
}

namespace detail {

ResourceDescription description_of(u32 dimension, u32 dxgi_format, u32 flags, u64 width, u32 height,
                                   u16 depth_or_array_size, u16 mip_levels) noexcept {
  constexpr u32 kDepthTarget = 1u << 2;
  constexpr u32 kStencilTarget = 1u << 5;
  constexpr u32 kUav = 1u << 1;
  u32 usage = 0;
  switch (static_cast<DXGI_FORMAT>(dxgi_format)) {
    case DXGI_FORMAT_D16_UNORM:
    case DXGI_FORMAT_D32_FLOAT:
      usage = kDepthTarget;
      break;
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
      usage = kDepthTarget | kStencilTarget;
      break;
    default:
      break;
  }
  if ((flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0) usage |= kUav;
  u32 kind = 0;
  switch (static_cast<D3D12_RESOURCE_DIMENSION>(dimension)) {
    case D3D12_RESOURCE_DIMENSION_TEXTURE1D:
      kind = 1;
      break;
    case D3D12_RESOURCE_DIMENSION_TEXTURE2D:
      kind = depth_or_array_size == 6 ? 3 : 2;
      break;
    case D3D12_RESOURCE_DIMENSION_TEXTURE3D:
      kind = 4;
      break;
    default:
      break;
  }
  return ResourceDescription{kind,   surface_format(dxgi_format), static_cast<u32>(width), height,
                             u32{depth_or_array_size}, u32{mip_levels}, 0, usage};
}

std::expected<std::string, std::string> library_path(Library library, std::optional<std::string> folder,
                                                     std::expected<std::string, std::string> beside,
                                                     bool (*is_file)(const std::string&)) {
  const bool set = folder.has_value();
  if (!set) {
    if (!beside) return std::unexpected(beside.error());
    folder = *beside;
  }
  std::string_view trimmed = *folder;
  while (!trimmed.empty() && (trimmed.back() == '\\' || trimmed.back() == '/')) trimmed.remove_suffix(1);
  if (library == Library::Amd) {
    std::string dll = std::format("{}\\amd_fidelityfx_loader_dx12.dll", trimmed);
    if (!set && !is_file(dll))
      return std::unexpected(std::string("LARP_FSR_PATH unset (and no fsr\\ folder beside the executable)"));
    return dll;
  }
  return std::format("{}\\amd_fidelityfx_dx12.dll", trimmed);
}

std::string loaded_text(Library library, std::string_view path, const std::vector<std::string>& upscaler,
                        const std::vector<std::string>& framegeneration) {
  const auto joined = [](const std::vector<std::string>& v) {
    if (v.empty()) return std::string("none");
    std::string out;
    for (usize i = 0; i < v.size(); ++i) {
      if (i != 0) out += ", ";
      out += v[i];
    }
    return out;
  };
  if (library == Library::Amd)
    return std::format("FidelityFX loader {}; upscaler versions {}; frame generation versions {}", path,
                       joined(upscaler), joined(framegeneration));
  return std::format("DittoSR {}; upscaler versions {}", path, joined(upscaler));
}

void set_api(Library library, const Api* api) noexcept { g_api[index(library)].store(api, std::memory_order_release); }

}  // namespace detail

}  // namespace larp::gpu::ffx
