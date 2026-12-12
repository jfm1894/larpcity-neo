// The part of NVIDIA Streamline's C ABI that slfg calls (port of larp-gpu slfg/abi.rs; SDK 2.14), as the Rust writes
// it down by hand: structures that begin with a chained header (next, type id, version), the features, buffer types
// and options used, and the signatures of the exported and per-feature functions. No NVIDIA header or binary is part
// of this repository; the library is loaded at run time (slfg's load). The offsets the SDK asserts, and the ones the
// Rust asserts as the headers' C++ would lay them out, are asserted here again.
#pragma once

#include <array>
#include <cstddef>
#include <string_view>

#include "larp/core/base.h"

namespace larp::gpu::slfg::abi {

// A structure type id (a GUID).
struct StructType {
  u32 data1 = 0;
  u16 data2 = 0;
  u16 data3 = 0;
  std::array<u8, 8> data4{};
  friend constexpr bool operator==(const StructType&, const StructType&) = default;
};

// The header every chained structure starts with.
struct BaseStructure {
  BaseStructure* next = nullptr;
  StructType kind{};
  usize version = 0;
  [[nodiscard]] static constexpr BaseStructure make(StructType kind, usize version) noexcept {
    return BaseStructure{nullptr, kind, version};
  }
};

inline constexpr StructType kPreferences{0x1ca1'0965, 0xbf8e, 0x432b, {0x8d, 0xa1, 0x67, 0x16, 0xd8, 0x79, 0xfb, 0x14}};
inline constexpr StructType kResource{0x3a9d'70cf, 0x2418, 0x4b72, {0x83, 0x91, 0x13, 0xf8, 0x72, 0x1c, 0x72, 0x61}};
inline constexpr StructType kResourceTag{0x4c6a'5aad, 0xb445, 0x496c, {0x87, 0xff, 0x1a, 0xf3, 0x84, 0x5b, 0xe6, 0x53}};
inline constexpr StructType kConstants{0xdcd3'5ad7, 0x4e4a, 0x4bad, {0xa9, 0x0c, 0xe0, 0xc4, 0x9e, 0xb2, 0x3a, 0xfe}};
inline constexpr StructType kViewportHandle{0x171b'6435, 0x9b3c, 0x4fc8, {0x99, 0x94, 0xfb, 0xe5, 0x25, 0x69, 0xaa, 0xa4}};
inline constexpr StructType kFeatureVersion{0x6d5b'51f0, 0x076b, 0x486d, {0x99, 0x95, 0x5a, 0x56, 0x10, 0x43, 0xf5, 0xc1}};
inline constexpr StructType kAdapterInfo{0x0677'315f, 0xa746, 0x4492, {0x9f, 0x42, 0xcb, 0x61, 0x42, 0xc9, 0xc3, 0xd4}};
inline constexpr StructType kFeatureRequirements{0x6671'4097, 0xac6d, 0x4bc6,
                                                 {0x89, 0x15, 0x1e, 0x0f, 0x55, 0xa6, 0xb6, 0x1f}};
inline constexpr StructType kDlssOptions{0x6ac8'26e4, 0x4c61, 0x4101, {0xa9, 0x2d, 0x63, 0x8d, 0x42, 0x10, 0x57, 0xb8}};
inline constexpr StructType kDlssOptimalSettings{0xef1d'0957, 0xfd58, 0x4df7,
                                                 {0xb5, 0x04, 0x8b, 0x69, 0xd8, 0xaa, 0x6b, 0x76}};
inline constexpr StructType kDlssgOptions{0xfac5'f1cb, 0x2dfd, 0x4f36, {0xa1, 0xe6, 0x3a, 0x9e, 0x86, 0x52, 0x56, 0xc5}};
inline constexpr StructType kDlssgState{0xcc8a'c8e1, 0xa179, 0x44f5, {0x97, 0xfa, 0xe7, 0x41, 0x12, 0xf9, 0xbc, 0x61}};
inline constexpr StructType kReflexOptions{0xf03a'f81a, 0x6d0b, 0x4902, {0xa6, 0x51, 0xc4, 0x96, 0x5e, 0x21, 0x54, 0x34}};
inline constexpr StructType kReflexReport{0x0d56'9b37, 0xa1c8, 0x4453, {0xbe, 0x4d, 0x40, 0xf4, 0xde, 0x57, 0x95, 0x2b}};
inline constexpr StructType kReflexReport2{0x68bb'0632, 0x5e1c, 0x402b, {0x89, 0x9d, 0xb4, 0x9f, 0x63, 0x3c, 0x56, 0xc2}};
inline constexpr StructType kReflexState{0xf0bb'5985, 0xdaf9, 0x4728, {0xb2, 0xfd, 0xae, 0x80, 0xa2, 0xbd, 0x79, 0x89}};

// sl::kSDKVersion of the headers mirrored here (2.14.16).
inline constexpr u64 kSdkVersion = (u64{2} << 48) | (u64{14} << 32) | (u64{16} << 16) | 0xfedc;

// Features (sl::Feature).
inline constexpr u32 kFeatureDlss = 0;
inline constexpr u32 kFeatureReflex = 3;
inline constexpr u32 kFeaturePcl = 4;
inline constexpr u32 kFeatureDlssG = 1000;

// Buffer types (sl::BufferType).
inline constexpr u32 kBufferDepth = 0;
inline constexpr u32 kBufferMotionVectors = 1;
inline constexpr u32 kBufferHudlessColor = 2;
inline constexpr u32 kBufferScalingInputColor = 3;
inline constexpr u32 kBufferScalingOutputColor = 4;
inline constexpr u32 kBufferExposure = 13;
inline constexpr u32 kBufferUiColorAndAlpha = 23;
inline constexpr u32 kBufferBiasCurrentColorHint = 29;

// sl::ResourceType (a char).
inline constexpr u8 kResourceTex2d = 0;

// sl::ResourceLifecycle.
inline constexpr u32 kOnlyValidNow = 0;
inline constexpr u32 kValidUntilPresent = 1;
inline constexpr u32 kValidUntilEvaluate = 2;

// sl::Boolean (a char).
inline constexpr u8 kFalse = 0;
inline constexpr u8 kTrue = 1;
inline constexpr u8 kInvalid = 2;
[[nodiscard]] constexpr u8 boolean(bool value) noexcept { return value ? kTrue : kFalse; }

// sl::INVALID_FLOAT: a value left unset (f32::MAX).
inline constexpr f32 kInvalidFloat = 3.40282347e+38f;

// sl::PreferenceFlags.
inline constexpr u64 kDisableClStateTracking = u64{1} << 0;
inline constexpr u64 kDisableDebugText = u64{1} << 1;
inline constexpr u64 kUseManualHooking = u64{1} << 2;
inline constexpr u64 kUseDxgiFactoryProxy = u64{1} << 5;
inline constexpr u64 kUseFrameBasedResourceTagging = u64{1} << 7;

// sl::LogLevel, sl::LogType.
inline constexpr u32 kLogDefault = 1;
inline constexpr u32 kLogVerbose = 2;
inline constexpr u32 kLogInfo = 0;
inline constexpr u32 kLogWarn = 1;
inline constexpr u32 kLogError = 2;

// sl::RenderAPI, sl::EngineType.
inline constexpr u32 kRenderApiD3d12 = 1;
inline constexpr u32 kEngineCustom = 0;

// sl::DLSSMode.
inline constexpr u32 kDlssOff = 0;
inline constexpr u32 kDlssMaxPerformance = 1;
inline constexpr u32 kDlssBalanced = 2;
inline constexpr u32 kDlssMaxQuality = 3;
inline constexpr u32 kDlssUltraPerformance = 4;
inline constexpr u32 kDlssUltraQuality = 5;
inline constexpr u32 kDlssDlaa = 6;

// sl::DLSSGMode, sl::DLSSGFlags.
inline constexpr u32 kDlssgOff = 0;
inline constexpr u32 kDlssgOn = 1;
inline constexpr u32 kDlssgRetainResourcesWhenOff = 1u << 3;

// sl::ReflexMode.
inline constexpr u32 kReflexOff = 0;
inline constexpr u32 kReflexLowLatency = 1;
inline constexpr u32 kReflexLowLatencyWithBoost = 2;

// sl::PCLMarker.
inline constexpr u32 kSimulationStart = 0;
inline constexpr u32 kSimulationEnd = 1;
inline constexpr u32 kRenderSubmitStart = 2;
inline constexpr u32 kRenderSubmitEnd = 3;
inline constexpr u32 kPresentStart = 4;
inline constexpr u32 kPresentEnd = 5;

using LogCallback = void (*)(u32 kind, const char* message);
// PFunOnAPIErrorCallback: the HRESULT a present returned (a union of HRESULT and VkResult, passed by reference).
using ApiErrorCallback = void (*)(const i32* error);

// sl::Preferences (version 1).
struct Preferences {
  BaseStructure base{};
  bool show_console = false;
  u32 log_level = 0;
  const u16* const* paths_to_plugins = nullptr;
  u32 num_paths_to_plugins = 0;
  const u16* path_to_logs_and_data = nullptr;
  const void* allocate_callback = nullptr;
  const void* release_callback = nullptr;
  LogCallback log_message_callback = nullptr;
  u64 flags = 0;
  const u32* features_to_load = nullptr;
  u32 num_features_to_load = 0;
  u32 application_id = 0;
  u32 engine = 0;
  const char* engine_version = nullptr;
  const char* project_id = nullptr;
  u32 render_api = 0;
};

// sl::Resource (version 1): for D3D12 the resource and its state are what counts.
struct Resource {
  BaseStructure base{};
  u8 kind = 0;
  void* native = nullptr;
  void* memory = nullptr;
  void* view = nullptr;
  u32 state = 0;
  u32 width = 0;
  u32 height = 0;
  u32 native_format = 0;
  u32 mip_levels = 0;
  u32 array_layers = 0;
  u64 gpu_virtual_address = 0;
  u32 flags = 0;
  u32 usage = 0;
  u16 internal_flags = 0;
  u16 reserved = 0;
  // A 2D texture in host state `state`.
  [[nodiscard]] static Resource texture(void* native, u32 state) noexcept {
    Resource r;
    r.base = BaseStructure::make(kResource, 1);
    r.kind = kResourceTex2d;
    r.native = native;
    r.state = state;
    return r;
  }
};

// sl::Extent: the area of a resource that counts (all of it if empty).
struct Extent {
  u32 top = 0;
  u32 left = 0;
  u32 width = 0;
  u32 height = 0;
  // The top left `size` of a resource.
  [[nodiscard]] static constexpr Extent sized(std::array<u32, 2> size) noexcept { return {0, 0, size[0], size[1]}; }
  friend constexpr bool operator==(const Extent&, const Extent&) = default;
};

// sl::ResourceTag (version 1).
struct ResourceTag {
  BaseStructure base{};
  Resource* resource = nullptr;
  u32 kind = 0;
  u32 lifecycle = 0;
  Extent extent{};
  [[nodiscard]] static ResourceTag make(Resource* resource, u32 kind, u32 lifecycle, Extent extent) noexcept {
    return ResourceTag{BaseStructure::make(kResourceTag, 1), resource, kind, lifecycle, extent};
  }
};

// sl::float4x4: four rows.
using Float4x4 = std::array<std::array<f32, 4>, 4>;

// sl::Constants (version 2): per frame and viewport.
struct Constants {
  BaseStructure base{};
  Float4x4 camera_view_to_clip{};
  Float4x4 clip_to_camera_view{};
  Float4x4 clip_to_lens_clip{};
  Float4x4 clip_to_prev_clip{};
  Float4x4 prev_clip_to_clip{};
  std::array<f32, 2> jitter_offset{};
  std::array<f32, 2> mvec_scale{};
  std::array<f32, 2> camera_pinhole_offset{};
  std::array<f32, 3> camera_pos{};
  std::array<f32, 3> camera_up{};
  std::array<f32, 3> camera_right{};
  std::array<f32, 3> camera_fwd{};
  f32 camera_near = 0;
  f32 camera_far = 0;
  f32 camera_fov = 0;
  f32 camera_aspect_ratio = 0;
  f32 motion_vectors_invalid_value = 0;
  u8 depth_inverted = 0;
  u8 camera_motion_included = 0;
  u8 motion_vectors_3d = 0;
  u8 reset = 0;
  u8 orthographic_projection = 0;
  u8 motion_vectors_dilated = 0;
  u8 motion_vectors_jittered = 0;
  f32 min_relative_linear_depth_object_separation = 0;
};

// sl::ViewportHandle.
struct ViewportHandle {
  BaseStructure base{};
  u32 value = 0;
  [[nodiscard]] static constexpr ViewportHandle make(u32 value) noexcept {
    return ViewportHandle{BaseStructure::make(kViewportHandle, 1), value};
  }
};

// sl::Version (Display: major.minor.build).
struct Version {
  u32 major = 0;
  u32 minor = 0;
  u32 build = 0;
  friend constexpr bool operator==(const Version&, const Version&) = default;
};

// sl::FeatureVersion.
struct FeatureVersion {
  BaseStructure base{};
  Version version_sl{};
  Version version_ngx{};
};

// sl::AdapterInfo.
struct AdapterInfo {
  BaseStructure base{};
  const u8* device_luid = nullptr;
  u32 device_luid_size = 0;
  void* vk_physical_device = nullptr;
};

// sl::FeatureRequirements (version 2).
struct FeatureRequirements {
  BaseStructure base{};
  u32 flags = 0;
  u32 max_num_cpu_threads = 0;
  u32 max_num_viewports = 0;
  u32 num_required_tags = 0;
  const u32* required_tags = nullptr;
  Version os_version_detected{};
  Version os_version_required{};
  Version driver_version_detected{};
  Version driver_version_required{};
  u32 vk_num_compute_queues_required = 0;
  u32 vk_num_graphics_queues_required = 0;
  u32 vk_num_device_extensions = 0;
  const char* const* vk_device_extensions = nullptr;
  u32 vk_num_instance_extensions = 0;
  const char* const* vk_instance_extensions = nullptr;
  u32 vk_num_features12 = 0;
  const char* const* vk_features12 = nullptr;
  u32 vk_num_features13 = 0;
  const char* const* vk_features13 = nullptr;
  u32 vk_num_optical_flow_queues_required = 0;
};

// sl::FeatureRequirementFlags.
inline constexpr u32 kRequiresD3d12 = 1u << 1;
inline constexpr u32 kRequiresVsyncOff = 1u << 3;
inline constexpr u32 kRequiresHardwareScheduling = 1u << 4;

// sl::DLSSOptions (version 3).
struct DlssOptions {
  BaseStructure base{};
  u32 mode = 0;
  u32 output_width = 0;
  u32 output_height = 0;
  f32 sharpness = 0;
  f32 pre_exposure = 0;
  f32 exposure_scale = 0;
  u8 color_buffers_hdr = 0;
  u8 indicator_invert_axis_x = 0;
  u8 indicator_invert_axis_y = 0;
  u32 dlaa_preset = 0;
  u32 quality_preset = 0;
  u32 balanced_preset = 0;
  u32 performance_preset = 0;
  u32 ultra_performance_preset = 0;
  u32 ultra_quality_preset = 0;
  u8 use_auto_exposure = 0;
  u8 alpha_upscaling_enabled = 0;
  // The header's defaults, with `mode` for an output of `output`.
  [[nodiscard]] static DlssOptions make(u32 mode, std::array<u32, 2> output, u32 preset) noexcept {
    DlssOptions o;
    o.base = BaseStructure::make(kDlssOptions, 3);
    o.mode = mode;
    o.output_width = output[0];
    o.output_height = output[1];
    o.sharpness = 0.0f;
    o.pre_exposure = 1.0f;
    o.exposure_scale = 1.0f;
    o.color_buffers_hdr = kTrue;
    o.indicator_invert_axis_x = kFalse;
    o.indicator_invert_axis_y = kFalse;
    o.dlaa_preset = o.quality_preset = o.balanced_preset = o.performance_preset = o.ultra_performance_preset =
        o.ultra_quality_preset = preset;
    o.use_auto_exposure = kFalse;
    o.alpha_upscaling_enabled = kFalse;
    return o;
  }
};

// sl::DLSSOptimalSettings (Default: the header with version 1).
struct DlssOptimalSettings {
  BaseStructure base = BaseStructure::make(kDlssOptimalSettings, 1);
  u32 optimal_render_width = 0;
  u32 optimal_render_height = 0;
  f32 optimal_sharpness = 0;
  u32 render_width_min = 0;
  u32 render_height_min = 0;
  u32 render_width_max = 0;
  u32 render_height_max = 0;
};

// sl::DLSSGOptions (version 5).
struct DlssgOptions {
  BaseStructure base{};
  u32 mode = 0;
  u32 num_frames_to_generate = 0;
  u32 flags = 0;
  u32 dynamic_res_width = 0;
  u32 dynamic_res_height = 0;
  u32 num_back_buffers = 0;
  u32 mvec_depth_width = 0;
  u32 mvec_depth_height = 0;
  u32 color_width = 0;
  u32 color_height = 0;
  u32 color_buffer_format = 0;
  u32 mvec_buffer_format = 0;
  u32 depth_buffer_format = 0;
  u32 hud_less_buffer_format = 0;
  u32 ui_buffer_format = 0;
  ApiErrorCallback on_error_callback = nullptr;
  u8 reserved15 = 0;
  u32 queue_parallelism_mode = 0;
  u8 enable_user_interface_recomposition = 0;
  f32 dynamic_target_frame_rate = 0;
  [[nodiscard]] static DlssgOptions make(u32 mode) noexcept {
    DlssgOptions o;
    o.base = BaseStructure::make(kDlssgOptions, 5);
    o.mode = mode;
    o.num_frames_to_generate = 1;
    o.reserved15 = kInvalid;
    o.enable_user_interface_recomposition = kFalse;
    return o;
  }
};

// sl::DLSSGState (version 4; Default: the header and zeros).
struct DlssgState {
  BaseStructure base = BaseStructure::make(kDlssgState, 4);
  u64 estimated_vram_usage_in_bytes = 0;
  u32 status = 0;
  u32 min_width_or_height = 0;
  u32 num_frames_actually_presented = 0;
  u32 num_frames_to_generate_max = 0;
  u8 reserved4 = 0;
  u8 is_vsync_support_available = 0;
  void* inputs_processing_completion_fence = nullptr;
  u64 last_present_inputs_processing_completion_fence_value = 0;
  u8 is_dynamic_mfg_supported = 0;
};

// sl::ReflexOptions.
struct ReflexOptions {
  BaseStructure base{};
  u32 mode = 0;
  u32 frame_limit_us = 0;
  bool use_markers_to_optimize = false;
  u16 virtual_key = 0;
  u32 id_thread = 0;
};

inline constexpr usize kReflexFrameReportCount = 64;

// sl::ReflexReport (version 1).
struct ReflexReport {
  BaseStructure base = BaseStructure::make(kReflexReport, 1);
  u64 frame_id = 0;
  u64 input_sample_time = 0;
  u64 sim_start_time = 0;
  u64 sim_end_time = 0;
  u64 render_submit_start_time = 0;
  u64 render_submit_end_time = 0;
  u64 present_start_time = 0;
  u64 present_end_time = 0;
  u64 driver_start_time = 0;
  u64 driver_end_time = 0;
  u64 os_render_queue_start_time = 0;
  u64 os_render_queue_end_time = 0;
  u64 gpu_render_start_time = 0;
  u64 gpu_render_end_time = 0;
  u32 gpu_active_render_time_us = 0;
  u32 gpu_frame_time_us = 0;
};

// sl::ReflexReport2 (version 1).
struct ReflexReport2 {
  BaseStructure base = BaseStructure::make(kReflexReport2, 1);
  u64 camera_constructed_time = 0;
  u32 cross_adapter_copy_time_us = 0;
};

// sl::ReflexState (version 2).
struct ReflexState {
  BaseStructure base = BaseStructure::make(kReflexState, 2);
  bool low_latency_available = false;
  bool latency_report_available = false;
  u32 stats_window_message = 0;
  std::array<ReflexReport, kReflexFrameReportCount> frame_report{};
  bool flash_indicator_driver_controlled = false;
  std::array<ReflexReport2, kReflexFrameReportCount> frame_report2{};
};

// An opaque sl::FrameToken (a structure with a virtual table).
using FrameToken = void;

// The exported functions (sl_core_api.h): C++ references are pointers; sl::Result is an int.
using SlInit = i32 (*)(const Preferences*, u64);
using SlShutdown = i32 (*)();
using SlIsFeatureSupported = i32 (*)(u32, const AdapterInfo*);
using SlSetFeatureLoaded = i32 (*)(u32, bool);
using SlEvaluateFeature = i32 (*)(u32, const FrameToken*, const BaseStructure* const*, u32, void*);
using SlFreeResources = i32 (*)(u32, const ViewportHandle*);
using SlSetTagForFrame = i32 (*)(const FrameToken*, const ViewportHandle*, const ResourceTag*, u32, void*);
using SlGetFeatureRequirements = i32 (*)(u32, FeatureRequirements*);
using SlGetFeatureVersion = i32 (*)(u32, FeatureVersion*);
using SlUpgradeInterface = i32 (*)(void**);
using SlSetConstants = i32 (*)(const Constants*, const FrameToken*, const ViewportHandle*);
using SlGetNativeInterface = i32 (*)(void*, void**);
using SlGetFeatureFunction = i32 (*)(u32, const char*, void**);
using SlGetNewFrameToken = i32 (*)(FrameToken**, const u32*);
using SlSetD3dDevice = i32 (*)(void*);

// Per-feature functions (slGetFeatureFunction).
using SlDlssGetOptimalSettings = i32 (*)(const DlssOptions*, DlssOptimalSettings*);
using SlDlssSetOptions = i32 (*)(const ViewportHandle*, const DlssOptions*);
using SlDlssgSetOptions = i32 (*)(const ViewportHandle*, const DlssgOptions*);
using SlDlssgGetState = i32 (*)(const ViewportHandle*, DlssgState*, const DlssgOptions*);
using SlReflexSetOptions = i32 (*)(const ReflexOptions*);
using SlReflexSleep = i32 (*)(const FrameToken*);
using SlReflexGetState = i32 (*)(ReflexState*);
using SlPclSetMarker = i32 (*)(u32, const FrameToken*);

// sl::Result codes inspected explicitly (result_name names all 40).
inline constexpr i32 kResultOk = 0;
inline constexpr i32 kResultDriverOutOfDate = 2;
inline constexpr i32 kResultOsOutOfDate = 3;
inline constexpr i32 kResultOsDisabledHws = 4;
inline constexpr i32 kResultNoSupportedAdapterFound = 6;
inline constexpr i32 kResultAdapterNotSupported = 7;
inline constexpr i32 kResultFeatureNotSupported = 32;
inline constexpr i32 kResultWarnOutOfVram = 39;

// The name of an sl::Result, for the log.
[[nodiscard]] constexpr std::string_view result_name(i32 code) noexcept {
  constexpr std::array<std::string_view, 40> kNames{
      "ok",
      "IO error",
      "driver out of date",
      "OS out of date",
      "OS hardware scheduling disabled",
      "device not created",
      "no supported adapter found",
      "adapter not supported",
      "no plugins",
      "Vulkan API",
      "DXGI API",
      "D3D API",
      "NRD API",
      "NVAPI",
      "Reflex API",
      "NGX failed",
      "JSON parsing",
      "missing proxy",
      "missing resource state",
      "invalid integration",
      "missing input parameter",
      "not initialized",
      "compute failed",
      "init not called",
      "exception handler",
      "invalid parameter",
      "missing constants",
      "duplicated constants",
      "missing or invalid API",
      "common constants missing",
      "unsupported interface",
      "feature missing",
      "feature not supported",
      "feature missing hooks",
      "feature failed to load",
      "feature wrong priority",
      "feature missing dependency",
      "feature manager invalid state",
      "invalid state",
      "warning: out of VRAM",
  };
  if (code < 0 || static_cast<usize>(code) >= kNames.size()) return "unknown result";
  return kNames[static_cast<usize>(code)];
}

// The offsets sl.api/sl.cpp asserts (they may only grow at the end).
static_assert(sizeof(BaseStructure) == 32);
static_assert(offsetof(Preferences, render_api) == 136);
static_assert(offsetof(ResourceTag, extent) == 48);
static_assert(offsetof(Resource, internal_flags) == 104);
static_assert(offsetof(Resource, reserved) == 106);
static_assert(offsetof(Constants, motion_vectors_jittered) == 450);
static_assert(offsetof(FeatureVersion, version_ngx) == 44);
static_assert(offsetof(FeatureRequirements, vk_num_optical_flow_queues_required) == 176);
static_assert(offsetof(AdapterInfo, vk_physical_device) == 48);
// Fields the SDK does not assert, laid out as the headers' C++ would (the Rust's second test).
static_assert(offsetof(Constants, jitter_offset) == 352);
static_assert(offsetof(Constants, camera_near) == 424);
static_assert(offsetof(Constants, depth_inverted) == 444);
static_assert(offsetof(Constants, min_relative_linear_depth_object_separation) == 452);
static_assert(sizeof(Constants) == 456);
static_assert(sizeof(ViewportHandle) == 40);
static_assert(offsetof(DlssOptions, color_buffers_hdr) == 56);
static_assert(offsetof(DlssOptions, dlaa_preset) == 60);
static_assert(offsetof(DlssOptions, use_auto_exposure) == 84);
static_assert(sizeof(DlssOptions) == 88);
static_assert(offsetof(DlssOptimalSettings, render_height_max) == 56);
static_assert(offsetof(DlssgOptions, on_error_callback) == 96);
static_assert(offsetof(DlssgOptions, queue_parallelism_mode) == 108);
static_assert(offsetof(DlssgOptions, dynamic_target_frame_rate) == 116);
static_assert(sizeof(DlssgOptions) == 120);
static_assert(offsetof(DlssgState, num_frames_actually_presented) == 48);
static_assert(offsetof(DlssgState, inputs_processing_completion_fence) == 64);
static_assert(offsetof(DlssgState, is_dynamic_mfg_supported) == 80);
static_assert(offsetof(ReflexOptions, virtual_key) == 42);
static_assert(sizeof(ReflexOptions) == 48);
static_assert(offsetof(ReflexReport, gpu_active_render_time_us) == 144);
static_assert(sizeof(ReflexReport) == 152);
static_assert(offsetof(ReflexReport2, cross_adapter_copy_time_us) == 40);
static_assert(sizeof(ReflexReport2) == 48);
static_assert(offsetof(ReflexState, frame_report) == 40);
static_assert(offsetof(ReflexState, flash_indicator_driver_controlled) == 9768);
static_assert(offsetof(ReflexState, frame_report2) == 9776);
static_assert(sizeof(ReflexState) == 12848);
static_assert(sizeof(Resource) == 112);
static_assert(sizeof(ResourceTag) == 64);
static_assert(kSdkVersion >> 48 == 2 && ((kSdkVersion >> 32) & 0xffff) == 14 && ((kSdkVersion >> 16) & 0xffff) == 16 &&
              (kSdkVersion & 0xffff) == 0xfedc);

}  // namespace larp::gpu::slfg::abi
