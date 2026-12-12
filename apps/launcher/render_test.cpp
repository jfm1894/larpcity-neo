#include "render_test.h"

#include <windows.h>

#include <d2d1.h>
#include <objbase.h>
#include <wincodec.h>

#include <format>
#include <functional>
#include <string>
#include <system_error>
#include <vector>

#include "app.h"
#include "ui.h"

namespace larp::launcher {

namespace {

// The made-up package the pages are drawn from. The texts have the form the real files have.
constexpr std::string_view kBuild =
    "LarpCity Neo - Test 3 (Windows NVIDIA) - EXPERIMENTAL C++ edition\r\n\r\n"
    "Build: neo-t3 (pre-release, Windows NVIDIA, FULL)\r\n";

constexpr std::string_view kOptions =
    "; What series-x.cmd and series-s.cmd start the game with: read at each launch.\r\n\r\n"
    "; Frames a second the game aims for: 30, 40, 60. The game's own is 30.\r\n"
    "frame_rate = 60\r\n\r\n"
    "; The game's budget for streamed textures and geometry in MB: default, or a number.\r\n"
    "stream_budget = default\r\n\r\n"
    "; How many threads compile pipelines: high or auto.\r\n"
    "preload_threads = high\r\n\r\n"
    "; Graphics mode, for older and weaker graphics cards: default, low or lowest.\r\n"
    "graphics_mode = default\r\n";

constexpr std::string_view kLaunch =
    "$title = Join-Path $gameDir 'title_program.exe'\r\n"
    "if (-not $Intro) { $args_ += '-skipIntro' }\r\n";

constexpr std::string_view kSettings =
    "; The compatibility layer's settings for this title.\n"
    "[picture]\n\n"
    "; Resolution. Output size the title renders at: its window, its back buffers and the targets sized from the "
    "output.\n"
    "; Values: default, 3840x2160, 5120x1440, 3440x1440, 2560x1440, 1920x1080, 1664x936, 1280x720. Takes effect at "
    "the next start (the title makes its window and back buffers at this size once, at start). LARP_RESOLUTION wins "
    "over it.\n"
    "resolution = 2560x1440\n\n"
    "; Frame-rate cap. Frames a second the title aims for.\n"
    "; Values: default, 30, 40, 60. Takes effect at once. LARP_FRAME_RATE wins over it.\n"
    "frame_rate = default\n\n"
    "; Upscaler. What upscales the picture: NVIDIA DLSS or AMD FSR, in place of the title's own.\n"
    "; Values: default, off, dlss, fsr. Takes effect at once: the title makes its renderer's resources again. "
    "LARP_UPSCALER wins over it.\n"
    "upscaler = dlss\n\n"
    "; Upscaler mode. Render size while DLSS or FSR upscales, each side as a part of the output's.\n"
    "; Values: default, quality, balanced, performance, ultra performance. Takes effect at once: the title makes its "
    "renderer's resources again. LARP_UPSCALER_SCALE wins over it.\n"
    "upscaler_mode = quality\n\n"
    "; Upscaler sharpening. Sharpening of the upscaled picture.\n"
    "; Values: default, off, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1. Takes effect at once. LARP_SHARPENING "
    "wins over it.\n"
    "upscaler_sharpening = default\n\n"
    "; Frame generation. Pictures generated between the title's frames: one, two or three to each.\n"
    "; Values: default, off, 2x, 3x, 4x. Takes effect at once. LARP_FRAME_GENERATION wins over it.\n"
    "frame_generation = default\n\n"
    "; Frame generator. What generates the pictures between the title's frames.\n"
    "; Values: default, dlss, fsr. Takes effect at once. LARP_FRAME_GENERATOR wins over it.\n"
    "frame_generator = default\n\n"
    "; NVIDIA Reflex. The driver starts each frame's game tick as late as the card can take the frame.\n"
    "; Values: default, off, on, boost. Takes effect at once. LARP_REFLEX wins over it.\n"
    "reflex = default\n\n"
    "; Texture detail. Streamed textures one or two levels coarser than the title asks for.\n"
    "; Values: default, full, 1 level down, 2 levels down. Takes effect at once. LARP_TEXTURE_DETAIL wins over it.\n"
    "texture_detail = default\n\n"
    "[untested]\n\n"
    "; Ray-traced sun shadows. Quality of the ray-traced shadows of the sun.\n"
    "; Values: default, low, medium, high, ultra. Takes effect at once.\n"
    "rt_directional_shadows = default\n\n"
    "; Ray-traced local shadows. Quality of the ray-traced shadows of local lights.\n"
    "; Values: default, low, medium, high, ultra. Takes effect at once.\n"
    "rt_local_shadows = default\n\n"
    "; Ray-traced shadows of moving objects. Whether moving objects cast ray-traced shadows.\n"
    "; Values: default, off, on. Takes effect at once.\n"
    "rt_dynamic_shadows = default\n\n"
    "; Ray-tracing structure quality. Quality of the ray-tracing structures.\n"
    "; Values: default, low, medium, high, ultra. Takes effect at once.\n"
    "bvh_quality = default\n\n"
    "; A key of a later build. Kept as it is.\n"
    "some_future_key = 3\n";

constexpr std::string_view kRecommended =
    "LarpCity Neo - recommended settings for this PC\r\n"
    "Written anew at each start by the system check. Nothing here is applied by itself:\r\n"
    "copy the lines you want. A value you set yourself is never changed.\r\n\r\n"
    "System check\r\n"
    "  card         NVIDIA GeForce RTX 3060 Ti (NVIDIA), 8 GB (8192 MiB), Windows gives this program 7252 MiB now, "
    "driver 32.0.15.6094, hardware ray tracing yes, DLSS and FSR\r\n"
    "  processor    AMD Ryzen 5 5600X 6-Core Processor, 6 cores, 12 threads, 3700 MHz\r\n"
    "  memory       16 GB, 9120 MiB free; page file 4096 MiB (C:\\pagefile.sys)\r\n"
    "  game folder  on an SSD\r\n"
    "  display      2560x1440 at 144 Hz\r\n"
    "  Windows      build 26100, GPU scheduling on, Game Mode on\r\n"
    "  this run     graphics_mode default (not chosen), Series X, resolution 2560x1440, upscaler dlss, upscaler_mode "
    "quality, frame_generation the title's own, frame_rate 60\r\n"
    "  note         16 GB of memory: close the browser before the first start, which compiles every pipeline\r\n"
    "\r\n"
    "Lines for options.ini (in this folder; replace the line of the same key):\r\n"
    "; a card with 8 GB: the mode for 6 to 8 GB\r\n"
    "graphics_mode = low\r\n"
    "; 16 GB of memory: the program's own count of compile threads uses less (you have high)\r\n"
    "preload_threads = auto\r\n"
    "\r\n"
    "Lines for settings.ini (data\\7952987A\\settings.ini; or set them in the menu, F10). A key is in the\r\n"
    "file once: replace its line.\r\n"
    "; 8 GB cannot hold the targets of 2560x1440 beside the textures (you have 2560x1440). The graphics mode gives "
    "this by itself; the line is only needed to have it without the mode\r\n"
    "resolution = 1920x1080\r\n"
    "; less of the card's memory goes to the render targets (you have quality)\r\n"
    "upscaler_mode = balanced\r\n"
    "; the card fills at full detail\r\n"
    "texture_detail = 1 level down\r\n"
    "\r\n"
    "To do outside the program:\r\n"
    "- Set the page file to 16 GB or more: the first start commits more than this PC's memory and page file hold.\r\n"
    "\r\n"
    "Notes:\r\n"
    "- 16 GB of memory: close the browser before the first start, which compiles every pipeline.\r\n";

bool put(const Path& file, std::string_view text) {
  std::error_code ec;
  std::filesystem::create_directories(file.parent_path(), ec);
  return write_file(file, text).has_value();
}

bool make_sample(const Path& root) {
  const Path game = root / L"game";
  return put(root / L"BUILD.txt", kBuild) && put(root / L"options.ini", kOptions) &&
         put(root / L"bin" / L"launch.ps1", kLaunch) && put(root / L"bin" / L"larp.exe", "") &&
         put(root / L"bin" / L"copy-from-larp.ps1", "$cacheReusable = $true\r\n") &&
         put(game / L"title_program.exe", "") && put(root / L"game-dir.txt", utf8(game) + "\r\n") &&
         put(settings_path(root), kSettings) && put(root / L"recommended-settings.txt", kRecommended);
}

struct Scene {
  const wchar_t* name;
  std::function<void(App&, ui::Input&)> set;
};

std::vector<Scene> scenes() {
  std::vector<Scene> out;
  out.push_back({L"1-play", [](App& app, ui::Input& input) {
                   app.s.page = Page::Play;
                   input.focus = "play:go";
                   input.focus_ring = true;
                 }});
  out.push_back({L"2-play-crashed", [](App& app, ui::Input&) {
                   app.s.page = Page::Play;
                   app.s.console = Console::SeriesS;
                   app.s.input = Input::KeyboardMouse;
                   app.s.run = Run::Ended;
                   app.s.can_zip = true;
                   app.s.end.exit_code = 0xC0000005;
                   app.s.end.crash_line = "larp crashed: access violation reading 0x0000000000000010 in "
                                          "larp.exe+0x3A51C0 - see logs\\crash-20261209-140512.txt";
                   app.s.end.crash_file = app.s.root / L"logs" / L"crash-20261209-140512.txt";
                 }});
  out.push_back({L"12-play-first-start", [](App& app, ui::Input&) {
                   // No game folder yet, and a pick that was not the game's.
                   app.s.page = Page::Play;
                   app.s.game_dir.reset();
                   app.s.have_title = false;
                   app.s.folder_failed = true;
                   app.s.folder_said = "title_program.exe is not in D:\\Downloads, above it or in the folders in it. "
                                       "The game folder was left as it was: choose the folder that has "
                                       "title_program.exe in it.";
                 }});
  out.push_back({L"3-this-pc", [](App& app, ui::Input&) { app.s.page = Page::ThisPc; }});
  out.push_back({L"4-this-pc-apply", [](App& app, ui::Input& input) {
                   app.s.page = Page::ThisPc;
                   app.s.changes = plan_apply(*app.s.report, app.s.options_ini, app.s.settings_ini,
                                              app.s.have_settings, app.s.flavor);
                   app.s.sheet = SheetKind::Apply;
                   input.focus = "apply:go";
                   input.focus_ring = true;
                 }});
  out.push_back({L"5-settings", [](App& app, ui::Input&) { app.s.page = Page::Settings; }});
  out.push_back({L"6-settings-list", [](App& app, ui::Input& input) {
                   app.s.page = Page::Settings;
                   input.focus = "set:resolution";
                   input.focus_ring = true;
                   input.open = "set:resolution";
                   input.open_at = 4;
                 }});
  out.push_back({L"7-settings-end", [](App& app, ui::Input& input) {
                   app.s.page = Page::Settings;
                   input.scroll = 100000.0f;
                 }});
  out.push_back({L"8-tools", [](App& app, ui::Input&) {
                   app.s.page = Page::Tools;
                   app.s.commands = Busy::Done;
                   app.s.can_zip = app.s.can_nv = true;
                   app.s.nv = Busy::Done;
                   app.s.nv_text = "larp.exe: in no profile, shader heap not set (the driver's 512 MiB)";
                 }});
  out.push_back({L"11-tools-without", [](App& app, ui::Input&) {
                   // A larp.exe that has neither tool yet.
                   app.s.page = Page::Tools;
                   app.s.commands = Busy::Done;
                 }});
  out.push_back({L"9-tools-copy", [](App& app, ui::Input&) {
                   app.s.page = Page::Tools;
                   app.s.commands = Busy::Done;
                   app.s.copy_from = L"D:\\Games\\Larp";
                   app.s.copy_facts.has_program = true;
                   app.s.copy_facts.has_game_dir = true;
                   app.s.copy_facts.has_data = true;
                   app.s.copy_facts.has_shaders = true;
                   app.s.copy_facts.has_pipelines = true;
                   app.s.copy_facts.has_controls = true;
                   app.s.copy_facts.shaders_bytes = u64{2} << 30;
                   app.s.copy_facts.pipelines_bytes = u64{11} << 30;
                   app.s.copy_facts.here_data_empty = true;
                   app.s.copy_facts.here_free_bytes = u64{200} << 30;
                   app.s.copy_plan = plan_copy(app.s.copy_facts, app.s.cache_reusable, true);
                   app.s.sheet = SheetKind::Copy;
                 }});
  out.push_back({L"10-updates", [](App& app, ui::Input&) {
                   app.s.page = Page::Updates;
                   app.s.check = Busy::Done;
                   Release r;
                   r.tag = "neo-t4";
                   r.title = "LarpCity Neo - Test 4 (Windows NVIDIA)";
                   r.published = "2026-12-12";
                   r.prerelease = true;
                   r.notes = "EXPERIMENTAL C++ edition. Not the regular LarpCity build.\n\n"
                             "What changed since Test 3\n"
                             "- a launcher (LarpNeo.exe); the .cmd launchers work as before\n"
                             "- graphics_mode for cards with 8 GB or less\n"
                             "- the system check of the start\n\n"
                             "Install: a new folder; never extract over a Larp folder.";
                   app.s.newest = r;
                 }});
  return out;
}

bool save_png(IWICImagingFactory* wic, IWICBitmap* bitmap, const Path& file) {
  IWICStream* stream = nullptr;
  IWICBitmapEncoder* encoder = nullptr;
  IWICBitmapFrameEncode* frame = nullptr;
  bool ok = SUCCEEDED(wic->CreateStream(&stream)) &&
            SUCCEEDED(stream->InitializeFromFilename(file.c_str(), GENERIC_WRITE)) &&
            SUCCEEDED(wic->CreateEncoder(GUID_ContainerFormatPng, nullptr, &encoder)) &&
            SUCCEEDED(encoder->Initialize(stream, WICBitmapEncoderNoCache)) &&
            SUCCEEDED(encoder->CreateNewFrame(&frame, nullptr)) && SUCCEEDED(frame->Initialize(nullptr));
  if (ok) {
    UINT w = 0, h = 0;
    bitmap->GetSize(&w, &h);
    WICPixelFormatGUID format = GUID_WICPixelFormat32bppBGRA;
    ok = SUCCEEDED(frame->SetSize(w, h)) && SUCCEEDED(frame->SetPixelFormat(&format)) &&
         SUCCEEDED(frame->WriteSource(bitmap, nullptr)) && SUCCEEDED(frame->Commit()) && SUCCEEDED(encoder->Commit());
  }
  if (frame != nullptr) frame->Release();
  if (encoder != nullptr) encoder->Release();
  if (stream != nullptr) stream->Release();
  return ok;
}

}  // namespace

int render_test(const Path& out_dir) {
  std::error_code ec;
  std::filesystem::create_directories(out_dir, ec);
  const Path root = out_dir / L"sample";
  if (!make_sample(root)) return 4;

  ID2D1Factory* d2d = nullptr;
  IWICImagingFactory* wic = nullptr;
  ui::Canvas canvas;
  if (FAILED(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, &d2d)) ||
      FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&wic))) ||
      !canvas.init())
    return 5;

  const ui::Size size{1040.0f - 16.0f, 720.0f - 39.0f};  // the window's inside at its first size
  std::string listing;
  int failed = 0;
  for (const float scale : {1.0f, 2.0f}) {
    for (const bool dark : {false, true}) {
      for (const Scene& scene : scenes()) {
        App app(root, {});
        app.load();
        app.s.modes = {{3840, 2160}, {2560, 1440}, {1920, 1080}, {1280, 720}};
        app.s.mode_now = {2560, 1440};
        ui::Input input;
        scene.set(app, input);
        ui::View view = app.view();
        canvas.layout(view, size, input);

        IWICBitmap* bitmap = nullptr;
        ID2D1RenderTarget* target = nullptr;
        const UINT w = static_cast<UINT>(size.w * scale);
        const UINT h = static_cast<UINT>(size.h * scale);
        bool ok = SUCCEEDED(wic->CreateBitmap(w, h, GUID_WICPixelFormat32bppPBGRA, WICBitmapCacheOnLoad, &bitmap));
        if (ok) {
          const D2D1_RENDER_TARGET_PROPERTIES props = D2D1::RenderTargetProperties(
              D2D1_RENDER_TARGET_TYPE_SOFTWARE,
              D2D1::PixelFormat(DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED), 96.0f * scale,
              96.0f * scale);
          ok = SUCCEEDED(d2d->CreateWicBitmapRenderTarget(bitmap, props, &target));
        }
        const std::wstring name = std::format(L"{}-{}-{}.png", scene.name, dark ? L"dark" : L"light",
                                              scale == 1.0f ? L"100" : L"200");
        if (ok) {
          target->BeginDraw();
          canvas.draw(target, view, ui::theme_of(dark), input, size);
          ok = SUCCEEDED(target->EndDraw()) && save_png(wic, bitmap, out_dir / name);
        }
        if (target != nullptr) target->Release();
        if (bitmap != nullptr) bitmap->Release();
        listing += std::format("{} {}\r\n", ok ? "ok  " : "FAIL", utf8(name));
        if (!ok) ++failed;
      }
    }
  }
  wic->Release();
  d2d->Release();
  (void)write_file(out_dir / L"render-test.txt", listing);
  return failed == 0 ? 0 : 6;
}

}  // namespace larp::launcher
