// The launcher's parts that touch the disk and start a program (apps/launcher): files written whole with a
// backup, the copy from a regular folder, the start of a stand-in for larp.exe (tests/launcher/stub_main.cpp),
// and the pages' own actions and layout.
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

#include "advice.h"
#include "app.h"
#include "check.h"
#include "copy.h"
#include "launch.h"
#include "shell.h"
#include "test_util.h"
#include "ui.h"

using namespace larp::launcher;

namespace {

constexpr std::string_view kLaunchScript =
    "$title = Join-Path $gameDir 'title_program.exe'\r\nif (-not $Intro) { $args_ += '-skipIntro' }\r\n";
constexpr std::string_view kOptions =
    "; the launchers' options\r\nframe_rate = 60\r\nstream_budget = default\r\npreload_threads = high\r\n"
    "graphics_mode = default ; shipped\r\n";

// A package folder with the stand-in as bin\larp.exe and a game folder beside it.
void make_package(const Path& root, std::string_view options = kOptions) {
  test::put(root / L"BUILD.txt", "LarpCity Neo - Test 3 (Windows NVIDIA)\r\n\r\nBuild: neo-t3 (pre-release)\r\n");
  test::put(root / L"bin" / L"launch.ps1", kLaunchScript);
  test::put(root / L"options.ini", options);
  const Path game = root.parent_path() / L"the game \u00E9";
  test::put(game / L"title_program.exe", "");
  test::put(root / L"game-dir.txt", "\xEF\xBB\xBF" + utf8(game) + "\r\n");
  CopyFileW(Path(wide(LAUNCHER_STUB)).c_str(), (root / L"bin" / L"larp.exe").c_str(), FALSE);
}

std::vector<std::string> record_lines(const Path& root, std::string_view prefix) {
  std::vector<std::string> out;
  const std::string record = test::get(root / L"stub-record.txt");
  for (const std::string_view line : lines_of(record))
    if (line.starts_with(prefix)) out.emplace_back(line.substr(prefix.size()));
  return out;
}

}  // namespace

TEST(launcher_files_are_written_whole_with_a_backup) {
  const test::Folder folder("files");
  const Path file = folder.path() / L"\u8A2D\u5B9A options.ini";
  CHECK(!is_file(file));
  CHECK(backup_file(file).has_value());  // nothing to copy is no error
  CHECK(write_file(file, "one\r\n").has_value());
  CHECK(test::get(file) == "one\r\n");
  CHECK(backup_file(file).has_value());
  CHECK(write_file(file, "two\r\n").has_value());
  Path bak = file;
  bak += L".bak";
  CHECK(test::get(file) == "two\r\n" && test::get(bak) == "one\r\n");
  Path tmp = file;
  tmp += L".tmp";
  CHECK(!is_file(tmp));
  CHECK(!read_file(folder.path() / L"missing.txt").has_value());
  CHECK(is_empty_folder(folder.path() / L"none") && !is_empty_folder(folder.path()));
}

TEST(launcher_apply_writes_the_ticked_lines_and_keeps_backups) {
  const test::Folder folder("apply");
  const Path options_file = folder.path() / L"options.ini";
  const Path settings_file = settings_path(folder.path());
  const std::string settings_text = test::fixture("settings.ini");
  test::put(options_file, kOptions);
  test::put(settings_file, settings_text);
  const PcReport report = *report_of_file(test::fixture("recommended-settings.txt"));
  std::vector<Change> changes =
      plan_apply(report, Ini::parse(kOptions), Ini::parse(settings_text), true, Flavor::Nvidia);
  REQUIRE(changes.size() == 5);

  // Nothing ticked: nothing written, no backup made.
  std::vector<Change> none = changes;
  for (Change& c : none) c.ticked = false;
  Result<std::vector<Path>> written = apply(none, options_file, settings_file);
  REQUIRE(written.has_value());
  CHECK(written->empty() && test::get(options_file) == kOptions && !is_file(folder.path() / L"options.ini.bak"));

  written = apply(changes, options_file, settings_file);
  REQUIRE(written.has_value());
  CHECK(written->size() == 2);
  CHECK(test::get(options_file) ==
        "; the launchers' options\r\nframe_rate = 60\r\nstream_budget = default\r\npreload_threads = auto\r\n"
        "graphics_mode = low ; shipped\r\n");
  CHECK(test::get(folder.path() / L"options.ini.bak") == kOptions);
  Path settings_bak = settings_file;
  settings_bak += L".bak";
  CHECK(test::get(settings_bak) == settings_text);
  const Ini after = Ini::parse(test::get(settings_file));
  CHECK(after.get("upscaler_mode") == std::optional<std::string>("balanced"));
  CHECK(after.get("texture_detail") == std::optional<std::string>("1 level down"));
  CHECK(after.get("resolution") == std::optional<std::string>("default"));  // the mode gives it: not ticked
  CHECK(after.get("some_future_key") == std::optional<std::string>("3"));
  // The file a launcher reads afterwards is one the script takes.
  CHECK(read_options(Ini::parse(test::get(options_file)), Flavor::Nvidia).has_value());
}

TEST(launcher_copy_from_a_regular_folder) {
  const test::Folder folder("copy");
  const Path old = folder.path() / L"Larp";
  const Path here = folder.path() / L"Larp Neo";
  test::put(old / L"bin" / L"larp.exe", "program");
  test::put(old / L"game-dir.txt", "D:\\Games\\The Game\r\n");
  test::put(old / L"data" / L"7952987A" / L"settings.ini", "theirs");
  test::put(old / L"data" / L"7952987A" / L"saves" / L"slot \u00E9.sav", "save");
  test::put(old / L"cache" / L"shaders" / L"a.bin", "old a");
  test::put(old / L"cache" / L"shaders" / L"deep" / L"b.bin", "old b");
  test::put(old / L"cache" / L"pipelines" / L"p.bin", "old p");
  test::put(old / L"cache" / L"images" / L"i.bin", "not copied");
  test::put(old / L"controls.ini", "their keys");
  test::put(old / L"options.ini", "frame_rate = 30\r\n");
  test::put(old / L"mods" / L"m.asi", "mod");
  test::put(here / L"bin" / L"larp.exe", "neo");
  test::put(here / L"options.ini", "frame_rate = 60\r\n");
  test::put(here / L"cache" / L"shaders" / L"a.bin", "neo a");  // this folder's own file is kept

  const CopyFacts facts = copy_facts(old, here);
  CHECK(facts.has_program && facts.has_game_dir && facts.has_data && facts.has_shaders && facts.has_pipelines);
  CHECK(facts.has_controls && facts.here_data_empty && !facts.here_has_controls && !facts.same_folder);
  CHECK(facts.shaders_bytes == 10 && facts.pipelines_bytes == 5 && facts.here_free_bytes > 0);
  CHECK(copy_facts(here, here).same_folder);
  CHECK(!copy_facts(folder.path(), here).has_program);

  const CopyPlan plan = plan_copy(facts, true, true);
  REQUIRE(plan.error.empty());
  std::vector<std::string> said;
  CHECK(run_copy(plan, old, here, [&](std::string line) { said.push_back(std::move(line)); }).has_value());
  CHECK(said.size() == 5);
  CHECK(test::get(here / L"game-dir.txt") == "D:\\Games\\The Game\r\n");
  CHECK(test::get(here / L"data" / L"7952987A" / L"settings.ini") == "theirs");
  CHECK(test::get(here / L"data" / L"7952987A" / L"saves" / L"slot \u00E9.sav") == "save");
  CHECK(test::get(here / L"cache" / L"shaders" / L"a.bin") == "neo a");
  CHECK(test::get(here / L"cache" / L"shaders" / L"deep" / L"b.bin") == "old b");
  CHECK(test::get(here / L"cache" / L"pipelines" / L"p.bin") == "old p");
  CHECK(test::get(here / L"controls.ini") == "their keys");
  // Not copied: the rest of cache\, options.ini, mods\.
  CHECK(!is_folder(here / L"cache" / L"images") && !is_folder(here / L"mods"));
  CHECK(test::get(here / L"options.ini") == "frame_rate = 60\r\n");
  // The regular folder is as it was.
  CHECK(test::get(old / L"cache" / L"shaders" / L"a.bin") == "old a" && test::get(old / L"game-dir.txt") == "D:\\Games\\The Game\r\n");
  CHECK(test::get(old / L"controls.ini") == "their keys" && is_file(old / L"mods" / L"m.asi"));

  // A second time: this folder has data and keys of its own now, which stay.
  test::put(here / L"controls.ini", "my keys");
  test::put(here / L"data" / L"7952987A" / L"settings.ini", "mine");
  const CopyFacts again = copy_facts(old, here);
  CHECK(!again.here_data_empty && again.here_has_controls);
  const CopyPlan second = plan_copy(again, false, true);
  CHECK(!second.data && !second.controls && second.cache_parts.empty() && second.game_dir);
  CHECK(run_copy(second, old, here, [](std::string) {}).has_value());
  CHECK(test::get(here / L"controls.ini") == "my keys");
  CHECK(test::get(here / L"data" / L"7952987A" / L"settings.ini") == "mine");
  // A plan with an error copies nothing.
  CopyPlan refused;
  refused.error = "no";
  refused.game_dir = true;
  CHECK(!run_copy(refused, old, here, [](std::string) {}).has_value());
}

TEST(launcher_finds_the_folder_meant_a_level_off) {
  const test::Folder folder("find");
  const Path top = folder.path() / L"Games \u00E9";
  test::put(top / L"Library" / L"The Game" / L"Content" / L"title_program.exe", "");
  test::put(top / L"Library" / L"The Game" / L"Content" / L"data" / L"x.bin", "");
  test::put(top / L"Library" / L"Another" / L"readme.txt", "");
  const Path game = top / L"Library" / L"The Game" / L"Content";
  CHECK(find_folder_with(game, L"title_program.exe") == game);
  CHECK(find_folder_with(game / L"data", L"title_program.exe") == game);  // a folder inside it
  CHECK(find_folder_with(game.parent_path(), L"title_program.exe") == game);  // the one above it
  CHECK(!find_folder_with(top / L"Library", L"title_program.exe").has_value());  // two above: not by default
  CHECK(find_folder_with(top / L"Library", L"title_program.exe", 2) == game);
  CHECK(!find_folder_with(top / L"Library" / L"The Game", L"title_program.exe", 1, game).has_value());
  CHECK(!find_folder_with(top / L"Library" / L"Another", L"title_program.exe", 2).has_value());
  CHECK(!find_folder_with(folder.path() / L"not there", L"title_program.exe", 2).has_value());
  CHECK(same_folder(game, game / L"data" / L"..") && !same_folder(game, game.parent_path()));
}

TEST(launcher_game_folder_chosen_is_kept_and_read_back) {
  const test::Folder folder("gamedir");
  const Path root = folder.path() / L"LarpNeo";
  make_package(root);
  const Path game = root.parent_path() / L"the game \u00E9";
  test::put(game / L"sub folder" / L"deeper" / L"file.bin", "");
  DeleteFileW((root / L"game-dir.txt").c_str());
  App app(root, {});
  app.load();
  CHECK(!app.s.game_dir && !app.plan().has_value());
  // The Play page asks for it first: the button is there, before the system check.
  REQUIRE(ui::find_item(app.view(), "play:folder") != nullptr);

  // A folder that is not the game's (nothing at it, above it or in it): refused, nothing written.
  test::put(folder.path() / L"elsewhere" / L"a" / L"b.txt", "");
  CHECK(!app.use_game_folder(folder.path() / L"elsewhere").has_value());
  CHECK(app.s.folder_failed && !app.s.folder_said.empty() && !is_file(root / L"game-dir.txt"));
  CHECK(!app.plan().has_value());

  // A folder inside the game's, as a picker left one level too deep gives it: the game's folder is kept.
  const Result<Path> kept = app.use_game_folder(game / L"sub folder" / L"deeper");
  REQUIRE(kept.has_value());
  CHECK(*kept == game && !app.s.folder_failed);
  // As configure.cmd writes it (the parity test has launch.ps1 read the same form), and Play takes it.
  CHECK(test::get(root / L"game-dir.txt") == "\xEF\xBB\xBF" + utf8(game) + "\r\n");
  CHECK(app.s.game_dir == game && app.s.have_title);
  const Result<LaunchPlan> plan = app.plan();
  REQUIRE(plan.has_value());
  CHECK(std::find(plan->args.begin(), plan->args.end(), (game / L"title_program.exe").native()) != plan->args.end());
  // A later start of the launcher reads it back.
  App next(root, {});
  next.load();
  CHECK(next.s.game_dir == game && next.plan().has_value());

  // The folder above the game's: the game's is found in it. A refused pick leaves the kept folder as it was.
  CHECK(app.use_game_folder(game.parent_path()) == game);
  CHECK(!app.use_game_folder(folder.path() / L"elsewhere").has_value());
  CHECK(test::get(root / L"game-dir.txt") == "\xEF\xBB\xBF" + utf8(game) + "\r\n");
  app.load();
  CHECK(app.plan().has_value());
}

TEST(launcher_copy_takes_the_larp_folder_meant_and_replaces_data_only_when_asked) {
  const test::Folder folder("copy-meant");
  const Path old = folder.path() / L"Regular Larp";
  const Path here = folder.path() / L"Larp Neo";  // sorts first beside it: passed over
  test::put(old / L"bin" / L"larp.exe", "program");
  test::put(old / L"data" / L"7952987A" / L"settings.ini", "theirs");
  test::put(old / L"data" / L"7952987A" / L"saves" / L"slot.sav", "their save");
  make_package(here);
  test::put(here / L"data" / L"7952987A" / L"settings.ini", "neo's own");

  // The folder meant, from its saves, from the folder above it; this folder and no Larp folder are refused.
  CHECK(copy_source_of(old / L"data" / L"7952987A" / L"saves", here) == old);
  CHECK(copy_source_of(old, here) == old);
  CHECK(copy_source_of(folder.path(), here) == old);
  CHECK(plan_copy(copy_facts(copy_source_of(here / L"data", here), here), false, true).error.find("this folder") !=
        std::string::npos);
  test::put(folder.path() / L"empty" / L"note.txt", "");
  const Path nothing = copy_source_of(folder.path() / L"empty", here);
  CHECK(nothing == folder.path() / L"empty" && !plan_copy(copy_facts(nothing, here), false, true).error.empty());

  // This folder has data: not copied unless asked; asked, its own is renamed first and nothing is lost.
  const CopyFacts facts = copy_facts(old, here);
  CHECK(facts.has_program && facts.has_data && !facts.here_data_empty);
  CHECK(!plan_copy(facts, false, true).data);
  const CopyPlan plan = plan_copy(facts, false, true, true);
  REQUIRE(plan.error.empty() && plan.data_replaces);
  std::vector<std::string> said;
  CHECK(run_copy(plan, old, here, [&](std::string line) { said.push_back(std::move(line)); }).has_value());
  CHECK(test::get(here / L"data" / L"7952987A" / L"settings.ini") == "theirs");
  CHECK(test::get(here / L"data" / L"7952987A" / L"saves" / L"slot.sav") == "their save");
  CHECK(test::get(here / L"data-before-copy" / L"7952987A" / L"settings.ini") == "neo's own");
  CHECK(test::get(old / L"data" / L"7952987A" / L"settings.ini") == "theirs");
  // Again: the first kept copy stays, the second has a name of its own.
  CHECK(kept_data_folder(here) == here / L"data-before-copy-2");
  CHECK(run_copy(plan, old, here, [](std::string) {}).has_value());
  CHECK(is_folder(here / L"data-before-copy-2" / L"7952987A") && is_folder(here / L"data-before-copy" / L"7952987A"));

  // Through the page: a pick of the saves folder opens the sheet for the Larp folder, the choice re-plans.
  std::mutex m;
  std::condition_variable cv;
  std::function<void(App&)> back;
  App app(here, [&](std::function<void(App&)> call) {
    const std::lock_guard<std::mutex> hold(m);
    back = std::move(call);
    cv.notify_one();
  });
  app.load();
  app.use_copy_source(old / L"data" / L"7952987A");
  {
    std::unique_lock<std::mutex> hold(m);
    cv.wait_for(hold, std::chrono::seconds(20), [&] { return static_cast<bool>(back); });
  }
  REQUIRE(static_cast<bool>(back));
  back(app);
  CHECK(app.s.sheet == SheetKind::Copy && app.s.copy_from == old && !app.s.copy_plan.data);
  REQUIRE(ui::find_item(app.view(), "copy:data") != nullptr);
  app.act({"copy:data", 1});
  CHECK(app.s.copy_replace_data && app.s.copy_plan.data_replaces);
  app.act({"copy:data", 0});
  CHECK(!app.s.copy_plan.data);
}

TEST(launcher_alt_keys_other_than_alt_down_stay_windows_own) {
  constexpr auto down = static_cast<unsigned>(VK_DOWN);
  constexpr auto f4 = static_cast<unsigned>(VK_F4);
  CHECK(ui::view_key(false, down) == std::optional<unsigned>(down));
  CHECK(ui::view_key(false, f4) == std::optional<unsigned>(f4));
  CHECK(ui::view_key(true, down) == std::optional<unsigned>(f4));
  CHECK(!ui::view_key(true, VK_F4).has_value() && !ui::view_key(true, VK_SPACE).has_value());
}

TEST(launcher_starts_the_program_with_the_plans_arguments_environment_and_folder) {
  const test::Folder folder("start");
  const Path root = folder.path() / L"Larp Neo \u00FC";
  make_package(root, "frame_rate = 40\r\nstream_budget = 2000\r\n");
  // Variables of the launcher's own environment must not reach the program.
  SetEnvironmentVariableW(L"LARP_LOG", L"debug");
  SetEnvironmentVariableW(L"larp_hdr", L"1");
  SetEnvironmentVariableW(L"LARP_TRAINER", L"0");

  App app(root, {});
  app.load();
  app.s.console = Console::SeriesS;
  app.s.input = Input::KeyboardMouse;
  const Result<LaunchPlan> plan = app.plan();
  REQUIRE(plan.has_value());
  test::put(root / L"bin" / L"stub-exit.txt", "7");
  u32 pid = 0;
  const Result<RunEnd> end = run_game(*plan, [&](u32 id) { pid = id; });
  SetEnvironmentVariableW(L"LARP_LOG", nullptr);
  SetEnvironmentVariableW(L"larp_hdr", nullptr);
  SetEnvironmentVariableW(L"LARP_TRAINER", nullptr);
  REQUIRE(end.has_value());
  CHECK(end->exit_code == 7 && pid != 0);
  CHECK(end->crash_file.empty() && end->crash_line.empty());

  // The working folder, every argument and every LARP_ variable, as the program itself saw them.
  const std::string cwd = utf8(root);
  CHECK(record_lines(root, "cwd=") == std::vector<std::string>{cwd});
  const std::string title = utf8(root.parent_path() / L"the game \u00E9" / L"title_program.exe");
  CHECK(record_lines(root, "arg=") == (std::vector<std::string>{"run", title, "--execute", "--console", "series-s",
                                                               "--stream-budget", "2000", "--", "-skipIntro"}));
  std::vector<std::string> expected;
  for (const auto& [var, value] : plan->env) expected.push_back(utf8(var) + "=" + utf8(value));
  std::sort(expected.begin(), expected.end(),
            [](const std::string& a, const std::string& b) { return a.substr(0, a.find('=')) < b.substr(0, b.find('=')); });
  const std::vector<std::string> seen = record_lines(root, "env=");
  CHECK(seen == expected);
  CHECK(std::find(seen.begin(), seen.end(), "LARP_TRAINER=1") != seen.end());
  CHECK(std::find(seen.begin(), seen.end(), "LARP_CONTROLS=mnk") != seen.end());
  CHECK(std::find(seen.begin(), seen.end(), "LARP_FRAME_RATE=40") != seen.end());
  for (const std::string& var : seen) CHECK(!var.starts_with("LARP_LOG=") && !same_text(var.substr(0, 8), "larp_hdr"));

  // The folders were made, and the log has stdout first, then stderr; no second file is left.
  CHECK(is_folder(root / L"cache") && is_folder(root / L"data") && is_folder(root / L"logs"));
  const std::string log = test::get(root / L"logs" / L"play.log");
  const std::string_view said = "stub: a line on stdout\r\nstub: a line on stderr\r\nlauncher: larp.exe exited 0x00000007 after ";
  REQUIRE(log.starts_with(said));
  // The run's length in whole seconds: a stand-in ends within a few.
  const std::string_view rest = std::string_view(log).substr(said.size());
  CHECK(rest == "0 s\r\n" || rest == "1 s\r\n" || rest == "2 s\r\n" || rest == "3 s\r\n");
  CHECK(!is_file(root / L"logs" / L"play.log.err"));
}

TEST(launcher_finds_the_crash_file_of_the_run) {
  const test::Folder folder("crash");
  const Path root = folder.path() / L"LarpNeo";
  make_package(root);
  // An older crash file is not this run's.
  test::put(root / L"logs" / L"crash-20200101-000000.txt", "larp crashed: long ago\r\n");
  const u64 before = file_time_now();
  CHECK(!newest_crash(root / L"logs", before + 600'000'000).has_value());
  CHECK(newest_crash(root / L"logs", 0).has_value());

  App app(root, {});
  app.load();
  test::put(root / L"bin" / L"stub-exit.txt", "-1073741819");
  test::put(root / L"bin" / L"stub-crash.txt", "");
  Sleep(1100);  // file times are compared a second apart
  const Result<RunEnd> end = app.play_and_wait();
  REQUIRE(end.has_value());
  CHECK(end->exit_code == 0xC0000005);
  CHECK(end->crash_file == root / L"logs" / L"crash-20990101-000000.txt");
  CHECK(end->crash_line == "larp crashed: a made-up crash of the stub");
  CHECK(test::get(root / L"logs" / L"play.log").find("\r\nlauncher: larp.exe exited 0xC0000005 after ") != std::string::npos);

  // A run that ends well names no crash file, whatever lies in logs\.
  DeleteFileW((root / L"bin" / L"stub-exit.txt").c_str());
  const Result<RunEnd> fine = app.play_and_wait();
  REQUIRE(fine.has_value());
  CHECK(fine->exit_code == 0 && fine->crash_file.empty());
}

TEST(launcher_refuses_to_start_what_the_script_would_not) {
  const test::Folder folder("refuse");
  const Path root = folder.path() / L"LarpNeo";
  make_package(root, "frame_rate = 45\r\n");
  App app(root, {});
  app.load();
  CHECK(!app.plan().has_value() && !app.s.options_error.empty());
  // A line the script leaves out with a warning: the launcher starts, and has the warning.
  test::put(root / L"options.ini", "unknown_key = 1\r\n");
  app.load();
  CHECK(app.plan().has_value() && app.s.options_error.empty());
  CHECK(app.s.options_warnings ==
        std::vector<std::string>{"options.ini: not an option of this package, left out: unknown_key = 1"});
  test::put(root / L"options.ini", kOptions);
  app.load();
  CHECK(app.plan().has_value() && app.s.options_warnings.empty());
  // bin\ of another test (bin\package.txt against BUILD.txt's build): refused, as the script refuses it.
  const std::string build = test::get(root / L"BUILD.txt");
  test::put(root / L"BUILD.txt", "LarpCity Neo - Test 4 (Windows NVIDIA)\r\n\r\nBuild: neo-t4 (pre-release)\r\n");
  test::put(root / L"bin" / L"package.txt", "neo-t3\r\n");
  app.load();
  CHECK(!app.plan().has_value() && !app.play_and_wait().has_value());
  test::put(root / L"bin" / L"package.txt", "neo-t4\r\n");
  app.load();
  CHECK(app.plan().has_value());
  DeleteFileW((root / L"bin" / L"package.txt").c_str());
  test::put(root / L"BUILD.txt", build);
  app.load();
  CHECK(app.plan().has_value());
  // No game folder, a game folder without the program, no script, no program.
  DeleteFileW((root / L"game-dir.txt").c_str());
  app.load();
  CHECK(!app.plan().has_value() && !app.play_and_wait().has_value());
  test::put(root / L"game-dir.txt", utf8(folder.path()) + "\r\n");
  app.load();
  CHECK(!app.plan().has_value());
  make_package(root);
  DeleteFileW((root / L"bin" / L"launch.ps1").c_str());
  app.load();
  CHECK(!app.plan().has_value());
  make_package(root);
  DeleteFileW((root / L"bin" / L"larp.exe").c_str());
  app.load();
  CHECK(!app.plan().has_value());
  CHECK(!is_file(root / L"stub-record.txt"));
}

TEST(launcher_page_actions_write_the_files_and_keep_their_comments) {
  const test::Folder folder("actions");
  const Path root = folder.path() / L"LarpNeo";
  make_package(root);
  const std::string settings_text = test::fixture("settings.ini");
  test::put(settings_path(root), settings_text);
  App app(root, {});
  app.load();
  REQUIRE(app.s.options_error.empty() && app.s.have_settings);

  // The graphics mode and a start option: options.ini, with the file as it was kept once.
  app.act({"opt:graphics_mode", 1});
  app.act({"opt:frame_rate", 0});
  CHECK(test::get(root / L"options.ini") ==
        "; the launchers' options\r\nframe_rate = 30\r\nstream_budget = default\r\npreload_threads = high\r\n"
        "graphics_mode = low ; shipped\r\n");
  CHECK(test::get(root / L"options.ini.bak") == kOptions);
  CHECK(app.s.options.at("graphics_mode") == "low" && app.s.options.at("frame_rate") == "30");
  app.act({"opt:graphics_mode", 99});  // no such value: nothing
  app.act({"opt:no_such_key", 0});
  CHECK(app.s.options.at("graphics_mode") == "low");

  // A title setting, by the index of the list the file itself gives.
  const SettingDef* resolution = nullptr;
  for (const SettingDef& def : app.s.defs)
    if (def.key == "resolution") resolution = &def;
  REQUIRE(resolution != nullptr);
  const auto at = std::find(resolution->values.begin(), resolution->values.end(), "3440x1440");
  REQUIRE(at != resolution->values.end());
  app.act({"set:resolution", static_cast<int>(at - resolution->values.begin())});
  const std::string after = test::get(settings_path(root));
  CHECK(Ini::parse(after).get("resolution") == std::optional<std::string>("3440x1440"));
  CHECK(after.size() == settings_text.size() + 2);
  Path bak = settings_path(root);
  bak += L".bak";
  CHECK(test::get(bak) == settings_text);
  app.act({"set:some_future_key", 0});  // a key the file does not describe is never written
  app.act({"set:resolution", 999});
  CHECK(test::get(settings_path(root)) == after);

  // The Play page's choices are kept in launcher.ini, in this folder.
  app.act({"play:console", 1});
  app.act({"play:input", 2});
  app.act({"play:intro", 1});
  App next(root, {});
  next.load();
  CHECK(next.s.console == Console::SeriesS && next.s.input == Input::KeyboardMouse && next.s.intro);
  CHECK(next.s.options.at("graphics_mode") == "low");
  // Nothing was written outside the package's folder but what the test itself put there.
  usize beside = 0;
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(folder.path(), ec)) {
    (void)entry;
    ++beside;
  }
  CHECK(beside == 2);  // LarpNeo and the game's folder
}

TEST(launcher_pages_lay_out_inside_the_window_and_the_keyboard_reaches_every_control) {
  const test::Folder folder("pages");
  const Path root = folder.path() / L"LarpNeo";
  make_package(root);
  test::put(settings_path(root), test::fixture("settings.ini"));
  test::put(root / L"recommended-settings.txt", test::fixture("recommended-settings.txt"));
  ui::Canvas canvas;
  REQUIRE(canvas.init().has_value());
  App app(root, {});
  app.load();
  REQUIRE(app.s.report.has_value());
  for (const ui::Size size : {ui::Size{ui::kMinWidth - 16, ui::kMinHeight - 39}, ui::Size{1024, 681}, ui::Size{1900, 1000}}) {
    for (int page = 0; page <= static_cast<int>(Page::Updates); ++page) {
      for (const SheetKind sheet : {SheetKind::None, SheetKind::Apply}) {
        app.s.page = static_cast<Page>(page);
        app.s.sheet = sheet;
        if (sheet == SheetKind::Apply)
          app.s.changes = plan_apply(*app.s.report, app.s.options_ini, app.s.settings_ini, true, app.s.flavor);
        ui::View view = app.view();
        ui::Input input;
        canvas.layout(view, size, input);
        const std::vector<ui::Item>& items = sheet == SheetKind::None ? view.items : view.sheet->items;
        const float left = sheet == SheetKind::None ? ui::kPageLeft : view.sheet->box.l;
        const float right = sheet == SheetKind::None ? size.w : view.sheet->box.r;
        float bottom = -1e9f;
        for (const ui::Item& item : items) {
          // Inside the page's side of the window, and below what came before (buttons share a line).
          CHECK(item.box.l >= left && item.box.r <= right + 0.5f);
          CHECK(item.box.b >= item.box.t);
          if (item.kind != ui::Kind::Button) CHECK(item.box.t >= bottom - 0.5f);
          bottom = std::max(bottom, item.box.b);
          if (item.focusable()) CHECK(item.control.w() > 0 && item.control.l >= left && item.control.r <= right + 0.5f);
        }
        // Tab goes once around every control and comes back; each can be found again by its id.
        const std::vector<std::string> order = ui::focus_order(view);
        CHECK(!order.empty());
        std::vector<std::string> walked;
        for (usize i = 0; i < order.size(); ++i) {
          bool handled = false;
          CHECK(!ui::on_key(view, input, VK_TAB, false, false, &handled).has_value() && handled);
          walked.push_back(input.focus);
          canvas.reveal(view, size, input);
          canvas.layout(view, size, input);
          if (input.focus != "nav") {
            const ui::Item* const item = ui::find_item(view, input.focus);
            REQUIRE(item != nullptr);
            // The focused control was scrolled into the window.
            if (sheet == SheetKind::None) CHECK(item->box.t >= 0 && item->box.b <= size.h + 0.5f);
          }
        }
        CHECK(walked == order);
        std::vector<std::string> unique = order;
        std::sort(unique.begin(), unique.end());
        CHECK(std::adjacent_find(unique.begin(), unique.end()) == unique.end());
      }
    }
  }
  app.s.sheet = SheetKind::None;

  // Keys act: the arrows change the page, Space ticks, Escape closes the sheet, a list opens and picks.
  app.s.page = Page::Play;
  ui::View view = app.view();
  ui::Input input;
  canvas.layout(view, {1024, 681}, input);
  bool handled = false;
  (void)ui::on_key(view, input, VK_TAB, false, false, &handled);
  CHECK(input.focus == "nav" && input.focus_ring);
  std::optional<ui::Action> action = ui::on_key(view, input, VK_DOWN, false, false, &handled);
  REQUIRE(action.has_value());
  CHECK(action->id == "nav" && action->index == 1);
  action = ui::on_key(view, input, VK_TAB, true, true, &handled);
  REQUIRE(action.has_value());
  CHECK(action->id == "nav" && action->index == 4);
  input.focus = "play:intro";
  action = ui::on_key(view, input, VK_SPACE, false, false, &handled);
  REQUIRE(action.has_value());
  CHECK(action->id == "play:intro" && action->index == 1);
  input.focus = "play:console";
  action = ui::on_key(view, input, VK_RIGHT, false, false, &handled);
  REQUIRE(action.has_value());
  CHECK(action->id == "play:console" && action->index == 1);
  app.s.page = Page::Settings;
  view = app.view();
  canvas.layout(view, {1024, 681}, input);
  input.focus = "set:upscaler";
  CHECK(!ui::on_key(view, input, VK_RETURN, false, false, &handled).has_value());
  CHECK(input.open == "set:upscaler" && input.open_at == 0);
  (void)ui::on_key(view, input, VK_DOWN, false, false, &handled);
  (void)ui::on_key(view, input, VK_DOWN, false, false, &handled);
  action = ui::on_key(view, input, VK_RETURN, false, false, &handled);
  REQUIRE(action.has_value());
  CHECK(action->id == "set:upscaler" && action->index == 2 && input.open.empty());
  (void)ui::on_key(view, input, VK_F4, false, false, &handled);
  CHECK(input.open == "set:upscaler");
  CHECK(!ui::on_key(view, input, VK_ESCAPE, false, false, &handled).has_value() && input.open.empty());
  app.s.sheet = SheetKind::Apply;
  view = app.view();
  canvas.layout(view, {1024, 681}, input);
  action = ui::on_key(view, input, VK_ESCAPE, false, false, &handled);
  REQUIRE(action.has_value());
  CHECK(action->id == "sheet:cancel");

  // A click acts where it is released on the control it was pressed on.
  app.s.sheet = SheetKind::None;
  app.s.page = Page::Play;
  view = app.view();
  input = {};
  canvas.layout(view, {1024, 681}, input);
  const ui::Item* const play = ui::find_item(view, "play:go");
  REQUIRE(play != nullptr);
  const float x = (play->control.l + play->control.r) / 2;
  const float y = (play->control.t + play->control.b) / 2;
  const ui::Hit on_play = canvas.hit(view, input, {1024, 681}, x, y);
  CHECK(on_play.what == ui::Hit::What::Item && on_play.id == "play:go");
  ui::on_press(on_play, view, input);
  const ui::Hit away = canvas.hit(view, input, {1024, 681}, x, y + 300);
  CHECK(!ui::on_release(away, view, input).has_value());
  ui::on_press(on_play, view, input);
  action = ui::on_release(on_play, view, input);
  REQUIRE(action.has_value());
  CHECK(action->id == "play:go");
  const ui::Hit nav = canvas.hit(view, input, {1024, 681}, view.nav_boxes[2].l + 5, view.nav_boxes[2].t + 5);
  CHECK(nav.what == ui::Hit::What::Nav && nav.part == 2);
}
