// The launcher itself: what it knows of the package's folder (State), the five pages made from it (view),
// and what each control does (act). The window (main.cpp) only draws the view and hands the actions over;
// the render test draws the same views into bitmaps without one.
//
// Everything that takes time (the game's run, a copy, larp.exe's commands, the update check) runs on a
// thread of its own and comes back to the window's thread through `post`.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "advice.h"
#include "copy.h"
#include "ini.h"
#include "launch.h"
#include "release.h"
#include "settings.h"
#include "shell.h"
#include "ui.h"

namespace larp::launcher {

enum class Page : unsigned char { Play, ThisPc, Settings, Tools, Updates };
enum class Run : unsigned char { Idle, Running, Ended, Failed };
enum class SheetKind : unsigned char { None, Apply, Copy };
enum class Busy : unsigned char { No, Yes, Done, Failed };

struct State {
  Path root;
  Page page = Page::Play;

  // The package.
  std::string build;  // BUILD.txt's name, as neo-t3
  Flavor flavor = Flavor::Nvidia;
  bool have_program = false;  // bin\larp.exe
  std::string package_error;  // bin\ is another package's (launch.h, package_mismatch)
  std::optional<TitleFacts> title;
  std::string title_error;
  std::optional<Path> game_dir;
  bool have_title = false;  // the title's program is in the game's folder
  // What the last choice of the game folder came to, under the Play page's button.
  std::string folder_said;
  bool folder_failed = false;

  // options.ini and settings.ini.
  bool have_options = false;
  Ini options_ini;
  Options options;
  std::string options_error;
  std::vector<std::string> options_warnings;  // lines of options.ini left out, as the script warns of them
  bool have_settings = false;
  Ini settings_ini;
  std::vector<SettingDef> defs;

  // The player's choices for Play (launcher.ini).
  Console console = Console::SeriesX;
  Input input = Input::Auto;
  bool intro = false;

  // The game's run.
  Run run = Run::Idle;
  u32 pid = 0;
  std::string run_since;
  std::string run_error;
  RunEnd end;

  // This PC.
  std::optional<PcReport> report;
  std::string report_note;
  Busy live = Busy::No;
  std::string applied;  // what the last Apply wrote

  // The sheet over the page.
  SheetKind sheet = SheetKind::None;
  std::vector<Change> changes;
  Path copy_from;
  CopyFacts copy_facts;
  CopyPlan copy_plan;
  bool copy_with_cache = true;
  bool copy_replace_data = false;  // the player's choice: data\ over this folder's own
  bool cache_reusable = false;

  // Tools. Which of its commands the package's larp.exe has is asked of larp.exe itself (`--help`);
  // a tool it does not have is not offered.
  Busy commands = Busy::No;
  bool can_zip = false;  // larp.exe zip-logs
  bool can_nv = false;   // larp.exe nv-profile
  Busy copy = Busy::No;
  std::vector<std::string> copy_said;
  Busy nv = Busy::No;
  std::string nv_text;
  int nv_size = 1;  // 0: 1024 MiB, 1: 2048 MiB
  Busy zip = Busy::No;
  std::string zip_text;

  // Updates.
  Busy check = Busy::No;
  std::optional<Release> newest;
  std::string check_error;

  // The display, for the resolutions.
  std::vector<Mode> modes;
  Mode mode_now;
};

class App {
 public:
  // Runs a function on the window's thread, later.
  using Post = std::function<void(std::function<void(App&)>)>;

  App(Path root, Post post);

  // Reads the package's files anew. Fast; called at the start and after anything that writes one.
  void load();
  [[nodiscard]] ui::View view() const;
  // What a control does. May start a thread; never waits.
  void act(const ui::Action& action);

  // Asks larp.exe which commands it has, once, on a thread of its own. The window calls it at its start.
  void ask_commands();

  // The start of larp.exe for the choices now, or why not.
  [[nodiscard]] Result<LaunchPlan> plan() const;
  // Starts the game and answers its end; for the launcher without a window (`--play`).
  [[nodiscard]] Result<RunEnd> play_and_wait();

  // The game folder the player picked (the folder dialog's answer): the folder with the title's program in
  // it, at the folder picked, above it or up to two levels in it, written to game-dir.txt (as configure.cmd
  // writes it; series-x.cmd and series-s.cmd read the same file) and read back. Answers the folder kept, or
  // why none was; either is in folder_said.
  Result<Path> use_game_folder(const Path& picked);
  // The regular Larp folder the player picked for the copy: the copy's sheet is shown for the folder meant
  // (copy_source_of) once its files are asked, on a thread of its own.
  void use_copy_source(const Path& picked);

  State s;
  void* window = nullptr;  // the owner of the dialogs

 private:
  void background(std::function<std::function<void(App&)>()> work);
  void save_choices();
  void set_option(std::string_view key, std::string_view value);
  void set_setting(std::string_view key, std::string_view value);
  void choose_game_folder();
  void start_game();
  void start_live_check();
  void open_apply();
  void pick_copy_source();
  void start_copy();
  void refresh_heap();
  void set_heap();
  void zip_logs();
  void check_updates();
  [[nodiscard]] std::map<std::wstring, std::wstring> tool_env() const;

  Post post_;
  bool options_saved_ = false;   // options.ini.bak was made this session
  bool settings_saved_ = false;  // settings.ini.bak
  bool heap_asked_ = false;
};

// The settings file of the title, under the package's data folder.
[[nodiscard]] Path settings_path(const Path& root);

}  // namespace larp::launcher
