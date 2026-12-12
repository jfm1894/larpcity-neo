// "Copy from a regular LarpCity install": what the package's copy-from-larp.ps1 copies, decided the same
// way. The regular folder is only read.
//
//   game-dir.txt        always, when the regular folder has one (it replaces this folder's)
//   data\               saves and settings.ini, when this folder has no data yet; when it has (the game
//                       was started here once), only when the player asks to replace it, and then this
//                       folder's data\ is first renamed to data-before-copy\ (nothing of it is deleted)
//   cache\shaders       only when this build can reuse a copied cache (the packer writes that into the
//   cache\pipelines     script: `$cacheReusable`), and then only the files this folder lacks
//   controls.ini        only when this folder has none
// Not copied: the rest of cache\, options.ini, mods\.
#pragma once

#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "util.h"

namespace larp::launcher {

// What the two folders have, as the plan needs it.
struct CopyFacts {
  bool same_folder = false;      // the folder named is this one
  bool has_program = false;      // bin\larp.exe in the regular folder
  bool has_game_dir = false;     // game-dir.txt
  bool has_data = false;         // the data folder
  bool has_shaders = false;      // cache\shaders
  bool has_pipelines = false;    // cache\pipelines
  bool has_controls = false;     // controls.ini
  u64 shaders_bytes = 0;
  u64 pipelines_bytes = 0;
  bool here_data_empty = true;   // this folder: no data\, or an empty one
  bool here_has_controls = false;
  u64 here_free_bytes = 0;
};

struct CopyPlan {
  std::string error;  // not empty: nothing is copied, and why
  bool game_dir = false;
  bool data = false;
  bool data_replaces = false;  // this folder's data\ is renamed to data-before-copy\ first
  bool controls = false;
  std::vector<std::string> cache_parts;  // "shaders", "pipelines"
  u64 cache_bytes = 0;
  // What is shown before anything is copied: one line for each thing copied or left, as the script says it.
  std::vector<std::string> lines;
};

// `cache_reusable`: the build's flag; `with_cache`: the player's choice (the script's -NoCache, reversed);
// `replace_data`: the player's choice to copy data\ over this folder's own (kept as data-before-copy\).
[[nodiscard]] CopyPlan plan_copy(const CopyFacts& facts, bool cache_reusable, bool with_cache,
                                 bool replace_data = false);

// The regular folder meant by the folder the player picked: the one with bin\larp.exe in it at the folder
// picked, above it (data\, its saves or cache\ was picked) or in it (the folder above was picked), this
// folder passed over below the one picked. The folder picked itself when there is none, so that the plan
// says why it is refused.
[[nodiscard]] Path copy_source_of(const Path& picked, const Path& here);

// What this folder's data\ is renamed to before a copy replaces it: data-before-copy, or with -2, -3 …
// when that is taken.
[[nodiscard]] Path kept_data_folder(const Path& here);

// The flag as the packer wrote it into bin\copy-from-larp.ps1 (`$cacheReusable = $true`); false when the
// script does not say, so that a cache that could not be reused is never copied.
[[nodiscard]] bool cache_reusable_of(std::string_view copy_from_larp_ps1) noexcept;

// Asks the two folders.
[[nodiscard]] CopyFacts copy_facts(const Path& regular, const Path& here);

// Does the plan. `said` gets a line after each part. The regular folder is opened for reading only.
[[nodiscard]] Result<void> run_copy(const CopyPlan& plan, const Path& regular, const Path& here,
                                    const std::function<void(std::string)>& said);

}  // namespace larp::launcher
