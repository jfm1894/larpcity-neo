#include "copy.h"

#include <windows.h>

#include <format>
#include <system_error>

namespace larp::launcher {

CopyPlan plan_copy(const CopyFacts& facts, bool cache_reusable, bool with_cache, bool replace_data) {
  CopyPlan plan;
  if (facts.same_folder) {
    plan.error = "That is this folder: name the regular Larp folder.";
    return plan;
  }
  if (!facts.has_program) {
    plan.error = "That is no Larp folder: there is no bin\\larp.exe in it, above it or in the folders in it. Choose "
                 "the regular Larp folder itself, the one with bin, cache and data in it.";
    return plan;
  }
  if (cache_reusable && with_cache) {
    if (facts.has_shaders) {
      plan.cache_parts.emplace_back("shaders");
      plan.cache_bytes += facts.shaders_bytes;
    }
    if (facts.has_pipelines) {
      plan.cache_parts.emplace_back("pipelines");
      plan.cache_bytes += facts.pipelines_bytes;
    }
  }
  plan.game_dir = facts.has_game_dir;
  plan.data = facts.has_data && (facts.here_data_empty || replace_data);
  plan.data_replaces = plan.data && !facts.here_data_empty;
  plan.controls = facts.has_controls && !facts.here_has_controls;

  if (plan.game_dir) plan.lines.emplace_back("game-dir.txt (where your game is)");
  if (plan.data_replaces)
    plan.lines.emplace_back("data\\ (saves and settings.ini), in place of this folder's: its own data\\ is kept as "
                            "data-before-copy\\");
  else if (plan.data) plan.lines.emplace_back("data\\ (saves and settings.ini)");
  else if (facts.has_data)
    plan.lines.emplace_back("data\\ NOT copied: this folder already has data (its own saves are kept; tick "
                            "\"Replace\" below to copy the Larp folder's in their place)");
  for (const std::string& part : plan.cache_parts)
    plan.lines.push_back(std::format("cache\\{} (only the files this folder lacks)", part));
  if (!plan.cache_parts.empty()) plan.lines.push_back(std::format("cache to copy: {}", size_text(plan.cache_bytes)));
  if (!cache_reusable)
    plan.lines.emplace_back(
        "shader cache NOT copied: this build cannot reuse it; the first start rebuilds it (30-60 minutes, once)");
  else if (!with_cache)
    plan.lines.emplace_back("shader cache NOT copied (your choice): the first start builds it once");
  if (plan.controls) plan.lines.emplace_back("controls.ini (your key bindings)");
  else if (facts.has_controls) plan.lines.emplace_back("controls.ini NOT copied: this folder has its own");
  if (plan.cache_bytes > 0 && facts.here_free_bytes < plan.cache_bytes + (u64{1} << 30)) {
    plan.error = std::format("Not enough space: the cache needs {}, {} is free. Free some space, or copy without the "
                             "cache (Neo then builds its own at the first start).",
                             size_text(plan.cache_bytes), size_text(facts.here_free_bytes));
  }
  return plan;
}

Path copy_source_of(const Path& picked, const Path& here) {
  return find_folder_with(picked, Path(L"bin") / L"larp.exe", 1, here).value_or(picked);
}

Path kept_data_folder(const Path& here) {
  Path kept = here / L"data-before-copy";
  for (int n = 2; is_folder(kept) || is_file(kept); ++n) kept = here / std::format(L"data-before-copy-{}", n);
  return kept;
}

bool cache_reusable_of(std::string_view copy_from_larp_ps1) noexcept {
  for (const std::string_view line : lines_of(copy_from_larp_ps1)) {
    const std::string_view t = trim(line);
    if (!t.starts_with("$cacheReusable")) continue;
    const usize eq = t.find('=');
    if (eq == std::string_view::npos) continue;
    return same_text(trim(t.substr(eq + 1)), "$true");
  }
  return false;
}

namespace {

namespace fs = std::filesystem;

u64 folder_bytes(const Path& folder) {
  u64 total = 0;
  std::error_code ec;
  for (fs::recursive_directory_iterator it(folder, fs::directory_options::skip_permission_denied, ec), end;
       !ec && it != end; it.increment(ec)) {
    std::error_code file_ec;
    if (it->is_regular_file(file_ec) && !file_ec) {
      const u64 size = it->file_size(file_ec);
      if (!file_ec) total += size;
    }
  }
  return total;
}

// Copies a folder's files into another, folders made as needed. `only_missing`: a file the other folder
// has is left as it is.
Result<void> copy_tree(const Path& from, const Path& to, bool only_missing) {
  std::error_code ec;
  fs::create_directories(to, ec);
  if (ec) return fail(std::format("could not make {}: {}", utf8(to), ec.message()));
  for (fs::recursive_directory_iterator it(from, fs::directory_options::none, ec), end; !ec && it != end;
       it.increment(ec)) {
    std::error_code step;
    const Path rel = fs::relative(it->path(), from, step);
    if (step) return fail(std::format("could not read {}: {}", utf8(it->path()), step.message()));
    const Path target = to / rel;
    if (it->is_directory(step)) {
      fs::create_directories(target, step);
      if (step) return fail(std::format("could not make {}: {}", utf8(target), step.message()));
      continue;
    }
    if (!it->is_regular_file(step)) continue;
    if (CopyFileW(it->path().c_str(), target.c_str(), only_missing ? TRUE : FALSE) == 0) {
      const DWORD error = GetLastError();
      if (only_missing && (error == ERROR_FILE_EXISTS || error == ERROR_ALREADY_EXISTS)) continue;
      return fail(std::format("copying {} failed: Windows error {}", utf8(it->path()), error));
    }
  }
  if (ec) return fail(std::format("could not read {}: {}", utf8(from), ec.message()));
  return {};
}

}  // namespace

CopyFacts copy_facts(const Path& regular, const Path& here) {
  CopyFacts facts;
  std::error_code ec;
  facts.same_folder = fs::equivalent(regular, here, ec) && !ec;
  facts.has_program = is_file(regular / L"bin" / L"larp.exe");
  facts.has_game_dir = is_file(regular / L"game-dir.txt");
  facts.has_data = is_folder(regular / L"data");
  facts.has_shaders = is_folder(regular / L"cache" / L"shaders");
  facts.has_pipelines = is_folder(regular / L"cache" / L"pipelines");
  facts.has_controls = is_file(regular / L"controls.ini");
  if (facts.has_shaders) facts.shaders_bytes = folder_bytes(regular / L"cache" / L"shaders");
  if (facts.has_pipelines) facts.pipelines_bytes = folder_bytes(regular / L"cache" / L"pipelines");
  facts.here_data_empty = is_empty_folder(here / L"data");
  facts.here_has_controls = is_file(here / L"controls.ini");
  ULARGE_INTEGER free{};
  if (GetDiskFreeSpaceExW(here.c_str(), &free, nullptr, nullptr) != 0) facts.here_free_bytes = free.QuadPart;
  return facts;
}

Result<void> run_copy(const CopyPlan& plan, const Path& regular, const Path& here,
                      const std::function<void(std::string)>& said) {
  if (!plan.error.empty()) return fail(plan.error);
  if (plan.game_dir) {
    if (CopyFileW((regular / L"game-dir.txt").c_str(), (here / L"game-dir.txt").c_str(), FALSE) == 0)
      return fail(std::format("copying game-dir.txt failed: Windows error {}", GetLastError()));
    said("game-dir.txt copied");
  }
  if (plan.data) {
    if (plan.data_replaces && !is_empty_folder(here / L"data")) {
      const Path kept = kept_data_folder(here);
      if (MoveFileExW((here / L"data").c_str(), kept.c_str(), 0) == 0) {
        const DWORD error = GetLastError();
        return fail(std::format("this folder's data\\ could not be renamed to {} (Windows error {}); nothing of it "
                                "was changed. Is the game still running?",
                                utf8(kept.filename()), error));
      }
      said(std::format("this folder's data\\ kept as {}\\", utf8(kept.filename())));
    }
    if (Result<void> done = copy_tree(regular / L"data", here / L"data", false); !done) return done;
    said("data\\ copied (saves, settings.ini)");
  }
  for (const std::string& part : plan.cache_parts) {
    const Path sub = Path(L"cache") / wide(part);
    if (Result<void> done = copy_tree(regular / sub, here / sub, true); !done) return done;
    said(std::format("cache\\{} copied", part));
  }
  if (plan.controls) {
    if (CopyFileW((regular / L"controls.ini").c_str(), (here / L"controls.ini").c_str(), TRUE) == 0)
      return fail(std::format("copying controls.ini failed: Windows error {}", GetLastError()));
    said("controls.ini copied");
  }
  return {};
}

}  // namespace larp::launcher
