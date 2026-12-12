// Port of larp-gpu pipeline.rs's shader half: a container's translation,
// made once on first use through the shader cache and the translator behind
// it (gpu/shader_cache.h), and what its console code can store to.
#include <windows.h>

#include <algorithm>
#include <chrono>

#include "larp/core/log.h"
#include "larp/core/prof.h"
#include "larp/gpu/pipeline_parts.h"
#include "larp/gpu/shader_cache.h"
#include "larp/shader/dxbc.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/gfx10.h"

namespace larp::gpu::pipeline {
namespace {

using Clock = std::chrono::steady_clock;

// Translations kept and the bytes of their host code.
std::atomic<u64> g_kept_translations{0}, g_kept_translation_bytes{0};
// The time taken to have a translation, in ns: by the thread that made it,
// and by threads that waited for another's to be made.
std::array<std::atomic<u64>, 2> g_translation_ns{};

// `cell`'s translation, made by `init` on first use, its time counted unless
// it was there already.
template <class F>
const Translated* timed(detail::OnceCell<std::optional<Translated>>& cell, F&& init) {
  if (const auto* t = cell.get()) return t->has_value() ? &**t : nullptr;
  const auto began = Clock::now();
  bool made_here = false;
  const auto& t = cell.get_or_init([&] {
    made_here = true;
    return init();
  });
  const u64 ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - began).count());
  g_translation_ns[made_here ? 0 : 1].fetch_add(ns, std::memory_order_relaxed);
  return t.has_value() ? &*t : nullptr;
}

bool own_stage(const shader::NativeProgram& p) {
  using shader::HwStage;
  return p.stage == HwStage::Vs || p.stage == HwStage::Ps || p.stage == HwStage::Ms || p.stage == HwStage::Cs;
}

// Translated of `host` and the console programs of its container.
Translated native_half(HostShader host, std::vector<shader::NativeProgram> programs) {
  Translated t;
  t.host = std::move(host);
  t.stores = programs.empty() || std::ranges::any_of(programs, detail::stores);
  t.stores_by_address = programs.empty() || std::ranges::any_of(programs, detail::stores_by_address);
  t.stores_images = programs.empty() || std::ranges::any_of(programs, detail::stores_images);
  for (const auto& p : programs)
    if (const auto* cs = std::get_if<shader::ComputeIo>(&p.io)) {
      t.threads = cs->threads;
      break;
    }
  if (const auto own = std::ranges::find_if(programs, own_stage); own != programs.end()) t.used = std::move(own->used);
  return t;
}

// The console programs of `container`; none for one that is no container or
// whose programs do not read (`error`: why, if asked).
std::optional<std::vector<shader::NativeProgram>> programs_of(std::span<const u8> container, bool need_part,
                                                              std::string* error) {
  const auto c = shader::Container::parse(container);
  if (!c) {
    if (error != nullptr) *error = c.error().message();
    return std::nullopt;
  }
  const shader::Part* const part = c->part(shader::fourcc::kDxil);
  if (part == nullptr) {
    if (need_part) return std::nullopt;
    return std::vector<shader::NativeProgram>();
  }
  auto programs = shader::native_programs(part->data);
  if (!programs) {
    if (error != nullptr) *error = programs.error().message();
    return std::nullopt;
  }
  return std::move(*programs);
}

// The translation of `container`, or with `quad_masked` its quad mask variant.
std::expected<Translated, std::string> translate(std::span<const u8> container, bool quad_masked) {
  // The translation depends on it (a view index past a capped heap).
  if (pipeline_hooks().descriptor_probe_view_limit != nullptr) pipeline_hooks().descriptor_probe_view_limit();
  std::string error;
  auto programs = programs_of(container, false, &error);
  if (!programs) return std::unexpected(std::move(error));
  auto host = quad_masked ? shader_cache::host_shader_quad_masked(container) : shader_cache::host_shader(container);
  if (!host) return std::unexpected(std::move(host.error()));
  return native_half(std::move(*host), std::move(*programs));
}

// For a program that does not translate, what its replacement binds when the
// folder has one with an interface, and the console resources its code reads,
// as `translate` gives them.
std::optional<Translated> untranslated(std::span<const u8> container, std::string_view hash, std::string_view stage) {
  if (pipeline_hooks().replace_without_translation == nullptr) return std::nullopt;
  auto programs = programs_of(container, true, nullptr);
  if (!programs) return std::nullopt;
  const auto native = std::ranges::find_if(*programs, own_stage);
  if (native == programs->end()) return std::nullopt;
  auto host = pipeline_hooks().replace_without_translation(hash, stage, *native);
  if (!host) return std::nullopt;
  return native_half(std::move(*host), std::move(*programs));
}

// Whether the console depth-tests the pixel program of `container` before it
// runs (its depth control's test-before-the-program bit, 12, with no depth,
// stencil or coverage export, bits 0 to 2 and 8). For the log: the
// translation declares such a program early depth and stencil to the host
// unless its outputs' kinds forbid it, and its quad mask variant does not.
bool depth_first(std::span<const u8> container) {
  const auto programs = programs_of(container, true, nullptr);
  if (!programs) return false;
  return std::ranges::any_of(*programs, [](const shader::NativeProgram& p) {
    const auto* ps = std::get_if<shader::PsIo>(&p.io);
    return p.stage == shader::HwStage::Ps && ps != nullptr && (ps->db_shader_control & (u32{1} << 12)) != 0 &&
           (ps->db_shader_control & (0b111u | u32{1} << 8)) == 0;
  });
}

void write_whole(const Path& path, std::span<const u8> bytes) {
  const HANDLE file = CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS,
                                  FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE) return;
  usize at = 0;
  while (at < bytes.size()) {
    DWORD wrote = 0;
    if (WriteFile(file, bytes.data() + at, static_cast<DWORD>(std::min<usize>(bytes.size() - at, usize{1} << 30)),
                  &wrote, nullptr) == 0 || wrote == 0)
      break;
    at += wrote;
  }
  CloseHandle(file);
}

bool has(std::string_view name, std::string_view part) { return name.find(part) != std::string_view::npos; }
// A store or atomic that reaches memory other than the program's own scratch;
// an instruction outside our table counts as one.
bool memory_store(const std::optional<std::string_view>& name) {
  return !name || ((has(*name, "store") || has(*name, "atomic")) && !has(*name, "scratch"));
}
bool indirect_jump(const std::optional<std::string_view>& name) {
  return !name || *name == "s_setpc_b64" || *name == "s_swappc_b64";
}

}  // namespace

const Translated* Shader::translated() const {
  return timed(translated_, [&]() -> std::optional<Translated> {
    const PipelineHooks& hooks = pipeline_hooks();
    std::expected<Translated, std::string> done = [&] {
      LARP_ZONE("shader translation");
      return translate(container_, false);
    }();
    // A program that does not translate, with a replacement whose interface
    // is made from the console layout.
    bool without = false;
    if (!done) {
      if (auto t = untranslated(container_, hash, stage)) {
        LARP_LOG(Debug, "gpu", "shader: does not translate, its replacement is used without a translation",
                 log_arg("stage", stage), log_arg("hash", hash), log_arg("error", done.error()));
        done = std::move(*t);
        without = true;
      }
    }
    // `LARP_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`)
    // and as translated (`.dxil`), by the hash crash reports name it with.
    if (const auto dir = detail::env("LARP_SHADER_SAVE")) {
      const Path folder(*dir);
      std::error_code ec;
      std::filesystem::create_directories(folder, ec);
      const std::string stem = hash + "." + std::string(stage);
      write_whole(folder / (stem + ".cdxil"), container_);
      if (done) write_whole(folder / (stem + ".dxil"), done->host.dxil);
    }
    // Our own code for the program in place of the translation's, its
    // bindings the translation's; after the save, which keeps the
    // translator's output.
    if (done) {
      // Replacements target the original binding layout, including the
      // table SRV and host-word indices. Give them that exact interface.
      if (!done->host.table_cbvs.empty() && hooks.replace_present && hooks.replace_present(hash, stage)) {
        const auto raw = shader_cache::translator_hooks().translate;
        if (raw) {
          auto base = shader::emit::with_table_cbv_limit(0, [&] { return raw(container_); });
          if (base) done->host = std::move(*base);
        }
      }
      const bool applied = hooks.replace_apply != nullptr && hooks.replace_apply(hash, stage, &done->host);
      done->replaced = applied;
      if (without && !applied)
        done = std::unexpected(std::string("it does not translate, and its replacement was refused"));
    } else if (hooks.replace_untranslated != nullptr) {
      hooks.replace_untranslated(hash, stage);
    }
    if (done) {
      if (hooks.halves_translated != nullptr) hooks.halves_translated(hash, stage, done->host);
      g_kept_translations.fetch_add(1, std::memory_order_relaxed);
      g_kept_translation_bytes.fetch_add(done->host.dxil.size(), std::memory_order_relaxed);
      LARP_LOG(Trace, "gpu", "shader: translated", log_arg("stage", stage), log_arg("hash", hash),
               log_arg("user_data", done->host.user_data.size()), log_arg("samplers", done->host.samplers.size()));
    } else {
      LARP_LOG(Warn, "gpu", "shader: does not translate, its pipelines' draws are dropped", log_arg("stage", stage),
               log_arg("hash", hash), log_arg("error", done.error()));
    }
    const auto& translator = shader_cache::translator_hooks();
    if (translator.live_quads_fell_back != nullptr)
      if (const auto e = translator.live_quads_fell_back())
        LARP_LOG(Debug, "gpu",
                 "killed lanes: leave at the kill in this program, which does not translate with them going on with "
                 "their quad",
                 log_arg("hash", hash), log_arg("error", *e));
    if (!done) return std::nullopt;
    return std::move(*done);
  });
}

const Translated* Shader::quad_translated() const {
  return timed(quad_, [&]() -> std::optional<Translated> {
    if (stage != "pixel") return std::nullopt;
    const Translated* const base = translated();
    if (base == nullptr) return std::nullopt;
    if (base->replaced) {
      LARP_LOG(Warn, "gpu",
               "quad mask variant: none for a replaced pixel program, its draws with a quad sample mask are drawn "
               "whole",
               log_arg("hash", hash));
      return std::nullopt;
    }
    auto done = [&] {
      LARP_ZONE("shader translation (quad mask variant)");
      return translate(container_, true);
    }();
    if (!done) {
      LARP_LOG(Warn, "gpu", "quad mask variant: does not translate, draws with a quad sample mask are drawn whole",
               log_arg("hash", hash), log_arg("error", done.error()));
      return std::nullopt;
    }
    LARP_LOG(Trace, "gpu", "quad mask variant: translated", log_arg("hash", hash),
             log_arg("depth_tested_first_on_the_console", depth_first(container_)),
             log_arg("stores", done->stores || done->stores_images));
    return std::move(*done);
  });
}

std::array<u64, 4> kept() noexcept {
  return {detail::kept_containers(0), detail::kept_containers(1),
          g_kept_translations.load(std::memory_order_relaxed),
          g_kept_translation_bytes.load(std::memory_order_relaxed)};
}

std::array<u64, 2> translation_ns() noexcept {
  return {g_translation_ns[0].load(std::memory_order_relaxed), g_translation_ns[1].load(std::memory_order_relaxed)};
}

std::shared_ptr<Shader> quad_mask_stage(const Shader& first) {
  const Translated* const base = first.translated();
  if (base == nullptr) return nullptr;
  const auto& translator = shader_cache::translator_hooks();
  shader_cache::Translation host = translator.quad_mask_ps != nullptr
                                       ? translator.quad_mask_ps(base->host.dxil)
                                       : std::unexpected(std::string("no translator is installed"));
  if (!host) {
    LARP_LOG(Warn, "gpu", "quad mask variant: no pixel stage made", log_arg("first", first.hash),
             log_arg("error", host.error()));
    return nullptr;
  }
  Translated t;
  t.host = std::move(*host);
  // (not a program's hash: nothing is found by it)
  auto stage = std::make_shared<Shader>("pixel", first.hash + "-quad-mask", std::vector<u8>());
  stage->set_translated(std::move(t));
  return stage;
}

namespace detail {

// Whether a console program can store to buffer memory: it has a buffer,
// typed-buffer, scalar-memory, flat or global store or atomic, or code that
// is not all known (an instruction of those kinds outside our table, an
// indirect jump, code that does not decode). Stores to textures (image
// instructions) and to the program's own scratch memory do not count: neither
// reaches a buffer's host copy.
bool stores(const shader::NativeProgram& program) {
  using shader::gfx10::Encoding;
  const auto code = shader::gfx10::decode(program.code);
  if (!code) return true;
  return std::ranges::any_of(*code, [](const shader::gfx10::Instruction& i) {
    switch (i.encoding) {
      case Encoding::Mubuf:
      case Encoding::Mtbuf:
      case Encoding::Smem:
      case Encoding::Flat:
      case Encoding::Global: return memory_store(i.name());
      case Encoding::Sop1: return indirect_jump(i.name());
      default: return false;
    }
  });
}

// Whether a console program can store to a texture through unordered access:
// an image store or atomic, or code that does not decode. With `stores` these
// are all of a program's unordered-access writes.
bool stores_images(const shader::NativeProgram& program) {
  const auto code = shader::gfx10::decode(program.code);
  if (!code) return true;
  return std::ranges::any_of(*code, [](const shader::gfx10::Instruction& i) {
    if (i.encoding != shader::gfx10::Encoding::Mimg) return false;
    const auto name = i.name();
    return !name || has(*name, "store") || has(*name, "atomic");
  });
}

// Whether a console program can store through a raw address (title memory by
// address): a flat, global or scalar-memory store or atomic, or code that is
// not all known. A program that reads by address and stores only through its
// views writes no copy of title memory by address.
bool stores_by_address(const shader::NativeProgram& program) {
  using shader::gfx10::Encoding;
  const auto code = shader::gfx10::decode(program.code);
  if (!code) return true;
  return std::ranges::any_of(*code, [](const shader::gfx10::Instruction& i) {
    switch (i.encoding) {
      case Encoding::Smem:
      case Encoding::Flat:
      case Encoding::Global: return memory_store(i.name());
      case Encoding::Sop1: return indirect_jump(i.name());
      default: return false;
    }
  });
}

}  // namespace detail

}  // namespace larp::gpu::pipeline
