/* Offline join of pipeline timing names to cached DXIL. Never opens a cache
 * for conversion. Run with the original translator switches in the environment.
 * The optional directory supplies earlier versions of translator source files
 * for comparisons where the rule selection and entry format are unchanged. */
#include <array>
#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <set>
#include <vector>

#include "larp/core/hash.h"
#include "larp/gpu/mesh_pair.h"
#include "larp/gpu/shader_cache.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/mesh_link.h"
#include "larp/shader/emit/shader.h"

namespace {
using namespace larp;
namespace em = shader::emit;
namespace cache = gpu::shader_cache;
namespace fs = std::filesystem;

std::string digits(std::span<const u8> bytes) {
  constexpr char alphabet[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (u8 b : bytes) {
    out += alphabet[b >> 4];
    out += alphabet[b & 15];
  }
  return out;
}

u32 number(std::string_view text) {
  u32 v{};
  const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
  if (ec != std::errc{} || end != text.data() + text.size()) throw std::runtime_error("invalid limit");
  return v;
}

auto digest(const fs::path& overlay) {
  Blake3 hash;
  for (const auto& src : shader::sources()) {
    std::string text;
    std::string_view bytes = src.text;
    if (!overlay.empty() && fs::is_regular_file(overlay / src.path)) {
      std::ifstream in(overlay / src.path, std::ios::binary);
      if (!in) throw std::runtime_error("unreadable source");
      text.assign(std::istreambuf_iterator<char>(in), {});
      bytes = text;
    }
    hash.pod(u64{bytes.size()}).update(bytes.data(), bytes.size());
  }
  hash.pod(em::loop_limit()).pod(em::shader::view_heap_limit()).pod(em::shader::view_title_limit());
  hash.pod(static_cast<u8>(em::host_uses_wave32())).pod(static_cast<u8>(em::host_nvidia()));
  for (const auto name : shader::kSwitches) {
    hash.update(name.data(), name.size()).update("=", 1);
    if (const char* v = std::getenv(std::string(name).c_str())) hash.update(v, std::char_traits<char>::length(v));
    hash.pod(u8{0});
  }
  if (const auto opt = em::translation_options(); opt.native_f16) hash.pod(static_cast<u8>(opt.supports_f16));
  hash.pod(em::shader_opt());
  return hash.finish256();
}

int run(int argc, char** argv) {
  const bool link = argc == 9 && std::string_view(argv[5]) == "--link";
  const bool replay = link || (argc > 7 && std::string_view(argv[5]) == "--replay");
  std::vector<u8> mesh, pixel;
  if (!replay && argc != 5 && argc != 6) {
    std::cerr << "usage: shader_index CACHE VIEW_COUNT TITLE_END WAVE_LANES [SOURCE_OVERLAY | --replay NEW_DIR HASH ... | --link NEW_DIR MESH PIXEL]\n";
    return 2;
  }
  const fs::path dir(argv[1]);
  const u32 count = number(argv[2]);
  if (count == 0 || number(argv[3]) >= count) return 2;
  em::set_host_nvidia(true);
  if (replay) em::set_host_native_f16(true);  // Replay targets the capable NVIDIA adapter.
  em::set_host_max_wave(number(argv[4]));
  em::shader::set_view_heap_limit(count - 1);
  em::shader::set_view_title_limit(number(argv[3]));
  std::set<std::string> wanted;
  if (replay) {
    wanted.insert(argv + 7, argv + argc);
    if (!fs::create_directory(argv[6])) return 7;
  }
  const auto build = digest(argc == 6 ? fs::path(argv[5]) : fs::path{});
  std::ifstream in(dir / "pipelines" / "created-shaders.bin", std::ios::binary);
  std::array<char, 8> tag{};
  if (!in.read(tag.data(), 8) || std::string_view(tag.data(), 8) != "VICPSHD1") return 3;
  std::vector<u8> bytes;
  usize records = 0, matched = 0;
  std::cout << "program,variant,key,stage,dxil_bytes\n";
  while (in.peek() != std::char_traits<char>::eof()) {
    u32 n = 0;
    if (!in.read(reinterpret_cast<char*>(&n), 4) || n == 0 || n > (64u << 20)) return 4;
    bytes.resize(n);
    if (!in.read(reinterpret_cast<char*>(bytes.data()), n)) return 4;
    ++records;
    const auto original = blake3_256(bytes);
    if (replay) {
      const auto name = digits(std::span(original).first(8));
      if (!wanted.erase(name)) continue;
      if (link) {
        (name == argv[7] ? mesh : pixel) = bytes;
        if (!wanted.empty()) continue;
        auto linked = em::link_mesh(mesh, pixel);
        if (!linked) return 10;
        const auto save = [&](const char* file, const auto& code) {
          std::ofstream out(fs::path(argv[6]) / file, std::ios::binary);
          out.write(reinterpret_cast<const char*>(code.data()), static_cast<std::streamsize>(code.size()));
          out.close();
          return out.good();
        };
        if (!save("mesh.dxil", linked->mesh.dxil) || !save("pixel.dxil", linked->pixel.dxil)) return 9;
        auto ms = em::translate(mesh);
        auto ps = em::translate(pixel);
        if (!ms || !ps) return 11;
        const auto id = gpu::mesh_pair::identity(ms->dxil, ps->dxil);
        const auto pair = gpu::mesh_pair::encode(id, linked->mesh.dxil, linked->pixel.dxil);
        ms->dxil.clear();
        ps->dxil.clear();
        linked->mesh.dxil.clear();
        linked->pixel.dxil.clear();
        // The runtime binds exactly the original root data and resources.
        if (*ms != linked->mesh || *ps != linked->pixel || !gpu::mesh_pair::decode(pair, id)) return 11;
        if (!save(gpu::mesh_pair::filename(id).c_str(), pair)) return 9;
        std::cerr << "removed " << linked->removed << " fields\n";
        return 0;
      }
      const auto result = em::translate(bytes);
      if (!result) {
        std::cerr << name << " failed " << result.error().message() << '\n';
        return 8;
      }
      std::ofstream out(fs::path(argv[6]) / (name + ".dxil"), std::ios::binary);
      out.write(reinterpret_cast<const char*>(result->dxil.data()), static_cast<std::streamsize>(result->dxil.size()));
      out.close();
      if (!out) return 9;
      ++matched;
      if (wanted.empty()) break;
      continue;
    }
    const auto rules = em::rules_for(bytes);
    const bool diagnostics = em::differs_by_diagnostics(bytes);
    for (const auto id : {cache::kConverter, cache::kQuadConverter}) {
      Blake3 h;
      h.update(id.data(), id.size()).pod(u8{0}).pod(cache::kVersion).update(build);
      h.pod(static_cast<u8>(em::host_uses_wave32())).pod(static_cast<u8>(diagnostics)).update(rules).update(bytes);
      const auto key = digits(h.finish256());
      const fs::path entry = dir / "shaders" / key.substr(0, 2) / key.substr(2);
      if (!fs::is_regular_file(entry)) continue;
      std::ifstream blob(entry, std::ios::binary);
      std::array<u32, 4> head{};
      if (!blob.read(reinterpret_cast<char*>(head.data()), 16) || head[0] != 0x31485356 ||
          head[3] != 0x43425844 || head[1] >= 8 || head[2] < 32 || fs::file_size(entry) < 12ull + head[2])
        return 5;
      ++matched;
      std::cout << digits(std::span(original).first(8)) << ',' << id << ',' << key << ',' << head[1] << ','
                << head[2] << '\n';
    }
  }
  std::cerr << "digest " << digits(build) << " records " << records << " hits " << matched << '\n';
  return matched && wanted.empty() ? 0 : 6;
}
}  // namespace

int main(int argc, char** argv) try {
  return run(argc, argv);
} catch (const std::exception& ex) {
  std::cerr << ex.what() << '\n';
  return 1;
}
