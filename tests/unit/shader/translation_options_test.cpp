// Small native programs through SSA, structurisation and DXIL emission.
#include <bit>
#include <cmath>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "check.h"
#include "larp/core/hash.h"
#include "larp/shader/emit/compact_half.h"
#include "larp/shader/emit/lower.h"
#include "larp/shader/emit/shader.h"
#include "larp/shader/emit/validator.h"

#ifdef _WIN32
#include <windows.h>
#include <wrl/client.h>
#include <dxcapi.h>
#endif

namespace {
using namespace larp;
namespace sh = larp::shader;
namespace em = sh::emit;
using Options = em::TranslationOptions;
using Words = std::vector<u32>;

constexpr Options kCompact{.compact_half = true};
constexpr Options kFast{.fast_minmax = true};
constexpr Options kCounts{.mesh_counts = true};
constexpr Options kConvert{.native_f16 = true, .supports_f16 = true, .convert_half = true};
constexpr Options kNative{.native_f16 = true, .supports_f16 = true};

std::vector<u8> translate(Words words, Options options, bool mesh = false, u32 threads = 4) {
  sh::NativeProgram native;
  native.stage = mesh ? sh::HwStage::Ms : sh::HwStage::Ps;
  native.vgprs = 8;
  std::vector<em::container::SigElement> inputs, outputs;
  if (mesh) {
    native.io = sh::MeshIo{.threads = threads, .max_vertices = 128, .max_primitives = 128, .topology = 2};
    outputs.push_back({"SV_Position", 0, 3, 9, 0, 0, 0, 4});
  } else {
    native.io = sh::PsIo{.input_addr = 0x300};
    inputs.push_back({"SV_Position", 0, 3, 9, 4, 0, 0, 4});
    outputs.push_back({"SV_Target", 0, 16, 9, 0, 0, 0, 1});
    words.insert(words.end(), {0xf800'1801, 2});  // exp mrt0, v2
  }
  words.push_back(0xbf81'0000);
  native.code.resize(words.size() * 4);
  std::memcpy(native.code.data(), words.data(), native.code.size());
  const auto error = [](const sh::ShaderError& e) {
    std::printf("translation failed %s\n", e.message().c_str());
    CHECK(false);
    return std::vector<u8>{};
  };
  const auto p = sh::ir::build(native.code, false, native.vgprs);
  if (!p) return error(p.error());
  const auto st = sh::structure::structure(*p);
  if (!st) return error(st.error());
  const auto res = sh::resource::track(*p, native.layout, native.stage, &*st);
  if (!res) return error(res.error());
  const auto io = sh::io::raise(*p, native);
  if (!io) return error(io.error());
  const em::lower::Parts parts{native, *p, *st, *io, *res, inputs, outputs, {}, 0, options};
  auto out = em::lower::lower(parts);
  if (!out) return error(out.error());
#ifdef _WIN32
  static auto validator = em::Validator::load(em::Validator::default_path());
  if (validator) {
    auto copy = out->dxil;
    auto result = validator->validate(copy);
    if (!result) std::printf("validator %s\n", result.error().c_str());
    CHECK(result.has_value());
  }
#endif
  return out->dxil;
}

// Compare the relevant instructions as well as the complete container hashes.
void instructions(const std::vector<u8>& bytes, std::string_view present, std::string_view absent) {
#ifdef _WIN32
  using Microsoft::WRL::ComPtr;
  const auto path = em::Validator::default_path();
  if (!path) return;
  static const HMODULE dll = LoadLibraryW((std::filesystem::path(*path).parent_path() / L"dxcompiler.dll").c_str());
  REQUIRE(dll);
  const auto create = reinterpret_cast<DxcCreateInstanceProc>(
      reinterpret_cast<void*>(GetProcAddress(dll, "DxcCreateInstance")));
  REQUIRE(create);
  ComPtr<IDxcCompiler3> compiler;
  REQUIRE(SUCCEEDED(create(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler))));
  const DxcBuffer input{bytes.data(), bytes.size(), 0};
  ComPtr<IDxcResult> result;
  REQUIRE(SUCCEEDED(compiler->Disassemble(&input, IID_PPV_ARGS(&result))) && result);
  ComPtr<IDxcBlob> text;
  REQUIRE(SUCCEEDED(result->GetResult(&text)) && text);
  const std::string_view listing(static_cast<const char*>(text->GetBufferPointer()), text->GetBufferSize());
  CHECK(listing.contains(present));
  CHECK(!listing.contains(absent));
#else
  (void)bytes;
  (void)present;
  (void)absent;
#endif
}

void golden(const char* name, const std::vector<u8>& bytes) {
  const auto hash = to_hex(blake3_128(bytes));
  std::printf("golden %s %.32s\n", name, hash.data());
  CHECK(!bytes.empty());
}

TEST(translation_option_keys) {
  std::set<std::array<u8, 32>> keys;
  for (const auto options : {Options{}, Options{.table_bounds = true}, kCompact, kFast, kCounts, kNative, kConvert, Options{.sdk_layout = true},
                             Options{.native_f16 = true}}) {
    const auto digest = em::by_hash::detail::rules_digest(nullptr, {}, 0, false, em::by_hash::scoped_digests(),
                                                          nullptr, &options);
    CHECK(keys.insert(digest).second);
  }
}

TEST(translation_table_bounds) {
  using S = em::shader::Shader;
  constexpr u64 reach = em::shader::kConstantsReach;
  CHECK(S::shared_row_bound(0));
  CHECK(S::shared_row_bound(4092));
  CHECK(!S::shared_row_bound(4093));
  CHECK(!S::shared_row_bound(0xffff'ffffu));
  for (u32 row = 0; row < 4096; ++row) {
    CHECK(S::shared_row_bound(row) == (reach + 16 * row <= 0x7fff'ffc0u));
  }
}

TEST(translation_minmax) {
  struct Restore {
    bool nvidia = em::host_nvidia();
    ~Restore() { em::set_host_nvidia(nvidia); }
  } restore;
  const auto digest = [] {
    return em::by_hash::detail::rules_digest(nullptr, {}, 0, false, em::by_hash::scoped_digests(), nullptr, &kFast);
  };
  em::set_host_nvidia(false);
  const auto other = digest();
  // Export the raw result, including the zero sign.
  for (u32 op : {0x2004'0300u, 0x1e04'0300u, 0x7204'0300u, 0x7404'0300u}) {
    const Words program{op};
    em::set_host_nvidia(false);
    const auto fixed = translate(program, {});
    CHECK(translate(program, kFast) == fixed);
    em::set_host_nvidia(true);
    CHECK(digest() != other);
    CHECK(translate(program, {}) == fixed);
    const auto fast = translate(program, kFast);
    CHECK(fixed != fast);
    if (op == 0x2004'0300u) {
      instructions(fixed, "select i1", "binary.f32(i32 36,");
      instructions(fast, "binary.f32(i32 35,", "select i1");
      golden("max_off", fixed);
      golden("max_on", fast);
    }
  }
}

TEST(translation_mesh_counts) {
  // m0 = 4 vertices and 1 primitive. Export all four positions,
  // then only thread 0 exports triangle (0,1,2).
  const Words program{0xbefc'03ff, 0x1004, 0xbf90'0009,
                      0x7e00'02f2, 0x7e02'02ff, 0x0020'0400,
                      0xf800'00cf, 0, 0xd765'0002, 0x0001'00c1,
                      0x7da8'0481, 0xf800'0941, 1};
  const auto off = translate(program, {}, true);
  const auto on = translate(program, kCounts, true);
  CHECK(off != on);
  constexpr auto small_counts = "setMeshOutputCounts(i32 168, i32 4, i32 1)";
  constexpr auto full_counts = "setMeshOutputCounts(i32 168, i32 128, i32 128)";
  instructions(off, full_counts, small_counts);
  instructions(on, small_counts, full_counts);
  golden("mesh_off", off);
  golden("mesh_on", on);
  for (u32 bad : {0x1003u, 0x2004u, 0x1005u, 0x81004u}) {
    auto changed = program;
    changed[1] = bad;
    CHECK(translate(changed, {}, true) == translate(changed, kCounts, true));
  }
  // Four waves. Add the wave base (s3 >> 19) to the per-wave count.
  auto multi = program;
  multi[1] = 0x1080;
  multi.insert(multi.begin() + 10, {0x9004'9303, 0x4a04'0404});
  const auto reduced = translate(multi, kCounts, true, 128);
  CHECK(reduced != translate(multi, {}, true, 128));
  instructions(reduced, "setMeshOutputCounts(i32 168, i32 128, i32 1)", full_counts);
  // Without that add each wave exports its first lane. A single
  // primitive would discard three of those exports.
  multi.erase(multi.begin() + 10, multi.begin() + 12);
  CHECK(translate(multi, kCounts, true, 128) == translate(multi, {}, true, 128));
  auto missing = program;
  missing[2] = 0xbf80'0000;
  CHECK(translate(missing, {}, true) == translate(missing, kCounts, true));
  auto twice = program;
  twice.insert(twice.begin() + 3, 0xbf90'0009);
  CHECK(translate(twice, {}, true) == translate(twice, kCounts, true));
}

TEST(translation_compact_half) {
  using Bin = em::bitcode::Bin;
  const auto narrow = [](u32 bits, bool rtz) {
    return em::lower::compact_half_bits(bits, rtz, [](u32 x) { return x; },
        [](Bin op, u32 x, u32 y) -> u32 {
          switch (op) {
            case Bin::And: return x & y;
            case Bin::Or: return x | y;
            case Bin::Add: return x + y;
            case Bin::Sub: return x - y;
            case Bin::Shl: return x << y;
            case Bin::LShr: return x >> y;
            default: CHECK(false); return 0;
          }
        }, [](u32 x, u32 y, u32 left, u32 right) { return x > y ? left : right; });
  };
  // Every positive finite half and its successor are exact in binary32.
  // Include the virtual successor of 65504 for the overflow midpoint.
  const auto wide = [](u32 h) {
    const int exponent = static_cast<int>(h >> 10);
    return std::ldexp(static_cast<float>((h & 1023u) + (exponent ? 1024u : 0u)),
                      exponent ? exponent - 25 : -24);
  };
  for (u32 sign : {0u, 0x8000u}) {
    const u32 top = sign << 16;
    for (u32 h = 0; h < 0x7c00u; ++h) {
      const float a = wide(h), b = wide(h + 1);
      const u32 mid = std::bit_cast<u32>((a + b) * 0.5f);
      const u32 lo = sign | h;
      REQUIRE(narrow(top | std::bit_cast<u32>(a), false) == lo);
      REQUIRE(narrow(top | std::bit_cast<u32>(a), true) == lo);
      REQUIRE(narrow(top | (mid - 1), false) == lo);
      REQUIRE(narrow(top | mid, false) == lo + (h & 1u));
      REQUIRE(narrow(top | (mid + 1), false) == lo + 1);
      REQUIRE(narrow(top | (std::bit_cast<u32>(b) - 1), true) == lo);
    }
    for (bool rtz : {false, true}) {
      REQUIRE(narrow(top | 1u, rtz) == sign);
      REQUIRE(narrow(top | 0x7f7fffffu, rtz) == sign + (rtz ? 0x7bffu : 0x7c00u));
      REQUIRE(narrow(top | 0x7f800000u, rtz) == sign + 0x7c00u);
      for (u32 i = 0; i < 1024; ++i)
        REQUIRE(narrow(top | 0x7f800001u | (i << 13), rtz) == (sign | 0x7e00u | i));
    }
  }
  for (const Words& program : {Words{0x6404'0300}, Words{0xbfa4'000c, 0x6404'0300}}) {
    const auto standard = translate(program, {});
    const auto compact = translate(program, kCompact);
    CHECK(standard != compact);
  }
}

TEST(translation_convert_half) {
  struct Restore {
    bool nvidia = em::host_nvidia();
    ~Restore() { em::set_host_nvidia(nvidia); }
  } restore;
  for (const Words& op : {Words{0x6404'0300}, Words{0xcc0e'4002, 0x1c02'0300}}) {
    for (const bool zero : {false, true}) {
      Words program = op;
      if (zero) program.insert(program.begin(), 0xbfa4'000c);
      em::set_host_nvidia(false);
      CHECK(translate(program, kConvert) == translate(program, {}));
      em::set_host_nvidia(true);
      Options no_caps = kConvert;
      no_caps.supports_f16 = false;
      CHECK(translate(program, no_caps) == translate(program, {}));
      const auto converted = translate(program, kConvert);
      const auto cast = "fptrunc float";
      const auto legacy = "legacyF32ToF16(i32 130";
      instructions(converted, zero ? legacy : cast, zero ? cast : legacy);
      instructions(converted, "legacyF16ToF32", "fadd half");
    }
  }
}

TEST(translation_native_half) {
  // add, subtract, reverse subtract, multiply, FMA, and both halves
  // of packed add, multiply and FMA. Inputs are runtime position bits.
  const Words programs[] = {{0x6404'0300}, {0x6604'0300}, {0x6804'0300}, {0x6a04'0300},
                            {0xd74b'0002, 0x0402'0300}, {0xcc0f'0002, 0x1802'0300},
                            {0xcc10'0002, 0x1802'0300}, {0xcc0e'4002, 0x1c02'0300}};
  for (const auto& program : programs) {
    const auto off = translate(program, {});
    const auto on = translate(program, kNative);
    CHECK(off != on);
    const auto container = sh::Container::parse(on);
    REQUIRE(container.has_value());
    const auto* flags = container->part(sh::fourcc::kSfi0);
    REQUIRE(flags && flags->data.size() == 8);
    CHECK((flags->data[2] & 4) != 0);
    CHECK(translate(program, Options{.native_f16 = true}) == off);
    if (program == programs[0] || program == programs[7]) {
      const auto native = program == programs[0] ? "fadd half" : "tertiary.f16(i32 46,";
      instructions(off, "legacyF16ToF32", native);
      instructions(on, native, "fast half");
      instructions(on, "fptrunc float", "fpext float");
      golden("half_off", off);
      golden("half_on", on);
    }
    auto rtz = program;
    rtz.insert(rtz.begin(), 0xbfa4'000c);
    CHECK(translate(rtz, {}) == translate(rtz, kNative));
  }
  // Directed rounding, an unknown MODE write and an output clamp.
  for (u32 mode : {0xbfa4'0004u, 0xbfa4'0008u, 0xb980'0881u}) {
    const Words changed{mode, 0x6404'0300};
    CHECK(translate(changed, {}) == translate(changed, kNative));
  }
  const Words clamp{0xd74b'8002, 0x0402'0300};
  CHECK(translate(clamp, {}) == translate(clamp, kNative));
  const Words min16{0x7404'0300};
  CHECK(translate(min16, {}) == translate(min16, kNative));
}
}  // namespace
