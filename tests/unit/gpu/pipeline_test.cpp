// Pipelines: the state text the keys are made of (the Rust's, byte for byte),
// the objects through the device's table, the created lists and blobs on
// disk, the shader cache in front of a stand-in translator, and the workers
// making host pipelines from tiny DXIL through the host's d3d12.dll.
#include <windows.h>

#include <d3d12.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "check.h"
#include "larp/core/hash.h"
#include "larp/gpu/mesh_pair.h"
#include "larp/gpu/device.h"
#include "larp/gpu/pipeline_parts.h"
#include "larp/gpu/pipeline_state.h"
#include "larp/gpu/shader_cache.h"
#include "larp/shader/emit/emit.h"

using namespace larp;
namespace ob = larp::gpu::object;
namespace pl = larp::gpu::pipeline;
namespace sc = larp::gpu::shader_cache;

namespace {
#include "pipeline_golden.inc"
#include "pipeline_tiny_dxil.inc"

template <class F>
F at(ob::This o, usize slot) {
  return reinterpret_cast<F>(o->table()[slot]);
}
u32 let_go(ob::This o) { return at<u32 (*)(ob::This)>(o, 2)(o); }

// A stream subobject as D3D12 lays it out.
template <class T>
struct alignas(8) Sub {
  u32 type;
  T value;
};

// A console shader container with no program: it parses, and names nothing
// the translator's stand-in needs. `salt` makes each one's hash its own.
std::vector<u8> container(u32 salt) {
  std::vector<u8> c(0x24, 0);
  std::memcpy(c.data(), "DXBC", 4);
  c[0x14] = 1;
  const u32 total = static_cast<u32>(c.size());
  std::memcpy(c.data() + 0x18, &total, 4);
  std::memcpy(c.data() + 0x20, &salt, 4);
  return c;
}

// The stand-in translator: the tiny DXIL of the stage the container's salt names.
std::atomic<u32> g_translations{0};
sc::Translation translate(std::span<const u8> c) {
  g_translations.fetch_add(1);
  u32 salt = 0;
  if (c.size() >= 0x24) std::memcpy(&salt, c.data() + 0x20, 4);
  gpu::HostShader h;
  switch (salt >> 24) {
    case 1:
      h.stage = shader::HwStage::Vs;
      h.dxil.assign(std::begin(kTinyVs), std::end(kTinyVs));
      break;
    case 2:
      h.stage = shader::HwStage::Ps;
      h.dxil.assign(std::begin(kTinyPs), std::end(kTinyPs));
      break;
    case 3: return std::unexpected(std::string("no such program"));
    default:
      h.stage = shader::HwStage::Cs;
      h.dxil.assign(std::begin(kTinyCs), std::end(kTinyCs));
      break;
  }
  return h;
}

ID3D12Device* g_host = nullptr;
bool host_device() {
  if (g_host != nullptr) return true;
  const HMODULE module = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) return false;
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(module, "D3D12CreateDevice")));
  if (create == nullptr) return false;
  return SUCCEEDED(create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_host))) &&
         g_host != nullptr;
}

// Under the temporary folder: a cache inside a source tree is refused (rule #1), and a build folder may be
// inside the checkout.
Path cache_dir() { return check::temp_dir() / "larp-unit-pipeline-test-cache"; }

// What the tests below share is the process's: the translator's hooks, the pipelines' folder (the first one
// named wins), the lists and blobs in it, the device as the parent of its objects. Each test that needs one
// sets it up itself with these, so it passes alone and wherever it comes in a run.

// The stand-in translator with an identity, as the shader cache's test leaves it.
std::atomic<bool> g_wave32{false};
sc::TranslatorHooks whole_translator() {
  sc::TranslatorHooks hooks;
  hooks.translate = translate;
  hooks.translate_quad_masked = translate;
  hooks.build = [](std::array<u8, 32>* out) {
    out->fill(0x11);
    return true;
  };
  hooks.rules_for = [](std::span<const u8>) { return std::array<u8, 32>{}; };
  hooks.host_uses_wave32 = [] { return g_wave32.load(); };
  return hooks;
}

// The pipelines' folder is this file's, with no list or blob of an earlier test or an earlier run in it
// (the shader cache's own folder beside them stays).
void fresh_pipeline_cache() {
  pl::blobs::detail::reset();
  pl::created::detail::reset();
  std::error_code ec;
  std::vector<Path> old;
  for (const auto& entry : std::filesystem::directory_iterator(cache_dir(), ec))
    if (entry.path().filename() != "shaders") old.push_back(entry.path());
  for (const Path& path : old) std::filesystem::remove_all(path, ec);
  pl::use_pipeline_cache(cache_dir());
}

// Waits until `done` holds, up to `ms`.
template <class F>
bool until(F&& done, u32 ms = 20'000) {
  for (u32 waited = 0; waited < ms; waited += 10) {
    if (done()) return true;
    Sleep(10);
  }
  return done();
}

void set_state(pl::GraphicsState& g) {
  g.blend.AlphaToCoverageEnable = 1;
  g.blend.IndependentBlendEnable = 7;
  g.blend.RenderTarget[1] = {1,
                             0,
                             static_cast<D3D12_BLEND>(5),
                             static_cast<D3D12_BLEND>(6),
                             static_cast<D3D12_BLEND_OP>(3),
                             static_cast<D3D12_BLEND>(-1),
                             static_cast<D3D12_BLEND>(17),
                             static_cast<D3D12_BLEND_OP>(5),
                             static_cast<D3D12_LOGIC_OP>(15),
                             0x87};
  g.sample_mask = 0xf0;
  g.rasterizer = {static_cast<D3D12_FILL_MODE>(2), static_cast<D3D12_CULL_MODE>(1), 1, -100, 1.5e-7f, -2.25f, 0, 1, 1, 4,
                  static_cast<D3D12_CONSERVATIVE_RASTERIZATION_MODE>(1)};
  g.depth = {0,
             static_cast<D3D12_DEPTH_WRITE_MASK>(0),
             static_cast<D3D12_COMPARISON_FUNC>(7),
             1,
             0x0f,
             0xf0,
             {static_cast<D3D12_STENCIL_OP>(2), static_cast<D3D12_STENCIL_OP>(3), static_cast<D3D12_STENCIL_OP>(4),
              static_cast<D3D12_COMPARISON_FUNC>(5)},
             {static_cast<D3D12_STENCIL_OP>(6), static_cast<D3D12_STENCIL_OP>(7), static_cast<D3D12_STENCIL_OP>(8),
              static_cast<D3D12_COMPARISON_FUNC>(1)}};
  g.depth_bounds = true;
  for (const std::string_view name : {std::string_view("POSITION"), std::string_view("TEX\"C\\O'O\tRD\x01\xff")}) {
    auto text = std::make_unique<char[]>(name.size() + 1);
    std::memcpy(text.get(), name.data(), name.size());
    g.names.push_back(std::move(text));
  }
  g.inputs = {{g.names[0].get(), 0, static_cast<DXGI_FORMAT>(6), 0, 0, static_cast<D3D12_INPUT_CLASSIFICATION>(0), 0},
              {g.names[1].get(), 3, static_cast<DXGI_FORMAT>(16), 2, 0xffffffff,
               static_cast<D3D12_INPUT_CLASSIFICATION>(1), 2}};
  g.strip_cut = static_cast<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>(2);
  g.topology = static_cast<D3D12_PRIMITIVE_TOPOLOGY_TYPE>(19);
  g.targets = {};
  g.targets.RTFormats[0] = static_cast<DXGI_FORMAT>(28);
  g.targets.RTFormats[1] = static_cast<DXGI_FORMAT>(10);
  g.targets.RTFormats[2] = static_cast<DXGI_FORMAT>(62);
  g.targets.NumRenderTargets = 3;
  g.depth_format = static_cast<DXGI_FORMAT>(40);
  g.samples = {4, 1};
}

// A graphics stream of the tiny vertex and pixel programs' containers.
struct GraphicsStream {
  Sub<pl::Bytecode> vs;
  Sub<pl::Bytecode> ps;
  Sub<u32> mask;
  Sub<D3D12_DEPTH_STENCIL_DESC> depth;
  Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE> topology;
  Sub<D3D12_RT_FORMAT_ARRAY> targets;
  Sub<DXGI_SAMPLE_DESC> samples;
};
GraphicsStream graphics_stream(const std::vector<u8>& vs, const std::vector<u8>& ps, u32 mask) {
  GraphicsStream s{};
  s.vs = {1, {vs.data(), vs.size()}};
  s.ps = {2, {ps.data(), ps.size()}};
  s.mask = {9, mask};
  // No depth or stencil test (there is no depth target).
  s.depth.type = 11;
  s.depth.value.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
  s.depth.value.FrontFace = {D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP,
                             D3D12_COMPARISON_FUNC_ALWAYS};
  s.depth.value.BackFace = s.depth.value.FrontFace;
  s.topology = {14, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE};
  s.targets.type = 15;
  s.targets.value.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
  s.targets.value.NumRenderTargets = 1;
  s.samples = {17, {1, 0}};
  return s;
}
}  // namespace

TEST(gpu_pipeline_state_text_is_the_rust_debug_text) {
  const pl::GraphicsState plain;
  CHECK(plain.describe() == kStateDefault);
  pl::GraphicsState g;
  set_state(g);
  CHECK(g.describe() == kStateSet);
  for (const auto& [bits, text] : kFloats) {
    f32 v;
    std::memcpy(&v, &bits, 4);
    CHECK(pl::detail::debug_f32(v) == text);
  }
  // 200,000 floats of every exponent: an FNV-1a of their texts.
  u32 x = 0x1234'5678;
  u64 h = 0xcbf2'9ce4'8422'2325;
  for (int i = 0; i < 200'000; ++i) {
    x = x * 1664525u + 1013904223u;
    const u32 bits = x ^ x >> 15;
    f32 v;
    std::memcpy(&v, &bits, 4);
    for (const char c : pl::detail::debug_f32(v) + ";") h = (h ^ static_cast<u8>(c)) * 0x0100'0000'01b3;
  }
  CHECK(h == kFloatsFnv);
  CHECK(g.slots() == 0b101);
  const auto inputs = g.elements();
  REQUIRE(inputs.size() == 2);
  CHECK(inputs[1].slot == 2 && inputs[1].per_instance && !inputs[0].per_instance);
  CHECK(g.depth1().DepthBoundsTestEnable != 0 && g.depth1().StencilWriteMask == 0xf0);
}

TEST(gpu_pipeline_keys_names_and_headers) {
  const std::vector<std::pair<std::string_view, std::string_view>> shaders = {{"vertex", "0123"}, {"pixel", "4567"}};
  const pl::GraphicsState g;
  Blake3 h;
  for (const std::string_view part : {std::string_view("vertex"), std::string_view("0123"), std::string_view("pixel"),
                                      std::string_view("4567"), std::string_view(kStateDefault)})
    h.update({reinterpret_cast<const u8*>(part.data()), part.size()});
  const auto full = h.finish256();
  const std::string key = pl::make::key_of(shaders, &g);
  CHECK(key == pl::detail::hex(std::span<const u8>(full).first(16)) && key.size() == 32);
  CHECK(pl::make::key_of(shaders, nullptr) != key);
  const std::string quad = pl::make::quad_key(key);
  CHECK(quad.size() == 32 && quad != key);
  // A blob's name: each part behind its length, so no two sets of parts run together.
  const std::array<u8, 3> root = {1, 2, 3};
  const std::array<u8, 2> code = {4, 5};
  const std::array<std::span<const u8>, 1> one = {std::span<const u8>(code)};
  const std::array<std::span<const u8>, 2> two = {std::span<const u8>(code).first(1), std::span<const u8>(code).last(1)};
  const std::string name = pl::blobs::name("compute", root, one, "");
  CHECK(name.size() == 32 && name != pl::blobs::name("compute", root, two, ""));
  CHECK(name != pl::blobs::name("graphics", root, one, "") && name != pl::blobs::name("compute", root, one, "x"));
  const auto head = pl::blobs::header(code);
  CHECK(std::memcmp(head.data(), "VICBLOB1", 8) == 0 && head[8] == 2 && head[9] == 0);
  CHECK(std::memcmp(head.data() + 16, blake3_256(code).data(), 16) == 0);
  const auto panel = pl::make::progress_panel(25, 100, false);
  CHECK(panel.count == "25 / 100" && panel.count_column == 32 && panel.filled == 0x3fff);
  CHECK(panel.title == "Compiling pipelines" && panel.title_key == "overlay.compiling_pipelines");
  const auto loading = pl::make::progress_panel(0, 0, true);
  CHECK(loading.filled == 0xffff && loading.title == "Loading cached pipelines" &&
        loading.title_key == "overlay.loading_pipelines");
  CHECK(pl::subobject(6)->stage == "compute" && pl::subobject(6)->size == 24 && !pl::subobject(99));
  const auto skip = pl::detail::parse_skip_hashes("0123456789abcdef, 0123456789ABCDEF,,ef ");
  CHECK(skip.size() == 2 && skip[1] == "0123456789abcdef");
}

TEST(gpu_pipeline_queue_takes_the_asked_for_first) {
  using namespace pl::make;
  const auto a = std::make_shared<Pending>(pl::Shaders{pl::shader("compute", container(0x100))}, nullptr);
  const auto b = std::make_shared<Pending>(pl::Shaders{pl::shader("compute", container(0x101))}, nullptr);
  const auto c = std::make_shared<Pending>(pl::Shaders{pl::shader("compute", container(0x102))}, nullptr);
  CHECK(a->computes() && a->lasting() && a->key() != b->key());
  detail::Queue q;
  CHECK(q.push(a, kQueued) == std::optional(true));
  CHECK(q.push(a, kQueued) == std::nullopt);
  CHECK(q.push(b, kQueued) == std::optional(true));
  CHECK(q.push(c, kRequested) == std::optional(true));
  // Asked for while queued: not new to the queue, and ahead of it.
  CHECK(q.push(b, kRequested) == std::optional(false));
  CHECK(q.pop(0) == c && c->queue_state.load() == kMaking);
  CHECK(q.pop(0) == b);
  // b's first entry is passed over; one claimed meanwhile too.
  a->queue_state.store(kMaking);
  CHECK(q.pop(0) == nullptr);
  const auto quad = Pending::quad_of(a);
  CHECK(quad->key() == quad_key(a->key()) && quad->base == a);
  CHECK(shared(a) == a && shared(std::make_shared<Pending>(a->shaders, nullptr)) == a);
  detail::forget_shared();
}

TEST(gpu_table_cbv_plan_and_root_budget) {
  pl::Translated t;
  t.host.table_cbvs.push_back({3, 8, 64, 0});
  t.host.user_data.push_back({55, 3, static_cast<shader::RootType>(shader::resource::kUserTableBias), 8});
  const auto plan = pl::Plan::of(t);
  CHECK(plan.lists && plan.tables.size() == 1 && plan.tables.front().slot == 3);
  t.host.root_cbvs = {1, 2};
  t.host.root_srvs = {gpu::kSlotTables};
  t.host.root_uavs = {3};
  CHECK(pl::root_dwords(t.host, nullptr) == 64);
  t.host.table_cbvs.push_back({4, 0, 8, 0});
  CHECK(pl::root_dwords(t.host, nullptr) == 66);
  t.host.user_data.front().index = 56;
  CHECK(pl::root_dwords(t.host, nullptr) == 70);
}

TEST(gpu_shader_cache_entries_round_trip) {
  gpu::HostShader s;
  s.stage = shader::HwStage::Ps;
  s.dxil = {1, 2, 3, 4, 5};
  s.user_data.push_back({7, 3, static_cast<shader::RootType>(3), 9});
  s.user_data.push_back({8, 4, static_cast<shader::RootType>(9), 10});
  s.samplers.push_back({1, 2, 3, 4});
  shader::emit::StaticSampler t{};
  t.filter = 0x15;
  t.address[1] = 3;
  t.mip_lod_bias = -0.5f;
  t.max_lod = 1000.0f;
  s.static_samplers.push_back(t);
  s.root_cbvs = {1, 2};
  s.root_srvs = {252};
  s.root_uavs = {253, 9};
  s.half_views.emplace_back(u8{5}, 77u);
  s.half_accesses = 3;
  s.constant_reads.push_back({2, 4, 6, 8});
  s.table_cbvs.push_back({2, 4, 6, 8});
  s.slot_views.emplace_back(u8{6}, 99u);
  const std::vector<u8> bytes = sc::detail::encode(s);
  CHECK(std::memcmp(bytes.data(), "VSH1", 4) == 0 && bytes[4] == 5);
  const auto back = sc::detail::decode(bytes);
  REQUIRE(back.has_value());
  CHECK(sc::detail::encode(*back) == bytes);
  CHECK(back->table_cbvs == s.table_cbvs);
  CHECK(back->stage == s.stage && back->dxil == s.dxil && back->user_data.size() == 2);
  CHECK(static_cast<u32>(back->user_data[0].root) == 3 && static_cast<u32>(back->user_data[1].root) == 9);
  CHECK(back->static_samplers[0].mip_lod_bias == -0.5f && back->root_uavs == s.root_uavs);
  // Not a whole entry, more than one, another's: none.
  CHECK(!sc::detail::decode(std::span<const u8>(bytes).first(bytes.size() - 1)));
  auto more = bytes;
  more.push_back(0);
  CHECK(!sc::detail::decode(more));
  more = bytes;
  more[0] = 'X';
  CHECK(!sc::detail::decode(more));
}

TEST(gpu_shader_cache_is_in_front_of_the_translator) {
  std::error_code ec;
  std::filesystem::remove_all(cache_dir(), ec);
  sc::TranslatorHooks hooks;
  hooks.translate = translate;
  hooks.translate_quad_masked = translate;
  sc::set_translator_hooks(hooks);
  // No folder: the translator each time.
  const auto c = container(0x200);
  g_translations = 0;
  CHECK(sc::host_shader(c).has_value() && sc::host_shader(c).has_value() && g_translations == 2);
  sc::use_shader_cache(cache_dir() / "shaders");
  // A translator that does not say what it is: nothing cached.
  CHECK(sc::host_shader(c).has_value() && g_translations == 3);
  hooks = whole_translator();
  sc::set_translator_hooks(hooks);
  const auto before = sc::counts();
  const auto first = sc::host_shader(c);
  const auto second = sc::host_shader(c);
  REQUIRE(first.has_value() && second.has_value());
  CHECK(g_translations == 4 && second->dxil == first->dxil && second->stage == shader::HwStage::Cs);
  CHECK(sc::counts().first == before.first + 1 && sc::counts().second == before.second + 1);
  // The quad mask variant and another wave mode have entries of their own.
  CHECK(sc::host_shader_quad_masked(c).has_value() && g_translations == 5);
  g_wave32 = true;
  CHECK(sc::host_shader(c).has_value() && g_translations == 6);
  g_wave32 = false;
  CHECK(sc::host_shader(c).has_value() && g_translations == 6);
  // One that does not translate: the translator's words, and nothing kept.
  const auto bad = sc::host_shader(container(0x0300'0000));
  REQUIRE(!bad.has_value());
  CHECK(bad.error() == "converter shader.dxil v" + std::to_string(sc::kVersion) + ": no such program");
  CHECK(!sc::host_shader(container(0x0300'0000)).has_value() && g_translations == 8);
}

TEST(gpu_pipeline_created_lists_on_disk) {
  fresh_pipeline_cache();
  const auto vs = container(0x0100'0001), ps = container(0x0200'0001);
  const pl::Shaders shaders = {pl::shader("vertex", vs), pl::shader("pixel", ps)};
  auto stream = graphics_stream(vs, ps, 0x5a);
  pl::GraphicsState g;
  pl::created::Record record(true);
  for (const auto& s : shaders) record.shader(*s);
  const auto* const bytes = reinterpret_cast<const u8*>(&stream);
  for (const usize offset : {offsetof(GraphicsStream, mask), offsetof(GraphicsStream, depth),
                             offsetof(GraphicsStream, topology), offsetof(GraphicsStream, targets),
                             offsetof(GraphicsStream, samples)}) {
    u32 kind;
    std::memcpy(&kind, bytes + offset, 4);
    REQUIRE(g.read(kind, bytes + offset));
    record.subobject(kind, bytes + offset, pl::subobject(kind)->size);
  }
  CHECK(g.sample_mask == 0x5a && g.targets.NumRenderTargets == 1 && g.samples.Count == 1);
  const std::vector<std::pair<std::string_view, std::string_view>> named = {{"vertex", shaders[0]->hash},
                                                                            {"pixel", shaders[1]->hash}};
  const std::string key = pl::make::key_of(named, &g);
  pl::created::note(key, record, shaders);
  pl::created::note(key, record, shaders);
  pl::created::note_quad(key);
  CHECK(pl::created::waiting());
  const auto saved = pl::created::save();
  REQUIRE(saved.has_value() && saved->has_value());
  CHECK((*saved)->count == 1 && (*saved)->listed >= 1 && !pl::created::waiting());
  // As the next start reads them.
  const MappedFile file = *MappedFile::open_read(cache_dir() / pl::created::kFile);
  const auto whole = file.bytes();
  CHECK(std::memcmp(whole.data(), "VICPSOS1", 8) == 0);
  const auto list = pl::created::detail::parse(whole).first;
  REQUIRE(list.size() == 1);
  CHECK(list[0].key() == key && list[0].shaders.size() == 2 && list[0].shaders[1].first == "pixel");
  CHECK(list[0].shaders[0].second == *pl::detail::hex_u64(shaders[0]->hash));
  const auto read = list[0].graphics();
  REQUIRE(read != nullptr);
  CHECK(read->describe() == g.describe());
  {
    const MappedFile stored = *MappedFile::open_read(cache_dir() / pl::created::kShadersFile);
    const auto containers = pl::created::detail::parse_shaders(stored.bytes());
    CHECK(containers.second == stored.bytes().size());
    CHECK(containers.first.size() == 2 && containers.first.at(shaders[0]->hash) == vs);
  }
  CHECK(pl::created::quads().contains(key));
  // A file cut short keeps its whole records.
  CHECK(pl::created::detail::parse(whole.first(whole.size() - 3)).first.empty());
  // What the listed thread reads of the files: each listed pipeline handed
  // over with the containers the live creations share, and an index the first
  // save takes in place of reading the files again, while they hold the same bytes.
  std::vector<std::shared_ptr<pl::make::Pending>> handed;
  auto listed = pl::created::read_listed(cache_dir(), [&](std::shared_ptr<pl::make::Pending> p) {
    handed.push_back(p);
    return p;
  });
  REQUIRE(listed.has_value() && handed.size() == 1);
  CHECK(listed->without_shader == 0 && handed[0]->key() == key && handed[0]->shaders == shaders);
  CHECK(handed[0]->graphics != nullptr && handed[0]->graphics->describe() == g.describe());
  const auto catalog = pl::created::detail::make_catalog();
  CHECK(pl::created::detail::seed_into(*catalog, cache_dir(), std::move(*listed)));
  CHECK(pl::created::detail::seeded(*catalog));
  // A seeded index knows the listed key: nothing is written for it again.
  pl::created::detail::note_in(*catalog, key, record, shaders);
  const pl::created::detail::AppendShaders no_append = [](const Path&, u64, std::span<const std::shared_ptr<pl::Shader>>)
      -> std::expected<u64, std::string> { return std::unexpected(std::string("the shader store was opened")); };
  const auto again = pl::created::detail::save_in(*catalog, cache_dir(), &no_append);
  REQUIRE(again.has_value() && again->has_value());
  CHECK(**again == (pl::created::Saved{0, 1}) && !pl::created::detail::seeded(*catalog));
  // A draw's ask is kept for the next start.
  pl::created::note_drawn(key);
  pl::created::note_drawn(key);
  const auto drawn_saved = pl::created::save();
  REQUIRE(drawn_saved.has_value() && drawn_saved->has_value());
  CHECK(pl::created::drawn() == std::unordered_set<std::string>{key});
  std::error_code ec;
  std::filesystem::remove(cache_dir() / pl::created::kDrawnFile, ec);
  pl::created::detail::reset();
}

TEST(gpu_pipeline_objects_through_the_device) {
  // The device answers for its objects' parent (other tests take the object hooks away again).
  gpu::device::install();
  const ob::This dev = gpu::device::device();
  using Compute = ob::Hresult (*)(ob::This, const pl::ComputeHead*, const ob::Iid*, ob::This*);
  using ComputeX = ob::Hresult (*)(ob::This, const pl::ComputeHead*, u32, const u8*, const ob::Iid*, ob::This*);
  using Stream = ob::Hresult (*)(ob::This, const pl::StreamDesc*, const ob::Iid*, ob::This*);
  using Graphics = ob::Hresult (*)(ob::This, const pl::GraphicsHead*, const ob::Iid*, ob::This*);
  const u64 alive = pl::detail::alive();
  // A program that does not translate: its pipeline is made as none.
  const auto c = container(0x0300'0002);
  const pl::ComputeHead head{nullptr, {c.data(), c.size()}};
  ob::This a = nullptr, b = nullptr, s = nullptr, g = nullptr;
  REQUIRE(at<Compute>(dev, 11)(dev, &head, &pl::kPipelineIids[0], &a) == 0 && a != nullptr);
  REQUIRE(at<ComputeX>(dev, 62)(dev, &head, 0, nullptr, &pl::kPipelineIids[1], &b) == 0 && b != nullptr);
  CHECK(at<Compute>(dev, 11)(dev, nullptr, &pl::kPipelineIids[0], &a) == ob::kInvalidArg);
  CHECK(pl::detail::alive() == alive + 2 && a != b);
  const auto shaders = pl::shaders_of(a);
  REQUIRE(shaders.size() == 1);
  CHECK(shaders[0]->stage == "compute" && shaders[0] == pl::shaders_of(b)[0] && shaders[0]->container().size() == c.size());
  CHECK(!pl::is_builder(a) && !pl::is_skipped(a));
  CHECK(pl::host_pipeline(a) == nullptr && pl::quad_pipeline(a) == nullptr);
  CHECK(shaders[0]->translation_failed());
  pl::bound(a);
  // A stream with a compute stage, and a plain graphics description.
  Sub<pl::Bytecode> cs{6, {c.data(), c.size()}};
  const pl::StreamDesc desc{sizeof cs, reinterpret_cast<const u8*>(&cs)};
  REQUIRE(at<Stream>(dev, 86)(dev, &desc, &pl::kPipelineIids[0], &s) == 0 && s != nullptr);
  CHECK(pl::shaders_of(s).size() == 1 && pl::shaders_of(s)[0] == shaders[0]);
  const auto v = container(0x0300'0003);
  pl::GraphicsHead graphics{};
  graphics.stages[0] = {v.data(), v.size()};
  REQUIRE(at<Graphics>(dev, 10)(dev, &graphics, &pl::kPipelineIids[0], &g) == 0 && g != nullptr);
  CHECK(pl::shaders_of(g).size() == 1 && pl::shaders_of(g)[0]->stage == "vertex");
  // The device is the parent; the last release frees.
  ob::This parent = nullptr;
  CHECK(at<ob::Hresult (*)(ob::This, const ob::Iid*, ob::This*)>(a, 7)(a, &gpu::device::kIid, &parent) == 0);
  CHECK(parent == dev);
  CHECK(at<u32 (*)(ob::This)>(a, 1)(a) == 2 && let_go(a) == 1 && let_go(a) == 0);
  CHECK(let_go(b) == 0 && let_go(s) == 0 && let_go(g) == 0);
  CHECK(pl::detail::alive() == alive);
  const auto counts = pl::make::detail::counts();
  CHECK(counts.created_compute >= 3 && counts.created_graphics >= 1 && counts.workers >= 2);
}

TEST(gpu_pipeline_host_pipelines_by_the_workers) {
  if (!host_device()) {
    std::printf("  (no host D3D12 device: host pipelines not tested)\n");
    return;
  }
  // The host gives one device per adapter to the whole process: what other tests keep of it is counted in.
  g_host->AddRef();
  const ULONG held_by_others = g_host->Release() - 1;
  gpu::device::install();
  sc::set_translator_hooks(whole_translator());
  fresh_pipeline_cache();
  // The native blobs' folder is the adapter's, the driver's and the capture mode's.
  pl::blobs::WindowsIdentity identity;
  identity.adapter.fill(0xa1);
  identity.driver = 7;
  pl::blobs::set_windows_identity(identity);
  std::string adapter_hex;
  for (int i = 0; i < 32; ++i) adapter_hex += "a1";
  CHECK(pl::blobs::entries_dir() ==
        std::optional<Path>(cache_dir() / ("blobs-windows-v1-" + adapter_hex + "-0000000000000007-plain")));
  pl::PipelineHooks hooks;
  hooks.host_device = [] { return g_host; };
  static std::atomic<u32> shown{0};
  hooks.overlay_show_at_top = [](const pl::ProgressPanel&) { shown.fetch_add(1); };
  pl::set_pipeline_hooks(hooks);
  pl::make::detail::set_hold_empty_ms(200);
  const ob::This dev = gpu::device::device();
  using Compute = ob::Hresult (*)(ob::This, const pl::ComputeHead*, const ob::Iid*, ob::This*);
  using Stream = ob::Hresult (*)(ob::This, const pl::StreamDesc*, const ob::Iid*, ob::This*);
  const auto before = pl::make::detail::counts();
  const u64 made = pl::blobs::made(), loaded = pl::blobs::loaded();

  // A compute pipeline is made by a worker and kept.
  const auto c = container(0x300);
  const pl::ComputeHead head{nullptr, {c.data(), c.size()}};
  ob::This compute = nullptr;
  REQUIRE(at<Compute>(dev, 11)(dev, &head, &pl::kPipelineIids[0], &compute) == 0);
  REQUIRE(until([&] { return pl::make::detail::counts().kept_compute == before.kept_compute + 1; }));
  const pl::HostPipeline* const host = pl::host_pipeline(compute);
  REQUIRE(host != nullptr);
  CHECK(host->compute && host->pso != nullptr && host->root != nullptr && host->stages.size() == 1);
  CHECK(host->name == pl::named(pl::shaders_of(compute)) && !host->stages[0].user_data);
  CHECK(pl::blobs::made() == made + 1 && pl::quad_pipeline(compute) == nullptr);
  // Its blob goes to disk, and the same pipeline made again is loaded from it.
  REQUIRE(until([] { return pl::blobs::detail::counts().written >= 1 && pl::blobs::detail::counts().queue == 0; }));
  {
    const auto again = pl::HostPipeline::make(pl::shaders_of(compute), nullptr, false);
    REQUIRE(again != nullptr);
    CHECK(pl::blobs::loaded() == loaded + 1 && pl::blobs::made() == made + 1);
  }

  // A graphics pipeline nothing asks for is made for its blob and released;
  // the first draw with it makes it again, from the blob.
  const auto vs = container(0x0100'0300), ps = container(0x0200'0300);
  const auto stream = graphics_stream(vs, ps, ~u32{0});
  const pl::StreamDesc desc{sizeof stream, reinterpret_cast<const u8*>(&stream)};
  ob::This graphics = nullptr;
  REQUIRE(at<Stream>(dev, 86)(dev, &desc, &pl::kPipelineIids[0], &graphics) == 0);
  REQUIRE(until([&] { return pl::make::detail::counts().released == before.released + 1; }));
  CHECK(pl::blobs::made() == made + 2);
  REQUIRE(until([] { return pl::blobs::detail::counts().written >= 2 && pl::blobs::detail::counts().queue == 0; }));
  const pl::HostPipeline* const drawn = pl::host_pipeline(graphics);
  REQUIRE(drawn != nullptr);
  CHECK(!drawn->compute && drawn->stages.size() == 2 && drawn->samples == 1 && !drawn->rects);
  CHECK(drawn->state.starts_with("depth false write 0 func 8; stencil false"));
  CHECK(pl::blobs::loaded() == loaded + 2 && pl::blobs::made() == made + 2);
  CHECK(pl::make::detail::counts().kept_for_draws == before.kept_for_draws + 1);
  CHECK(pl::host_pipeline(graphics) == drawn);
  // The same creation again is the same pipeline, made already.
  ob::This twice = nullptr;
  REQUIRE(at<Stream>(dev, 86)(dev, &desc, &pl::kPipelineIids[0], &twice) == 0);
  CHECK(pl::host_pipeline(twice) == drawn && pl::blobs::made() == made + 2);

  // The pipeline an earlier run listed (the created-lists test) was queued at
  // the first creation; with the queue empty the title gets its input.
  CHECK(until([] { return pl::make::detail::listed_queued() && pl::making() == 0 && !pl::holding_input(); }));
  CHECK(pl::host_counts()[3] == 0);
  pl::wait_until_all_made();
  pl::save_pipeline_cache();
  CHECK(pl::removal_note().starts_with("pipelines: "));
  CHECK(let_go(compute) == 0 && let_go(graphics) == 0 && let_go(twice) == 0);
  pl::set_pipeline_hooks({});
  // Nothing of the host's is left alive: the pipelines kept by key go, the
  // root signatures shared by their bytes and the device's other interface
  // (kept for the process outside tests), then the device.
  pl::make::detail::forget_shared();
  pl::detail::forget_host();
  CHECK(g_host->Release() == held_by_others);
  g_host = nullptr;
}

// ---- The release's tests (pipeline.rs, pipeline/host.rs, host/tests.rs) ----

namespace {
namespace fs = std::filesystem;

// A folder of a test's own under the temporary folder, empty.
Path scratch(std::string_view name) {
  const Path dir = check::temp_dir() / "larp-unit-pipeline-test-scratch" / name;
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir, ec);
  return dir;
}
void drop_scratch() {
  std::error_code ec;
  fs::remove_all(check::temp_dir() / "larp-unit-pipeline-test-scratch", ec);
}

std::string read_text(const Path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}
void write_text(const Path& path, std::string_view text, bool append = false) {
  std::ofstream out(path, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
}
std::span<const u8> bytes_of(std::string_view text) { return {reinterpret_cast<const u8*>(text.data()), text.size()}; }

std::unique_ptr<pl::GraphicsState> state_with(std::span<const std::array<u32, 6>> fields) {
  std::vector<std::string> names;
  for (const auto& f : fields) names.push_back("SEM" + std::to_string(f[0]));
  auto graphics = std::make_unique<pl::GraphicsState>();
  graphics->set_input_layout(names, fields);
  return graphics;
}

std::shared_ptr<pl::make::Pending> pending(std::string_view stage, std::string name) {
  return std::make_shared<pl::make::Pending>(pl::Shaders{pl::shader(stage, bytes_of("queue test " + name))}, nullptr);
}
}  // namespace

TEST(gpu_pipeline_stream_subobject_bounds_allow_only_missing_final_padding) {
  // Blend and sample descriptions end before their alignment tail.
  CHECK(pl::subobject_data_size(8, 336) == 332);
  CHECK(pl::subobject_data_size(17, 16) == 12);
  CHECK(pl::subobject_end(0, 336, 332, 336) == std::optional<usize>(336));
  CHECK(pl::subobject_end(0, 336, 332, 332) == std::optional<usize>(332));
  CHECK(pl::subobject_end(0, 16, 12, 12) == std::optional<usize>(12));
  CHECK(pl::subobject_data_size(10, 48) == 48);
  CHECK(pl::subobject_data_size(9, 8) == 8);
  CHECK(pl::subobject_end(0, 48, 48, 48) == std::optional<usize>(48));
  CHECK(pl::subobject_end(0, 8, 8, 8) == std::optional<usize>(8));
  CHECK(pl::subobject_end(8, 8, 8, 16) == std::optional<usize>(16));
  // Part of the tail, or a subobject cut short, is truncated.
  CHECK(!pl::subobject_end(0, 336, 332, 333));
  CHECK(!pl::subobject_end(0, 336, 332, 335));
  CHECK(!pl::subobject_end(0, 336, 332, 331));
  CHECK(!pl::subobject_end(0, 16, 12, 13));
  CHECK(!pl::subobject_end(0, 16, 12, 15));
  CHECK(!pl::subobject_end(~usize{0}, 8, 4, ~usize{0}));
  CHECK(!pl::subobject_end(~usize{0} - 3, 8, 4, ~usize{0}));
}

TEST(gpu_pipeline_state_elements_and_quad_mask) {
  constexpr u32 kMax = ~u32{0};
  // An appended element (offset u32::MAX) follows the one before it in its slot.
  const std::array<std::array<u32, 6>, 2> valid = {{{0, 41, 0, 16, 0, 0}, {1, 41, 0, kMax, 0, 0}}};
  const auto elements = state_with(valid)->elements();
  REQUIRE(elements.size() == 2);
  CHECK(elements[0].offset == 16 && elements[1].offset == 20 && elements[0].slot == 0 && elements[1].slot == 0);
  // The running offset saturates near u32::MAX.
  const std::array<std::array<u32, 6>, 2> high = {{{0, 41, 0, kMax - 1, 0, 0}, {1, 41, 0, kMax, 0, 0}}};
  const auto saturated = state_with(high)->elements();
  REQUIRE(saturated.size() == 2);
  CHECK(saturated[0].offset == kMax - 1 && saturated[1].offset == kMax);
  // A console-only format is the PC's in the layout.
  const std::array<std::array<u32, 6>, 1> console = {{{0, 118, 1, 12, 0, 0}}};
  CHECK(state_with(console)->inputs[0].Format == static_cast<DXGI_FORMAT>(45));

  // The quad mask: depth-tested, single-sample triangles with the title's depth format.
  const auto eligible = [](pl::GraphicsState& g) {
    g.depth.DepthEnable = 1;
    g.depth_format = static_cast<DXGI_FORMAT>(20);
    g.topology = static_cast<D3D12_PRIMITIVE_TOPOLOGY_TYPE>(3);
    g.samples.Count = 1;
  };
  {
    pl::GraphicsState g;
    eligible(g);
    CHECK(g.takes_quad_mask());
  }
  CHECK(!pl::GraphicsState().takes_quad_mask());
  {
    pl::GraphicsState g;
    eligible(g);
    g.depth.DepthEnable = 0;
    CHECK(!g.takes_quad_mask());
  }
  for (const int format : {40, 0}) {
    pl::GraphicsState g;
    eligible(g);
    g.depth_format = static_cast<DXGI_FORMAT>(format);
    CHECK(!g.takes_quad_mask());
  }
  for (const int topology : {0, 1, 2, 4}) {
    pl::GraphicsState g;
    eligible(g);
    g.topology = static_cast<D3D12_PRIMITIVE_TOPOLOGY_TYPE>(topology);
    CHECK(!g.takes_quad_mask());
  }
  for (const u32 count : {2u, 4u, 8u}) {
    pl::GraphicsState g;
    eligible(g);
    g.samples.Count = count;
    CHECK(!g.takes_quad_mask());
  }
}

TEST(gpu_pipeline_rect_fallback_passed_over_is_not_refused) {
  using pl::detail::Fallback;
  enum Outcome { Made, Refused, PassedOver };
  struct Run {
    Fallback made;
    std::vector<bool> asked;
    u32 retries = 0;
  };
  const auto run = [](bool gs, std::vector<Outcome> outcomes) {
    Run r;
    bool passed = false;
    r.made = pl::detail::with_rect_fallback(
        gs,
        [&](bool with_gs) -> ob::Hresult {
          const Outcome outcome = outcomes[r.asked.size()];
          r.asked.push_back(with_gs);
          passed = outcome == PassedOver;
          return outcome == Made ? 0 : outcome == Refused ? ob::kInvalidArg : pl::blobs::kAbort;
        },
        [&] { return passed; }, [&] { ++r.retries; });
    return r;
  };
  // The fallback without the geometry stage, passed over, is not refused.
  auto r = run(true, {Refused, PassedOver});
  CHECK(r.made.how == Fallback::PassedOver && r.asked == std::vector<bool>({true, false}) && r.retries == 1);
  // Passed over with the geometry stage: not tried without it.
  r = run(true, {PassedOver});
  CHECK(r.made.how == Fallback::PassedOver && r.asked == std::vector<bool>({true}) && r.retries == 0);
  // A geometry stage the host refuses falls back without it.
  r = run(true, {Refused, Made});
  CHECK(r.made.how == Fallback::Made && !r.made.with_gs && r.asked == std::vector<bool>({true, false}) &&
        r.retries == 1);
  r = run(true, {Refused, Refused});
  CHECK(r.made.how == Fallback::Refused && r.made.error == ob::kInvalidArg &&
        r.asked == std::vector<bool>({true, false}));
  r = run(true, {Made});
  CHECK(r.made.how == Fallback::Made && r.made.with_gs && r.asked == std::vector<bool>({true}) && r.retries == 0);
  // Without a geometry stage a refusal is not retried.
  r = run(false, {Refused});
  CHECK(r.made.how == Fallback::Refused && r.asked == std::vector<bool>({false}) && r.retries == 0);
  CHECK(run(false, {PassedOver}).made.how == Fallback::PassedOver);
}

// ---- pipeline/samplers.rs ----

TEST(gpu_pipeline_title_samplers_are_distinct) {
  namespace sm = pl::samplers;
  std::set<sm::Words> seen(sm::kTitle.begin(), sm::kTitle.end());
  CHECK(seen.size() == sm::kTitle.size() && sm::kTitle.size() == 25);
  shader::emit::StaticSampler s;
  s.filter = 0x55;
  s.address = {1, 1, 1};
  s.mip_lod_bias = -1.5f;
  s.max_anisotropy = 2;
  s.comparison = 1;
  s.border = 0;
  s.min_lod = 0;
  s.max_lod = 12.0f;
  CHECK(sm::detail::words(s) == sm::kTitle[18]);
  // Where the order does not matter nothing is added to a blob's name.
  CHECK(sm::identity() == "unordered" && sm::places(nullptr, std::span(&s, 1)).empty() && !sm::take_run_own());
}

// ---- pipeline/manifest.rs ----

TEST(gpu_pipeline_warm_manifest) {
  namespace mf = pl::manifest;
  using mf::detail::Parts;
  const auto parts = [] {
    Parts p;
    const std::string_view dir = "C:/cache/pipelines/blobs-windows-v1-x";
    p.dir.assign(dir.begin(), dir.end());
    p.exe.fill(1);
    p.translation.fill(2);
    p.replacements.fill(3);
    p.driver = 61664;
    p.samplers = "title places";
    const std::string_view d3d12 = "d3d12.dll: C:/w/d3d12.dll", core = "D3D12Core.dll: not loaded";
    p.modules = {std::vector<u8>(d3d12.begin(), d3d12.end()), std::vector<u8>(core.begin(), core.end())};
    p.env = {{"LARP_X", "1"}};
    return p;
  };
  // Every part changes the identity.
  const std::vector<void (*)(Parts&)> flips = {
      [](Parts& p) { p.dir.push_back('2'); },
      [](Parts& p) { p.exe[31] ^= 1; },
      [](Parts& p) { p.translation[0] ^= 1; },
      [](Parts& p) { p.diagnostics = true; },
      [](Parts& p) { p.replacements[5] ^= 1; },
      [](Parts& p) { p.driver = 61665; },
      [](Parts& p) { p.driver.reset(); },
      [](Parts& p) { p.blackwell = true; },
      [](Parts& p) { p.samplers = "this run's places"; },
      [](Parts& p) { p.samplers = "unordered"; },
      [](Parts& p) { p.modules[0].push_back('!'); },
      [](Parts& p) {
        const std::string_view core = "D3D12Core.dll: C:/w/D3D12Core.dll";
        p.modules[1].assign(core.begin(), core.end());
      },
      [](Parts& p) { p.env[0].second = "2"; },
      [](Parts& p) { p.env.emplace_back("VKD3D_CONFIG", "fault"); },
      [](Parts& p) { p.env[0] = {"LARP_X1", ""}; },
  };
  const auto base = parts().identity();
  CHECK(base == parts().identity());
  std::set<std::array<u8, 32>> seen = {base};
  for (const auto flip : flips) {
    Parts p = parts();
    flip(p);
    CHECK(seen.insert(p.identity()).second);
  }
  // The environment leaves out runtime knobs.
  std::vector<std::pair<std::string, std::string>> vars;
  for (const std::string_view name :
       {"LARP_PRELOAD", "LARP_PRELOAD_FLUSH_S", "LARP_KEEP_GRAPHICS_PIPELINES", "LARP_KEEP_DRAWN_PIPELINES",
        "LARP_KEEP_WORLD_LOAD", "LARP_QUAD_PREWARM", "LARP_QUAD_VARIANT_WAIT", "LARP_PIPELINE_BLOBS_MEMORY_MB",
        "LARP_PIPELINE_WAIT_MS", "LARP_PIPELINE_HOLD_PRIORITY", "LARP_WORKER_STACK_MB", "LARP_LOG", "LARP_LOG_FILE",
        "LARP_CARD_TIMES", "LARP_WARM_MANIFEST", "larp_log", "PATH", "LARPX", "LARP_SHADER_REPLACE", "VKD3D_CONFIG",
        "LARP_PRELOADX", "Larp_Pipeline_Blobs"})
    vars.emplace(vars.begin(), std::string(name), "v");
  const auto env = mf::detail::blob_env(vars);
  REQUIRE(env.size() == 4);
  CHECK(env[0].first == "LARP_PRELOADX" && env[1].first == "LARP_SHADER_REPLACE" &&
        env[2].first == "Larp_Pipeline_Blobs" && env[3].first == "VKD3D_CONFIG");
  for (const std::string_view input : shader::kSwitches) CHECK(mf::detail::affects_blobs(input));
  CHECK(mf::detail::affects_blobs("LARP_SHADER_REPLACE") && mf::detail::affects_blobs("LARP_PIPELINE_BLOBS"));
  CHECK(!mf::detail::affects_blobs("LARP_TRACY_FINE") && !mf::detail::affects_blobs("LARP_TRACY_WAIT"));

  // The file round-trips and reads safely.
  const auto name = [](u8 n) {
    std::array<u8, 16> a;
    a.fill(n);
    return a;
  };
  std::array<u8, mf::kIdentity> identity;
  identity.fill(7);
  const mf::Entries entries = {{name(1), name(2)}, {name(3), name(4)}, {name(5), name(6)}};
  const auto bytes = mf::detail::encode(identity, entries);
  CHECK(bytes.size() == mf::kHeader + 3 * mf::kRecord && std::memcmp(bytes.data(), "VICMAN01", 8) == 0);
  CHECK(mf::detail::decode(bytes, identity) == std::optional(entries));
  auto torn = bytes;
  torn.insert(torn.end(), mf::kRecord - 1, u8{9});
  CHECK(mf::detail::decode(torn, identity) == std::optional(entries));
  std::array<u8, mf::kIdentity> other;
  other.fill(8);
  CHECK(!mf::detail::decode(bytes, other));
  auto magic = bytes;
  magic[0] ^= 1;
  CHECK(!mf::detail::decode(magic, identity));
  CHECK(!mf::detail::decode(std::span<const u8>(bytes).first(mf::kHeader - 1), identity));
  CHECK(mf::detail::decode(std::span<const u8>(bytes).first(mf::kHeader), identity) == std::optional(mf::Entries()));
  auto twice = bytes;
  for (const u8 n : {u8{3}, u8{9}}) twice.insert(twice.end(), 16, n);
  CHECK(mf::detail::decode(twice, identity)->at(name(3)) == name(9));
  const Path dir = scratch("manifest");
  const Path path = dir / mf::kFile;
  CHECK(mf::detail::write_whole(path, bytes).has_value() && mf::detail::write_whole(path, twice).has_value());
  CHECK(read_text(path) == std::string(twice.begin(), twice.end()));
  CHECK(std::distance(fs::directory_iterator(dir), fs::directory_iterator()) == 1);

  // Only keys and names of 32 lower-case hex digits are kept.
  const std::string_view key = "0123456789abcdef0123456789abcdef", blob = "fedcba9876543210fedcba9876543210",
                         later = "00112233445566778899aabbccddeeff";
  CHECK(pl::detail::hex(*mf::detail::hex16(key)) == key);
  mf::Entries noted;
  CHECK(mf::detail::described_into(noted, key, blob, false));
  CHECK(!mf::detail::described_into(noted, key, blob, false));
  for (const std::string_view bad :
       {"", "abc", "0123456789abcdef0123456789abcde", "0123456789abcdef0123456789abcdef0",
        "0123456789ABCDEF0123456789abcdef", "0123456789abcdef0123456789abcdeg", "0123456789abcdef0123456789abcd\xc3\xa9"}) {
    CHECK(!mf::detail::hex16(bad));
    CHECK(!mf::detail::described_into(noted, bad, blob, false) && !mf::detail::described_into(noted, key, bad, false));
  }
  CHECK(noted.size() == 1 && pl::detail::hex(noted.at(*mf::detail::hex16(key))) == blob);
  // A name of this run's own is never kept, and drops the entry.
  mf::Entries own;
  CHECK(!mf::detail::described_into(own, key, blob, true) && own.empty());
  CHECK(mf::detail::described_into(own, key, blob, false));
  CHECK(!mf::detail::described_into(own, key, std::nullopt, false) && own.size() == 1);
  CHECK(mf::detail::described_into(own, key, later, true) && own.empty());
  CHECK(!mf::detail::described_into(own, key, std::nullopt, true));
  CHECK(!mf::detail::described_into(own, "not a key", blob, true));

  // Only a listed pipeline made for its blob alone, with the blob on disk, is passed over.
  for (const mf::Mode mode : {mf::Mode::Off, mf::Mode::On, mf::Mode::Verify})
    for (const bool warming : {false, true})
      for (const bool listed : {false, true})
        for (const bool on_disk : {false, true}) {
          const bool all = warming && listed && on_disk;
          const mf::Warm expected =
              all && mode == mf::Mode::On ? mf::Warm::Skip : all && mode == mf::Mode::Verify ? mf::Warm::Verify
                                                                                             : mf::Warm::Normal;
          CHECK(mf::warm_decision(mode, warming, listed, on_disk) == expected);
        }
  // The switch.
  for (const std::string_view off : {"0", "off", "OFF", " false ", "no", "No", "0\r"})
    CHECK(mf::detail::parse_mode(off) == mf::Mode::Off);
  CHECK(mf::detail::parse_mode("verify") == mf::Mode::Verify && mf::detail::parse_mode(" Verify") == mf::Mode::Verify);
  CHECK(mf::detail::parse_mode(std::nullopt) == mf::Mode::On);
  for (const std::string_view on : {"1", "", " ", "on", "TRUE", "yes", "2", "disabled", "verify-all", "\"0\""})
    CHECK(mf::detail::parse_mode(on) == mf::Mode::On);
  // Without a loaded manifest nothing is listed, noted or written.
  CHECK(mf::mode() == mf::Mode::Off && !mf::expected(key) && !mf::flush());
  drop_scratch();
}

// ---- pipeline/blobs.rs (blobs/tests.rs) ----

namespace {
namespace bl = pl::blobs;
constexpr std::string_view kPso = "0123456789abcdef0123456789abcdef";
constexpr std::string_view kBlobA = "A's cached blob", kBlobB = "B's own cached blob";
constexpr u64 kCap = bl::detail::kRetainedMbDefault << 20;

bl::WindowsIdentity identity_a() {
  bl::WindowsIdentity a;
  a.adapter.fill(0xa1);
  a.driver = 10;
  return a;
}
std::shared_ptr<bl::detail::Store> disk_store(const Path& root, const bl::WindowsIdentity& identity) {
  bl::detail::Scope scope;
  scope.identity = identity;
  return bl::detail::make_store(root, scope, kCap);
}
std::shared_ptr<bl::detail::Store> memory_store(const Path& root, u64 cap) {
  return bl::detail::make_store(root, bl::detail::Scope{}, cap);
}
Path entry_path(const Path& folder) { return folder / kPso.substr(0, 2) / kPso.substr(2); }
std::string entry_bytes(std::string_view blob) {
  const auto head = bl::header(bytes_of(blob));
  return std::string(head.begin(), head.end()) + std::string(blob);
}
void write_entry(const Path& folder, std::string_view blob) {
  std::error_code ec;
  fs::create_directories(entry_path(folder).parent_path(), ec);
  write_text(entry_path(folder), entry_bytes(blob));
}
bool persisted(const bl::detail::Store& store, std::string_view blob) {
  const Path path = entry_path(*bl::detail::store_entries(store));
  return until([&] { return bl::detail::counts().queue == 0 && read_text(path) == entry_bytes(blob); });
}

// A stand-in for the host: what it was asked, in order ("compiled",
// "accepted <blob>", "rejected <blob>").
struct Driver {
  std::vector<std::string> calls;
  // Whether the creation was passed over.
  bool request(const bl::detail::Store& store, std::string_view own, bool warmup) {
    void* out = nullptr;
    const auto [hr, skipped] = bl::unless_on_disk(warmup, [&] {
      return bl::detail::pipeline_in(
          &store, kPso, "graphics",
          [&](const std::vector<u8>* cached, void** pso) -> ob::Hresult {
            if (cached == nullptr) {
              calls.emplace_back("compiled");
            } else if (const std::string had(cached->begin(), cached->end()); had == own) {
              calls.push_back("accepted " + had);
            } else {
              calls.push_back("rejected " + had);
              return ob::kInvalidArg;
            }
            *pso = new std::string(own);
            return 0;
          },
          [](void* pso, std::shared_ptr<const std::vector<u8>>* blob) -> ob::Hresult {
            const std::string& text = *static_cast<const std::string*>(pso);
            *blob = std::make_shared<const std::vector<u8>>(text.begin(), text.end());
            return 0;
          },
          &out);
    });
    std::string* const made = static_cast<std::string*>(out);
    if (skipped)
      CHECK(hr == bl::kAbort && made == nullptr);
    else
      CHECK(hr == 0 && made != nullptr && *made == own);
    delete made;
    return skipped;
  }
  bool called(std::vector<std::string> expected) { return std::exchange(calls, {}) == expected; }
};

// A's blobs stay A's through a run with another identity.
void a_b_a(std::string_view name, const bl::WindowsIdentity& identity_b) {
  const Path root = scratch(name);
  Driver driver;
  {
    const auto a = disk_store(root, identity_a());
    CHECK(!driver.request(*a, kBlobA, true) && driver.called({"compiled"}));
    CHECK(persisted(*a, kBlobA));
  }
  {
    const auto b = disk_store(root, identity_b);
    // A's blob on disk is not a warmup hit for B.
    CHECK(!bl::detail::store_on_disk(*b, kPso));
    CHECK(!driver.request(*b, kBlobB, true) && driver.called({"compiled"}));
    CHECK(persisted(*b, kBlobB));
  }
  const auto a = disk_store(root, identity_a());
  const auto b = disk_store(root, identity_b);
  CHECK(bl::detail::store_entries(*a) != bl::detail::store_entries(*b));
  for (const auto& [store, blob] : {std::pair(a, kBlobA), std::pair(b, kBlobB)}) {
    CHECK(driver.request(*store, blob, true) && driver.called({}));
    CHECK(!driver.request(*store, blob, false) && driver.called({"accepted " + std::string(blob)}));
  }
}
}  // namespace

TEST(gpu_pipeline_blobs_are_scoped_by_adapter_driver_and_capture) {
  auto other = identity_a();
  other.adapter.fill(0xb2);
  a_b_a("blobs-adapter", other);
  other = identity_a();
  other.driver = 20;
  a_b_a("blobs-driver", other);
  other = identity_a();
  other.pix = true;
  a_b_a("blobs-pix", other);
  const Path root = scratch("blobs-names");
  std::string adapter;
  for (int i = 0; i < 32; ++i) adapter += "a1";
  CHECK(bl::detail::store_entries(*disk_store(root, identity_a())) ==
        std::optional<Path>(root / ("blobs-windows-v1-" + adapter + "-000000000000000a-plain")));
  CHECK(bl::detail::store_entries(*disk_store(root, other)) ==
        std::optional<Path>(root / ("blobs-windows-v1-" + adapter + "-000000000000000a-pix")));
  drop_scratch();
}

TEST(gpu_pipeline_blobs_legacy_folders_are_ignored_and_no_identity_keeps_them_in_process) {
  const Path root = scratch("blobs-legacy");
  Driver driver;
  const std::array<std::pair<std::string_view, std::string_view>, 2> legacy = {
      {{"blobs", "legacy default blob"}, {"blobs-pix", "legacy PIX blob"}}};
  for (const auto& [folder, blob] : legacy) write_entry(root / folder, blob);
  {
    const auto memory = memory_store(root, kCap);
    CHECK(!bl::detail::store_entries(*memory));
    CHECK(!driver.request(*memory, kBlobA, true) && driver.called({"compiled"}));
    CHECK(driver.request(*memory, kBlobA, true));
    CHECK(!driver.request(*memory, kBlobA, false) && driver.called({"accepted " + std::string(kBlobA)}));
    CHECK(bl::detail::store_retained_bytes(*memory) == kBlobA.size());
  }
  const auto next_process = memory_store(root, kCap);
  CHECK(!bl::detail::store_on_disk(*next_process, kPso));
  CHECK(std::distance(fs::directory_iterator(root), fs::directory_iterator()) == 2);
  CHECK(!driver.request(*next_process, kBlobB, false) && driver.called({"compiled"}));
  for (const bool pix : {false, true}) {
    auto identity = identity_a();
    identity.pix = pix;
    const auto store = disk_store(root, identity);
    CHECK(!driver.request(*store, kBlobA, true) && driver.called({"compiled"}));
    CHECK(persisted(*store, kBlobA));
  }
  for (const auto& [folder, blob] : legacy) CHECK(read_text(entry_path(root / folder)) == entry_bytes(blob));

  // A process store keeps to the cap it is given.
  const auto none = memory_store(root, 0);
  for (int i = 0; i < 2; ++i) {
    CHECK(!driver.request(*none, kBlobA, true) && driver.called({"compiled"}));
    CHECK(!bl::detail::store_on_disk(*none, kPso));
  }
  const auto room = memory_store(root, kBlobA.size());
  CHECK(!driver.request(*room, kBlobA, true) && driver.called({"compiled"}));
  CHECK(bl::detail::store_on_disk(*room, kPso) && driver.request(*room, kBlobA, true));
  CHECK(!driver.request(*room, kBlobA, false) && driver.called({"accepted " + std::string(kBlobA)}));
  drop_scratch();
}

TEST(gpu_pipeline_blobs_corrupt_or_refused_is_repaired_once) {
  const Path root = scratch("blobs-repair");
  Driver driver;
  auto identity_b = identity_a();
  identity_b.driver = 20;
  for (const auto& [identity, blob] : {std::pair(identity_a(), kBlobA), std::pair(identity_b, kBlobB)}) {
    const auto store = disk_store(root, identity);
    driver.request(*store, blob, false);
    CHECK(driver.called({"compiled"}) && persisted(*store, blob));
  }
  {
    const auto a = disk_store(root, identity_a());
    const Path path = entry_path(*bl::detail::store_entries(*a));
    std::string broken = read_text(path);
    broken[32] ^= 1;
    write_text(path, broken);
    // The prewarm's look still sees a file of the expected size.
    CHECK(bl::detail::store_on_disk(*a, kPso));
    driver.request(*a, kBlobA, false);
    // The failed checksum stopped the driver's call with it.
    CHECK(driver.called({"compiled"}) && persisted(*a, kBlobA));
  }
  {
    const auto a = disk_store(root, identity_a());
    driver.request(*a, kBlobA, false);
    CHECK(driver.called({"accepted " + std::string(kBlobA)}));
    const std::string_view incompatible = "intact blob the test driver will reject";
    write_entry(*bl::detail::store_entries(*a), incompatible);
    driver.request(*a, kBlobA, false);
    CHECK(driver.called({"rejected " + std::string(incompatible), "compiled"}) && persisted(*a, kBlobA));
  }
  const auto a = disk_store(root, identity_a());
  const auto b = disk_store(root, identity_b);
  driver.request(*a, kBlobA, false);
  driver.request(*b, kBlobB, false);
  CHECK(driver.called({"accepted " + std::string(kBlobA), "accepted " + std::string(kBlobB)}));

  // Under Wine the folders are the earlier ones.
  const Path wine = scratch("blobs-wine");
  const std::string build = "0123456789abcdef";
  const std::array<std::tuple<bool, std::optional<std::string>, std::string_view>, 3> cases = {
      {{false, std::nullopt, "blobs"}, {false, build, "blobs-0123456789abcdef"}, {true, build, "blobs-pix"}}};
  for (const auto& [pix, vkd3d, folder] : cases) {
    write_entry(wine / folder, kBlobA);
    bl::detail::Scope scope;
    scope.native = false;
    scope.pix = pix;
    scope.vkd3d = vkd3d;
    const auto store = bl::detail::make_store(wine, scope, kCap);
    CHECK(bl::detail::store_entries(*store) == std::optional<Path>(wine / folder));
    CHECK(driver.request(*store, kBlobA, true) && driver.called({}));
    driver.request(*store, kBlobA, false);
    CHECK(driver.called({"accepted " + std::string(kBlobA)}));
  }

  // In-play creations are split by whether they had their blob.
  {
    const auto store = disk_store(scratch("blobs-in-play"), identity_a());
    const auto before = bl::in_play_counts();
    bl::in_play([&] { return driver.request(*store, kBlobA, false); });
    bl::in_play([&] { return driver.request(*store, kBlobA, false); });
    CHECK(driver.called({"compiled", "accepted " + std::string(kBlobA)}));
    const auto after = bl::in_play_counts();
    CHECK(after.second.n == before.second.n + 1 && after.first.n == before.first.n + 1);
    CHECK(after.second.total_ms >= before.second.total_ms && after.first.total_ms >= before.first.total_ms);
    driver.request(*store, kBlobA, false);
    CHECK(driver.called({"accepted " + std::string(kBlobA)}) && bl::in_play_counts() == after);
    CHECK(until([] { return bl::detail::counts().queue == 0; }));
  }
  CHECK(bl::take_last_name() == std::optional<std::string>(kPso) && !bl::take_last_name());
  drop_scratch();
}

TEST(gpu_pipeline_blobs_retained_in_process_keep_to_their_cap) {
  using Map = std::unordered_map<std::string, std::shared_ptr<const std::vector<u8>>>;
  const auto blob = [](usize len) { return std::make_shared<const std::vector<u8>>(len, u8{0xab}); };
  const auto names = [](const bl::detail::Retained& retained) {
    std::vector<std::string> out;
    for (const auto& [name, _] : retained.order) out.push_back(name);
    return out;
  };
  using Names = std::vector<std::string>;
  // The ledger is the map's: the same names, and the sum of their sizes.
  const auto ledger_holds = [&](const Map& map, const bl::detail::Retained& retained) {
    u64 ledger = 0, held = 0;
    std::set<std::string> listed;
    for (const auto& [name, len] : retained.order) {
      ledger += len;
      listed.insert(name);
    }
    for (const auto& [name, kept] : map) held += kept->size();
    return listed.size() == map.size() && std::ranges::all_of(map, [&](const auto& e) { return listed.contains(e.first); }) &&
           retained.bytes == ledger && retained.bytes == held;
  };
  {
    Map map;
    bl::detail::Retained retained;
    bl::detail::retain(map, retained, "a", blob(4), 10);
    bl::detail::retain(map, retained, "b", blob(4), 10);
    CHECK(names(retained) == Names({"a", "b"}) && retained.bytes == 8);
    bl::detail::retain(map, retained, "c", blob(4), 10);
    CHECK(names(retained) == Names({"b", "c"}) && !map.contains("a") && ledger_holds(map, retained));
    bl::detail::retain(map, retained, "d", blob(2), 10);
    CHECK(names(retained) == Names({"b", "c", "d"}) && retained.bytes == 10);
    bl::detail::retain(map, retained, "e", blob(7), 10);
    CHECK(names(retained) == Names({"d", "e"}) && retained.bytes == 9 && ledger_holds(map, retained));
  }
  {
    // One replaced is counted once, and as the newest.
    Map map;
    bl::detail::Retained retained;
    bl::detail::retain(map, retained, "a", blob(4), 10);
    bl::detail::retain(map, retained, "b", blob(4), 10);
    const auto replacement = blob(3);
    bl::detail::retain(map, retained, "a", replacement, 10);
    CHECK(names(retained) == Names({"b", "a"}) && retained.bytes == 7 && map.at("a") == replacement);
    bl::detail::retain(map, retained, "c", blob(4), 10);
    CHECK(names(retained) == Names({"a", "c"}) && ledger_holds(map, retained));
    for (const usize len : {1, 5, 2, 6}) {
      bl::detail::retain(map, retained, "c", blob(len), 10);
      CHECK(ledger_holds(map, retained));
    }
    CHECK(names(retained) == Names({"a", "c"}) && retained.bytes == 9);
  }
  {
    // One over the cap is not retained, and drops the one it replaces.
    Map map;
    bl::detail::Retained retained;
    bl::detail::retain(map, retained, "a", blob(4), 10);
    bl::detail::retain(map, retained, "big", blob(11), 10);
    CHECK(names(retained) == Names({"a"}) && !map.contains("big"));
    bl::detail::retain(map, retained, "a", blob(11), 10);
    CHECK(map.empty() && retained.bytes == 0 && ledger_holds(map, retained));
    bl::detail::retain(map, retained, "a", blob(4), 0);
    bl::detail::retain(map, retained, "empty", blob(0), 0);
    CHECK(map.empty() && retained.order.empty() && retained.bytes == 0);
  }
  CHECK(bl::detail::retained_cap(std::nullopt) == kCap && bl::detail::retained_cap("not a number") == kCap);
  CHECK(bl::detail::retained_cap(" 16 ") == u64{16} << 20 && bl::detail::retained_cap("0") == 0);
  CHECK(bl::detail::retained_cap("18446744073709551615") == ~u64{0});
  CHECK(bl::detail::blobs_switch(std::nullopt) && bl::detail::blobs_switch("1") && bl::detail::blobs_switch(""));
  CHECK(!bl::detail::blobs_switch("0") && !bl::detail::blobs_switch(" 0 ") && !bl::detail::blobs_switch("OFF"));
}

// ---- pipeline/created.rs (and created/retry_tests.rs) ----

namespace {
namespace cr = pl::created;
void put32(std::vector<u8>& out, u32 v) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<u8>(v >> (8 * i)));
}
std::vector<u8> tagged(std::string_view tag) { return std::vector<u8>(tag.begin(), tag.end()); }

// Saves `keys` as drawn through `catalog`, as a save after a failed one would.
bool save_draws(cr::detail::Catalog& catalog, const Path& dir, std::initializer_list<std::string> keys) {
  for (const auto& key : keys) cr::detail::note_drawn_in(catalog, key, true);
  const auto saved = cr::detail::save_in(catalog, dir);
  return saved.has_value() && saved->has_value();
}
}  // namespace

TEST(gpu_pipeline_created_records_read_in_place) {
  // Visiting stops at the start of a bad record.
  const std::array<u8, 2> recipe = {0, 0};
  std::vector<u8> file = tagged(cr::kTag);
  put32(file, 2);
  file.insert(file.end(), recipe.begin(), recipe.end());
  const u64 whole = file.size();
  put32(file, 2);
  file.insert(file.end(), {u8{1}, u8{255}});
  put32(file, 2);
  file.insert(file.end(), recipe.begin(), recipe.end());
  int visited = 0;
  CHECK(cr::visit_listed(file, [&](const cr::Listed&) { ++visited; }) == whole && visited == 1);
  CHECK(cr::visit_listed(bytes_of("wrong tag"), [&](const cr::Listed&) { ++visited; }) == 0 && visited == 1);

  // Listed shaders share the live creations, and a torn last record is ignored.
  const std::string_view data = "synthetic listed shader";
  std::vector<u8> stored_file = tagged(cr::kShadersTag);
  put32(stored_file, static_cast<u32>(data.size()));
  stored_file.insert(stored_file.end(), data.begin(), data.end());
  const u64 stored_whole = stored_file.size();
  put32(stored_file, 12);
  stored_file.push_back(9);
  const auto parsed = cr::detail::parse_shaders(stored_file);
  CHECK(parsed.second == stored_whole && parsed.first.size() == 1);
  const auto live = pl::shader("pixel", bytes_of(data));
  cr::ListedShaders stored(stored_file);
  CHECK(stored.whole() == stored_whole && stored.hashes() == std::unordered_set<std::string>{live->hash});
  CHECK(stored.resolve("pixel", cr::detail::short_hash(blake3_256(bytes_of("absent")))) == nullptr);
  for (int i = 0; i < 2; ++i) CHECK(stored.resolve("pixel", *pl::detail::hex_u64(live->hash)) == live);

  // A container's short hash is the first 16 hex digits of its hash.
  const std::vector<u8> ff(64, 0xff);
  for (const std::span<const u8> input : {bytes_of(""), bytes_of("a"), bytes_of("shader container bytes"),
                                          std::span<const u8>(ff)}) {
    const auto full = blake3_256(input);
    const auto text = cr::detail::hex_u64(cr::detail::short_hash(full));
    CHECK(std::string_view(text.data(), 16) == pl::detail::hex(std::span<const u8>(full).first(8)));
  }
  const auto zero = cr::detail::hex_u64(0), mixed = cr::detail::hex_u64(0x0001'0203'abcd'ef09), all = cr::detail::hex_u64(~u64{0});
  CHECK(std::string_view(zero.data(), 16) == "0000000000000000" &&
        std::string_view(mixed.data(), 16) == "00010203abcdef09" && std::string_view(all.data(), 16) == "ffffffffffffffff");

  // A damaged input layout's count takes no room, and leaves the default state.
  std::vector<u8> body = {0, 1};
  put32(body, cr::kInputLayout);
  put32(body, 4);
  put32(body, ~u32{0});
  std::vector<u8> damaged = tagged(cr::kTag);
  put32(damaged, static_cast<u32>(body.size()));
  damaged.insert(damaged.end(), body.begin(), body.end());
  int seen = 0;
  CHECK(cr::visit_listed(damaged, [&](const cr::Listed& record) {
          ++seen;
          const auto state = record.graphics();
          CHECK(state != nullptr && state->describe() == pl::GraphicsState().describe());
        }) == damaged.size());
  CHECK(seen == 1);
}

TEST(gpu_pipeline_created_states_are_shared_and_keyed_as_the_rust) {
  // A console-only format (118), which the layout holds as the PC's 45.
  const char semantic[] = "POSITION";
  const D3D12_INPUT_ELEMENT_DESC element{semantic, 0, static_cast<DXGI_FORMAT>(118), 1, 12,
                                         D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0};
  const D3D12_INPUT_LAYOUT_DESC layout{&element, 1};
  alignas(8) u8 layout_sub[24] = {};
  const u32 layout_kind = cr::kInputLayout, mask_kind = 9, mask = 0x55aa, other_mask = 0x1234;
  std::memcpy(layout_sub, &layout_kind, 4);
  std::memcpy(layout_sub + 8, &layout, sizeof layout);
  alignas(8) u8 mask_sub[8], mask_sub_c[8];
  std::memcpy(mask_sub, &mask_kind, 4);
  std::memcpy(mask_sub + 4, &mask, 4);
  std::memcpy(mask_sub_c, &mask_kind, 4);
  std::memcpy(mask_sub_c + 4, &other_mask, 4);
  pl::GraphicsState expected;
  REQUIRE(expected.read(cr::kInputLayout, layout_sub) && expected.read(9, mask_sub));
  CHECK(expected.describe() != kStateDefault);

  // Two creations with the same state's bytes and one with another mask.
  const auto s1 = pl::shader("vertex", bytes_of("vs-a")), s2 = pl::shader("pixel", bytes_of("ps-a")),
             s3 = pl::shader("pixel", bytes_of("ps-b"));
  cr::Record a(true), b(true), c(true);
  a.shader(*s1);
  a.shader(*s2);
  b.shader(*s1);
  b.shader(*s3);
  c.shader(*s1);
  c.shader(*s2);
  for (cr::Record* const record : {&a, &b}) {
    record->subobject(cr::kInputLayout, layout_sub, 24);
    record->subobject(9, mask_sub, 8);
  }
  c.subobject(cr::kInputLayout, layout_sub, 24);
  c.subobject(9, mask_sub_c, 8);
  std::vector<u8> file = tagged(cr::kTag);
  for (const auto& body : {a.body(), b.body(), c.body()}) {
    put32(file, static_cast<u32>(body.size()));
    file.insert(file.end(), body.begin(), body.end());
  }
  const auto [records, whole] = cr::detail::parse(file);
  REQUIRE(whole == file.size() && records.size() == 3);
  cr::GraphicsStates cache;
  const auto g_a = records[0].graphics_cached(cache).first, g_b = records[1].graphics_cached(cache).first,
             g_c = records[2].graphics_cached(cache).first;
  CHECK(g_a != nullptr && g_a == g_b && g_a != g_c && cache.size() == 2);
  CHECK(g_a->describe() == expected.describe());
  // The Rust's golden values for the first (vertex "vs-a", pixel "ps-a",
  // POSITION 118 -> 45, mask 0x55aa): any drift in the key or the state's text fails.
  std::string golden(kStateDefault);
  const auto swap = [&](std::string_view from, std::string_view to) {
    const usize at = golden.find(from);
    if (at != std::string::npos) golden.replace(at, from.size(), to);
    return at != std::string::npos;
  };
  REQUIRE(swap("] } 4294967295 D3D12_RASTERIZER_DESC", "] } 21930 D3D12_RASTERIZER_DESC") &&
          swap("} } [] 0 0 D3D12_RT_FORMAT_ARRAY", "} } [\"\\\"POSITION\\\" 0 45 1 12 0 0\"] 0 0 D3D12_RT_FORMAT_ARRAY"));
  CHECK(records[0].graphics_cached(cache).second == golden);
  CHECK(records[0].key_cached(cache) == "4c62d289523e020bb8d6062ef4017d4b");
  CHECK(records[0].key() == records[0].key_cached(cache) && records[1].key() != records[0].key() &&
        records[2].key() != records[0].key());
  const std::vector<std::pair<std::string_view, std::string_view>> named = {{"vertex", s1->hash}, {"pixel", s2->hash}};
  CHECK(pl::make::key_of(named, &expected) == records[0].key());
  CHECK(pl::make::Pending(pl::Shaders{s1, s2}, g_a, golden).key() == records[0].key());
}

TEST(gpu_pipeline_created_drawn_and_quad_keys_recover_from_torn_writes) {
  const std::string a(32, 'a'), b(32, 'b'), c(32, 'c'), d(32, 'd');
  {
    // Drawn keys save, deduplicate and reload.
    const Path dir = scratch("drawn-keys");
    const auto catalog = cr::detail::make_catalog();
    cr::detail::note_drawn_in(*catalog, "aaa");
    cr::detail::note_drawn_in(*catalog, "bbb");
    cr::detail::note_drawn_in(*catalog, "aaa");
    const auto saved = cr::detail::save_in(*catalog, dir);
    REQUIRE(saved.has_value() && saved->has_value());
    CHECK(**saved == (cr::Saved{0, 0}) && read_text(dir / cr::kDrawnFile) == "aaa\nbbb\n");
    // Noting an existing key again and a new one appends only the new one.
    CHECK(save_draws(*catalog, dir, {"aaa", "ccc"}) && read_text(dir / cr::kDrawnFile) == "aaa\nbbb\nccc\n");
    CHECK(!cr::detail::save_in(*catalog, dir).has_value());
  }
  {
    // A retry keeps complete lines and replaces only the fragment.
    const Path dir = scratch("drawn-retry");
    const Path path = dir / cr::kDrawnFile;
    const auto catalog = cr::detail::make_catalog();
    REQUIRE(save_draws(*catalog, dir, {a}));
    // One whole line and a prefix made it to disk before the batch failed.
    write_text(path, b + "\n" + c.substr(0, 13), true);
    CHECK(fs::file_size(path) == 33 + 33 + 13);
    // A new draw can arrive before the failed batch is retried.
    CHECK(save_draws(*catalog, dir, {d, b, c}) && read_text(path) == a + "\n" + b + "\n" + d + "\n" + c + "\n");
  }
  {
    // A restart keeps a full key without a newline, and drops a short tail.
    const Path dir = scratch("drawn-restart");
    const Path path = dir / cr::kDrawnFile;
    for (const usize len : {0, 1, 13, 31, 32}) {
      write_text(path, a + "\r\n" + b.substr(0, len));
      CHECK(save_draws(*cr::detail::make_catalog(), dir, {c, b}));
      CHECK(read_text(path) == (len == 32 ? a + "\r\n" + b + "\n" + c + "\n" : a + "\r\n" + c + "\n" + b + "\n"));
    }
    // Unfamiliar records without a line's end are left as they are.
    for (const std::string& tail : {std::string("legacy-key"), std::string(33, 'b'), " " + a + " "}) {
      write_text(path, tail);
      CHECK(save_draws(*cr::detail::make_catalog(), dir, {c}) && read_text(path) == tail + "\n" + c + "\n");
    }
    const auto index = cr::detail::drawn_index(bytes_of(a + "\n" + b.substr(0, 5)));
    CHECK(index.second == 33 && index.first == std::unordered_set<std::string>{a});
  }
  const std::string qa = "0123456789abcdef0123456789abcdef", qb = "fedcba9876543210fedcba9876543210";
  for (const std::string_view ending : {"", "\n", "\r\n"}) {
    // Quad keys stay apart across restarts.
    const Path dir = scratch("quad-keys");
    const Path path = dir / cr::kQuadsFile;
    write_text(path, qa + std::string(ending));
    const auto catalog = cr::detail::make_catalog();
    cr::detail::note_quad_in(*catalog, qa);
    cr::detail::note_quad_in(*catalog, qb);
    const auto saved = cr::detail::save_in(*catalog, dir);
    CHECK(saved.has_value() && saved->has_value());
    CHECK(read_text(path) == qa + std::string(ending.empty() ? "\n" : ending) + qb + "\n");
  }
  {
    // A retry after a partial line keeps the next batch readable.
    const Path dir = scratch("quad-retry");
    const Path path = dir / cr::kQuadsFile;
    const auto catalog = cr::detail::make_catalog();
    cr::detail::note_quad_in(*catalog, qa);
    // The append fails, and a short write is left on disk before the retry.
    fs::create_directory(path);
    const auto failed = cr::detail::save_in(*catalog, dir);
    CHECK(failed.has_value() && !failed->has_value());
    fs::remove(path);
    write_text(path, qa.substr(0, 8));
    const auto saved = cr::detail::save_in(*catalog, dir);
    CHECK(saved.has_value() && saved->has_value() && read_text(path) == qa.substr(0, 8) + "\n" + qa + "\n");
  }
  drop_scratch();
}

TEST(gpu_pipeline_created_seed_is_checked_against_the_files) {
  const Path dir = scratch("seed");
  const auto vs = pl::shader("vertex", bytes_of("seed vertex")), ps = pl::shader("pixel", bytes_of("seed pixel"));
  const pl::Shaders shaders = {vs, ps};
  cr::Record record(false);
  for (const auto& s : shaders) record.shader(*s);
  const std::vector<std::pair<std::string_view, std::string_view>> named = {{"vertex", vs->hash}, {"pixel", ps->hash}};
  const std::string key = pl::make::key_of(named, nullptr);
  {
    const auto first = cr::detail::make_catalog();
    cr::detail::note_in(*first, key, record, shaders);
    const auto saved = cr::detail::save_in(*first, dir);
    REQUIRE(saved.has_value() && saved->has_value() && **saved == (cr::Saved{1, 1}));
  }
  const auto read = [&] {
    usize handed = 0;
    auto listed = cr::read_listed(dir, [&](std::shared_ptr<pl::make::Pending> p) {
      ++handed;
      CHECK(p->key() == key && p->graphics == nullptr);
      return p;
    });
    CHECK(listed.has_value() && handed == 1);
    return listed;
  };
  // Another instance appends to the list between the seed and the first save:
  // the save reads the files itself, and writes behind what was appended.
  const auto other_shader = pl::shader("compute", bytes_of("seed compute"));
  cr::Record other(false);
  other.shader(*other_shader);
  const std::vector<std::pair<std::string_view, std::string_view>> other_named = {{"compute", other_shader->hash}};
  const std::string other_key = pl::make::key_of(other_named, nullptr);
  const auto catalog = cr::detail::make_catalog();
  {
    auto listed = read();
    REQUIRE(listed.has_value());
    CHECK(cr::detail::seed_into(*catalog, dir, std::move(*listed)) && cr::detail::seeded(*catalog));
    // An index is seeded once.
    auto second = read();
    REQUIRE(second.has_value());
    CHECK(!cr::detail::seed_into(*catalog, dir, std::move(*second)));
  }
  {
    const auto instance = cr::detail::make_catalog();
    cr::detail::note_in(*instance, other_key, other, pl::Shaders{other_shader});
    const auto saved = cr::detail::save_in(*instance, dir);
    REQUIRE(saved.has_value() && saved->has_value() && **saved == (cr::Saved{1, 2}));
  }
  const auto third_shader = pl::shader("compute", bytes_of("seed compute, third"));
  cr::Record third(false);
  third.shader(*third_shader);
  const std::vector<std::pair<std::string_view, std::string_view>> third_named = {{"compute", third_shader->hash}};
  const std::string third_key = pl::make::key_of(third_named, nullptr);
  cr::detail::note_in(*catalog, third_key, third, pl::Shaders{third_shader});
  cr::detail::note_in(*catalog, other_key, other, pl::Shaders{other_shader});
  const auto saved = cr::detail::save_in(*catalog, dir);
  REQUIRE(saved.has_value() && saved->has_value());
  CHECK(**saved == (cr::Saved{1, 3}) && !cr::detail::seeded(*catalog));
  const std::string list = read_text(dir / cr::kFile), store = read_text(dir / cr::kShadersFile);
  const auto records = cr::detail::parse(bytes_of(list));
  CHECK(records.second == list.size() && records.first.size() == 3);
  const auto containers = cr::detail::parse_shaders(bytes_of(store));
  CHECK(containers.second == store.size() && containers.first.size() == 4);
  // A record naming a container the store lacks is counted, and still keyed.
  write_text(dir / cr::kShadersFile, "");
  usize handed = 0;
  auto without = cr::read_listed(dir, [&](std::shared_ptr<pl::make::Pending> p) {
    ++handed;
    return p;
  });
  REQUIRE(without.has_value());
  CHECK(handed == 0 && without->without_shader == 3);
  drop_scratch();
}

// ---- pipeline/make.rs ----

TEST(gpu_pipeline_make_policies) {
  using namespace pl::make;
  using namespace std::chrono_literals;
  namespace d = pl::make::detail;
  // The world's load.
  CHECK(d::world_load_may_mark(0, false) && d::world_load_may_mark(kWorldLoadMax - 1, false));
  CHECK(!d::world_load_may_mark(kWorldLoadMax, false) && !d::world_load_may_mark(0, true));
  CHECK(!d::queue_skips_warmed(false, false) && !d::queue_skips_warmed(false, true) && d::queue_skips_warmed(true, false) &&
        !d::queue_skips_warmed(true, true));
  constexpr u64 ended = 10'000;
  CHECK(d::in_world_load(true, false, false, ended, ended + 5'000));
  CHECK(!d::in_world_load(false, false, false, ended, ended + 5'000));
  CHECK(!d::in_world_load(true, true, false, ended, ended + 5'000) && !d::in_world_load(true, false, false, 0, 5'000));
  CHECK(!d::in_world_load(true, false, true, ended, ended + 5'000));
  CHECK(d::in_world_load(true, false, false, ended, ended + kWorldLoadWindowMs - 1));
  CHECK(!d::in_world_load(true, false, false, ended, ended + kWorldLoadWindowMs));
  CHECK(!d::parse_keep_world_load(std::nullopt) && d::parse_keep_world_load("1") && d::parse_keep_world_load(" 1 "));
  for (const std::string_view off : {"", "junk", "0", " 0 "}) CHECK(!d::parse_keep_world_load(off));
  // The switches.
  CHECK(!d::preload_asked(std::nullopt));
  for (const std::string_view off : {"0", "0 ", " 0", "", " ", "off", "OFF", "false", "no"}) CHECK(!d::preload_asked(off));
  for (const std::string_view on : {"1", " 1 ", "on", "True", "yes"}) CHECK(d::preload_asked(on));
  CHECK(d::flush_limit_s(std::nullopt) == kPreloadFlushS && d::flush_limit_s("30") == 30 && d::flush_limit_s("30 ") == 30 &&
        d::flush_limit_s("soon") == kPreloadFlushS);
  for (const std::string_view none : {"", "0", " 0 ", "-5", "invalid"}) CHECK(!d::parse_wait_budget(none));
  CHECK(!d::parse_wait_budget(std::nullopt) && d::parse_wait_budget("8") == std::optional(8ms) &&
        d::parse_wait_budget(" 12 ") == std::optional(12ms));
  for (const std::string_view off : {"", "0", "true", "11"}) CHECK(!d::parse_quad_prewarm(off));
  CHECK(!d::parse_quad_prewarm(std::nullopt) && d::parse_quad_prewarm("1") && d::parse_quad_prewarm(" 1 "));
  CHECK(d::parse_raise_in_hold("normal") && d::parse_raise_in_hold(" 1 "));
  for (const std::string_view off : {"Below", " 0 ", "", "other"}) CHECK(!d::parse_raise_in_hold(off));
  CHECK(!d::parse_raise_in_hold(std::nullopt) && !d::raised_now(true, d::parse_raise_in_hold(std::nullopt)));
  CHECK(d::raised_now(true, true) && !d::raised_now(false, true) && !d::raised_now(true, false));
  for (const std::string_view on : {"", "1", "on"}) CHECK(d::parse_keep_drawn_pipelines(on));
  for (const std::string_view off : {"0", "off", "FALSE", " no "}) CHECK(!d::parse_keep_drawn_pipelines(off));
  CHECK(d::parse_keep_drawn_pipelines(std::nullopt));
  CHECK(d::drawn_commit_headroom_low(kDrawnLowCommitHeadroomBytes - 1) &&
        !d::drawn_commit_headroom_low(kDrawnLowCommitHeadroomBytes) && !d::drawn_commit_headroom_low(u64{16} << 30));
  CHECK(d::keeps_quad_variant(true, false) && !d::keeps_quad_variant(true, true) && !d::keeps_quad_variant(false, false));
  // The workers' counts.
  const auto workers = [](usize logical, std::optional<u64> ram) { return d::default_workers_for(logical, ram); };
  CHECK(workers(12, 31) == 9 && workers(12, 32) == 9 && workers(24, 31) == 12 && workers(12, 15) == 4);
  CHECK(workers(12, 23) == 6 && workers(12, 63) == 9 && workers(12, std::nullopt) == 8 && workers(32, 63) == 16);
  CHECK(workers(32, 127) == 24 && workers(64, 255) == 24 && workers(1, 7) == 2 && workers(4, 127) == 3);
  const auto held = [](usize logical, std::optional<u64> ram) { return d::hold_workers_for(logical, ram); };
  CHECK(held(12, 31) == 12 && held(12, 15) == 4 && held(12, 23) == 6 && held(16, 31) == 12 && held(32, 63) == 16);
  CHECK(held(64, 255) == 24 && held(1, std::nullopt) == 2 && held(128, 15) >= workers(128, 15));
  CHECK(!d::leaves(8, 9, false) && !d::leaves(9, 9, true) && d::leaves(9, 9, false) && d::leaves(11, 9, false));
  CHECK(d::asked_workers("low", 16) == std::optional<usize>(4) && d::asked_workers(" Medium ", 16) == std::optional<usize>(8));
  CHECK(d::asked_workers("high", 64) == std::optional<usize>(24) && d::asked_workers("max", 64) == std::optional<usize>(32));
  CHECK(d::asked_workers("full", 1) == std::optional<usize>(2) && d::asked_workers("0", 8) == std::optional<usize>(1));
  CHECK(d::asked_workers("99", 8) == std::optional<usize>(32) && !d::asked_workers("many", 8) && !d::asked_workers(std::nullopt, 8));
  CHECK(!d::worker_stack(std::nullopt, false) && d::worker_stack(std::nullopt, true) == std::optional<usize>(usize{64} << 20));
  CHECK(!d::worker_stack("0", true) && d::worker_stack(" 8 ", false) == std::optional<usize>(usize{8} << 20) &&
        d::worker_stack("9999", false) == std::optional<usize>(usize{1024} << 20));
  // A preload run leaves when the writer has none queued, or at its limit.
  CHECK(!d::flushed(5, 0s, 120s) && !d::flushed(5, 119s, 120s) && d::flushed(5, 120s, 120s));
  CHECK(!d::flushed(0, 500ms, 120s) && d::flushed(0, 1s, 120s) && d::flushed(0, 0s, 0s));
  CHECK(d::long_in_play(250ms, false) && d::long_in_play(5s, false) && !d::long_in_play(249ms, false) &&
        !d::long_in_play(5s, true));
  // The waits.
  using BW = d::BudgetedWait;
  const std::optional<std::chrono::milliseconds> budget = 8ms;
  for (const bool lasting : {false, true})
    for (const bool quad : {false, true})
      for (const bool dropped : {false, true})
        CHECK(d::budgeted_wait(lasting, quad, dropped, std::nullopt, true).kind == BW::DefaultPath);
  CHECK(d::budgeted_wait(true, false, false, budget, true).kind == BW::DefaultPath);
  CHECK(d::budgeted_wait(true, true, false, budget, true).kind == BW::DefaultPath);
  CHECK(d::budgeted_wait(false, true, false, budget, true).kind == BW::SkipQuadVariant);
  CHECK(d::budgeted_wait(false, true, true, budget, true).kind == BW::SkipQuadVariant);
  CHECK(d::budgeted_wait(false, false, false, budget, true) == (BW{BW::Wait, 8ms}));
  CHECK(d::budgeted_wait(false, false, true, budget, true).kind == BW::DefaultPath);
  // A quad mask variant is not waited for by default.
  for (const auto& with : {std::optional<std::chrono::milliseconds>(), budget})
    for (const bool dropped : {false, true}) {
      CHECK(d::budgeted_wait(false, true, dropped, with, false).kind == BW::SkipQuadVariant);
      CHECK(d::budgeted_wait(true, true, dropped, with, false).kind == BW::DefaultPath);
    }
  CHECK(d::budgeted_wait(false, false, false, std::nullopt, false).kind == BW::DefaultPath);
  CHECK(d::budgeted_wait(false, false, false, budget, false) == (BW{BW::Wait, 8ms}));
  // LARP_LEAVE_OUT.
  const auto left = d::parse_leave_out(" 0xC10E7D95D8266D2A, 0X43FC2AF1F70920F1, c10e7d95d8266d2a, ");
  CHECK(left.first == std::vector<std::string>({"c10e7d95d8266d2a", "43fc2af1f70920f1"}) && left.second.empty());
  const auto bad = d::parse_leave_out(" , all,not-a-hash,0x,1234, ");
  CHECK(bad.first.empty() && bad.second == std::vector<std::string>({"all", "not-a-hash", "0x", "1234"}));
  CHECK(d::parse_leave_out(std::nullopt).first.empty() && d::parse_leave_out(" , ").second.empty());
}

TEST(gpu_pipeline_make_queue_lanes_and_makers) {
  using namespace pl::make;
  namespace d = pl::make::detail;
  {
    // Asked first, then compute, then graphics.
    d::Queue queue;
    const auto v1 = pending("vertex", "v1"), c1 = pending("compute", "c1"), v2 = pending("vertex", "v2"),
               c2 = pending("compute", "c2");
    for (const auto& p : {v1, c1, v2, c2}) CHECK(queue.push(p, kQueued) == std::optional(true));
    CHECK(queue.push(v1, kQueued) == std::nullopt && queue.push(v2, kRequested) == std::optional(false));
    CHECK(queue.pop(0) == v2 && queue.pop(0) == c1 && queue.pop(0) == c2 && queue.pop(0) == v1 && queue.pop(0) == nullptr);
    CHECK(v1->queue_state.load() == kMaking);
  }
  {
    // A popped pipeline names its worker until it is done.
    d::Queue queue;
    const auto v = pending("vertex", "v"), c = pending("compute", "c");
    for (const auto& p : {v, c}) CHECK(queue.push(p, kQueued) == std::optional(true));
    CHECK(v->maker.load() == 0 && queue.pop(3) == c && c->maker.load() == 4);
    CHECK(d::boost_target(c->maker.load(), false) == std::optional<usize>(3));
    { const d::Making making(c->maker, 4); }
    CHECK(c->maker.load() == 0 && queue.pop(0) == v && v->maker.load() == 1);
  }
  {
    // A departing worker clears only its own maker.
    d::Queue queue;
    const auto p = pending("pixel", "released and taken again");
    CHECK(queue.push(p, kQueued) == std::optional(true) && queue.pop(2) == p);
    {
      const d::Making making(p->maker, 3);
      CHECK(p->release_if_unasked(false));
      p->asked.store(5);
      CHECK(queue.push(p, kRequested) == std::optional(true) && queue.pop(5) == p);
    }
    CHECK(p->maker.load() == 6 && d::boost_target(p->maker.load(), false) == std::optional<usize>(5));
    { const d::Making making(p->maker, 6); }
    CHECK(p->maker.load() == 0);
  }
  CHECK(!d::boost_target(0, false) && d::boost_target(1, false) == std::optional<usize>(0));
  CHECK(d::boost_target(static_cast<u32>(kBoostable), false) == std::optional<usize>(kBoostable - 1));
  CHECK(!d::boost_target(3, true) && !d::boost_target(static_cast<u32>(kBoostable) + 1, false));
  {
    // A worker is raised once, and only the worker sets itself back.
    std::mutex lock;
    std::atomic<u8> mark{d::kBoostNone};
    int raises = 0;
    const auto raise = [&] {
      ++raises;
      return true;
    };
    CHECK(d::raise_marked(lock, mark, [] { return true; }, raise) && mark.load() == d::kBoostRaised);
    CHECK(!d::raise_marked(lock, mark, [] { return true; }, raise) && raises == 1);
    // Raised by a waiter: the worker does not lower itself for its next
    // pipeline, and forgets its priority after the one it was raised for.
    int sets = 0;
    CHECK(d::set_own_priority(lock, mark, false, true, [&](bool) { ++sets; }) == std::optional(false) && sets == 0);
    CHECK(d::after_made(lock, mark, false) == std::nullopt && mark.load() == d::kBoostNone);
    CHECK(d::after_made(lock, mark, true) == std::optional(true));
    CHECK(d::set_own_priority(lock, mark, std::nullopt, false, [&](bool normal) { sets += normal ? 10 : 1; }) ==
              std::optional(false) &&
          sets == 1);
    CHECK(d::set_own_priority(lock, mark, false, false, [&](bool) { ++sets; }) == std::optional(false) && sets == 1);
    // A raise that fails, or for a pipeline given up, leaves no mark.
    CHECK(!d::raise_marked(lock, mark, [] { return true; }, [] { return false; }) && mark.load() == d::kBoostNone);
    CHECK(!d::raise_marked(lock, mark, [] { return false; }, raise) && raises == 1 && mark.load() == d::kBoostNone);
    // A worker raises itself for a pipeline asked for before it took it.
    const auto p = pending("pixel", "asked before taken");
    CHECK(!d::boost_on_pop(lock, mark, *p, raise) && raises == 1);
    p->asked.store(2);
    CHECK(d::boost_on_pop(lock, mark, *p, raise) && raises == 2 && mark.load() == d::kBoostRaised);
  }
  {
    // A waiter raises the worker making its pipeline, and leaves one that
    // finished it or gave it up.
    std::array<std::mutex, 4> locks;
    std::array<std::atomic<u8>, 4> marks{};
    const auto p = pending("pixel", "waited for");
    std::vector<usize> raised;
    const auto raise = [&](usize i) {
      raised.push_back(i);
      return true;
    };
    CHECK(!d::boost_maker_in(*p, locks, marks, raise));
    p->maker.store(3);
    CHECK(d::boost_maker_in(*p, locks, marks, raise) && raised == std::vector<usize>({2}));
    CHECK(!d::boost_maker_in(*p, locks, marks, raise) && raised.size() == 1);
    p->maker.store(9);
    CHECK(!d::boost_maker_in(*p, locks, marks, raise));
    p->maker.store(2);
    (void)p->made.set(nullptr);
    CHECK(!d::boost_maker_in(*p, locks, marks, raise) && raised.size() == 1);
  }
  {
    CHECK(d::can_defer_warmup(false, false, false, 1, false));
    CHECK(!d::can_defer_warmup(false, false, false, 0, false));
    CHECK(!d::can_defer_warmup(false, false, false, 1, true));
    CHECK(!d::can_defer_warmup(true, false, false, 1, false));
    CHECK(!d::can_defer_warmup(false, true, false, 1, false));
    CHECK(!d::can_defer_warmup(false, false, true, 1, false));
    // A pipeline the manifest passes over is made if a draw asks meanwhile.
    using Made = std::optional<int>;
    const auto never = []() -> std::pair<Made, bool> {
      CHECK(false);
      return {std::nullopt, false};
    };
    const auto p = pending("pixel", "warm");
    CHECK(p->needs_blob_only(false));
    CHECK(pl::manifest::warm_decision(pl::manifest::Mode::On, true, true, true) == pl::manifest::Warm::Skip);
    p->asked.store(3);
    CHECK(d::warm_or_make(true, never, [&] { return p->release_if_unasked(false); }, [] { return Made(7); }) ==
          std::optional<Made>(Made(7)));
    CHECK(!p->warmed.load());
    const auto q = pending("pixel", "warm unasked");
    CHECK(!d::warm_or_make(true, never, [&] { return q->release_if_unasked(false); }, []() -> Made {
      CHECK(false);
      return std::nullopt;
    }));
    CHECK(q->warmed.load() && q->queue_state.load() == kNotQueued);
    const auto r = pending("pixel", "on disk");
    CHECK(d::warm_or_make(
              false,
              [&]() -> std::pair<Made, bool> {
                r->asked.store(4);
                return {std::nullopt, true};
              },
              [&] { return r->release_if_unasked(false); }, [] { return Made(7); }) == std::optional<Made>(Made(7)));
    const auto no_release = [] {
      CHECK(false);
      return false;
    };
    const auto no_remake = []() -> Made {
      CHECK(false);
      return std::nullopt;
    };
    CHECK(d::warm_or_make(false, []() -> std::pair<Made, bool> { return {Made(1), false}; }, no_release, no_remake) ==
          std::optional<Made>(Made(1)));
    CHECK(d::warm_or_make(false, []() -> std::pair<Made, bool> { return {std::nullopt, false}; }, no_release,
                          no_remake) == std::optional<Made>(Made()));
    // Counted as passed over only once released.
    CHECK(d::passed_over_counted(true, true) == std::pair(true, true) &&
          d::passed_over_counted(false, true) == std::pair(true, false) &&
          d::passed_over_counted(true, false) == std::pair(false, false) &&
          d::passed_over_counted(false, false) == std::pair(false, false));
    // One kept (the world's load) is never passed over by the manifest.
    const auto w = pending("pixel", "world load");
    w->world.store(true);
    const bool kept = d::kept_under_commit_guard(w->world.load(), false);
    CHECK(!w->needs_blob_only(kept));
    for (const auto mode : {pl::manifest::Mode::Off, pl::manifest::Mode::On, pl::manifest::Mode::Verify})
      CHECK(pl::manifest::warm_decision(mode, w->needs_blob_only(kept), true, true) == pl::manifest::Warm::Normal);
    const bool pressed = d::kept_under_commit_guard(w->world.load(), true);
    CHECK(w->needs_blob_only(pressed) &&
          pl::manifest::warm_decision(pl::manifest::Mode::On, true, true, true) == pl::manifest::Warm::Skip);
  }
}

TEST(mesh_pair_requires_both_exact_sources_and_intact_outputs) {
  using namespace larp;
  namespace pair = larp::gpu::mesh_pair;
  std::array<u8, 32> a{'D','X','B','C'};
  a[24] = 32;
  auto b = a;
  b[8] = 1;
  const auto key = pair::identity(a, b);
  auto packed = pair::encode(key, b, a);
  auto decoded = pair::decode(packed, key);
  REQUIRE(decoded);
  CHECK(std::ranges::equal((*decoded)[0], b));
  CHECK(std::ranges::equal((*decoded)[1], a));
  CHECK(!pair::decode(packed, pair::identity(b, a)));
  for (usize n = 0; n < packed.size(); ++n)
    CHECK(!pair::decode(std::span(packed).first(n), key));
  packed[48] ^= 1;
  CHECK(!pair::decode(packed, key));
  b[24] = 30;
  CHECK(!pair::decode(pair::encode(key, b, a), key));
}
