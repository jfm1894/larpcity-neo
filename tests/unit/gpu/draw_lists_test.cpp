// draw.rs's lists of a table's view slots (gpu/draw_lists.h, gpu-draw-6a):
// a list built, found standing, owing work after a count moved, and taken
// again after a staged slot may have moved; read_entry's answers without a
// staged record. Through the templates with a stand-in of what they ask. The
// refdiff mode gpu-draw-lists runs them against the Rust's lines.
#include <array>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/draw_lists.h"

using namespace larp;
namespace dr = larp::gpu::draw;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Fake {
  std::string said;
  std::array<std::array<u64, 4>, 8> records{};
  u32 put_at = 0;
  std::optional<u32> lasts_read;

  u64 writes(u32) { return 0; }
  std::optional<u32> entries(const dr::Described&, std::vector<u32>& out) {
    // Entries 0 and 2 (SRV, UAV) of a table of 3.
    out.push_back(0);
    out.push_back(2 | dr::kTableUav << dr::kTableClassShift);
    return 3;
  }
  std::array<u64, 4> record(u64 h) { return records[h / 32]; }
  std::optional<u32> bytes_word(u64) { return std::nullopt; }
  std::optional<dr::Entry> list_entry(std::optional<u32>, u64 h, dr::ViewKind, bool read,
                                      std::optional<std::pair<dr::Own, u32>>) {
    said += std::format(" e{}{}", h / 32, read ? "r" : "");
    return dr::Entry{static_cast<u32>(0x100 + h / 32), true, dr::Lasts::Counts, dr::Own::None};
  }
  std::optional<dr::Lasts> read_entry(std::optional<u32>, u32 word, u64, dr::ViewKind) {
    said += std::format(" r{:x}", word);
    return dr::Lasts::Counts;
  }
  std::optional<std::pair<usize, u64>> put(std::span<const u32> words) {
    said += std::format(" put{}", words.size());
    put_at += 64;
    return std::pair<usize, u64>{1, put_at};
  }
  void add(u32, u64) {}
};

}  // namespace

TEST(draw_lists_stand) {
  Fake f;
  dr::Built built;
  dr::StandAt s;
  s.part = 1;
  s.list = 2;
  s.live = 3;
  s.heap_key = 4;
  s.table = 0;
  s.described = dr::Described{dr::Described::Kind::Transient, 9};
  s.in_heap = 8;
  s.title_null = 0x3ff;
  const std::array<std::optional<shader::ResourceType>, 1> named{shader::ResourceType::Srv};
  const std::array<u64, 1> bits{1};
  const dr::Reads reads{named, bits, {}};
  // Built: every entry's word taken, the null slot between, put once; both owed.
  CK(dr::stand_by(f, s, reads, built));
  CK(f.said == " e0r e2 put3");
  CK(built.made && built.count == 3 && built.owed == 2);
  CK(built.words == std::vector<u32>{0x100, 0x3ff, 0x102});
  // Standing: the entry the stage reads is worked, the other stays owed.
  f.said.clear();
  CK(dr::stand_by(f, s, reads, built));
  CK(f.said == " r100" && built.owed == 1);
  // A staged slot may have moved: every entry taken again; the words stand, nothing put.
  f.said.clear();
  s.now.moved = 1;
  CK(dr::stand_by(f, s, reads, built));
  CK(f.said == " e0r e2" && built.counts.moved == 1 && built.offset == 64);
  // Another host list: built anew.
  f.said.clear();
  s.list = 5;
  CK(dr::stand_by(f, s, reads, built));
  CK(f.said == " e0r e2 put3" && built.list == 5 && built.offset == 128);
}

namespace {

struct ReadFake {
  std::string said;
  std::optional<int> staged_record(u64) {
    said += " sr";
    return std::nullopt;
  }
  struct Q {
    u32 index;
    bool texture;
  };
  struct T {
    u32 index() const { return 0; }
    int view() const { return 0; }
  };
  std::optional<Q> quick(int) { return std::nullopt; }
  std::optional<usize> numbered(u32) { return std::nullopt; }
  std::optional<T> find(int) { return std::nullopt; }
  std::optional<dr::Steady> readable_taken(const dr::HostList*, dr::ViewKind, const T&) { return std::nullopt; }
  std::optional<int> view(u64 h) {
    said += " vw";
    return h == 0 ? std::nullopt : std::optional<int>(static_cast<int>(h));
  }
  bool is_constant(int v) const { return v == 32; }
  std::optional<dr::Steady> readable(const dr::HostList*, dr::ViewKind, int) {
    said += " rb";
    return dr::Steady{dr::Steady::Kind::Object, false};
  }
};
struct NoSeen {
  struct N {
    bool test(usize) const { return false; }
  } named;
  std::optional<dr::Lasts> ready(const dr::HostList*, usize, dr::ViewKind, bool) { return std::nullopt; }
  void made_ready(const dr::HostList*, usize, dr::Steady) {}
};

}  // namespace

TEST(draw_lists_read_entry) {
  ReadFake a;
  NoSeen seen;
  // Past the heap's end: nothing asked.
  CK(dr::read_entry_by(a, seen, nullptr, std::nullopt, 0, 64, dr::ViewKind::Srv) == dr::Lasts::List);
  CK(a.said.empty());
  // No view, a constant view: stands with the list; a view: readable's answer.
  CK(dr::read_entry_by(a, seen, nullptr, 1u, 0, 0, dr::ViewKind::Srv) == dr::Lasts::List);
  CK(dr::read_entry_by(a, seen, nullptr, 1u, 0, 32, dr::ViewKind::Cbv) == dr::Lasts::List);
  CK(dr::read_entry_by(a, seen, nullptr, 1u, 0, 64, dr::ViewKind::Srv) == dr::Lasts::Opening);
  CK(a.said == " sr vw sr vw sr vw rb");
  CK(dr::entries_to(100, 0) == 4 && dr::entries_to(0, 64) == 0 && dr::entries_to(96, 32) == 2);
}

// Neo patch 0008 (upstream #3844, draw.rs's names_the_same_tests): a list is
// built from the list before only if the layout names the same entries and
// the list before has a record for each, and its words and places are a
// whole build's for the table.
namespace {
u32 entry(u32 k, u32 cls) { return k | cls << dr::kTableClassShift; }
constexpr u32 kSrv = dr::kTableSrv;
constexpr u32 kUav = dr::kTableUav;
constexpr u32 kCbv = 2;
constexpr u32 kOwed = u32{1} << 29;  // draw.rs's OWED: another bit than the shape's
}  // namespace

TEST(draw_lists_the_same_entries_with_a_record_each_carry) {
  const std::array<u32, 4> now{entry(0, kSrv), entry(1, kSrv), entry(4, kUav), entry(7, kCbv)};
  // (The list before keeps its entries' other bits: they are not the shape.)
  const std::array<u32, 4> before{entry(0, kSrv) | kOwed, entry(1, kSrv), entry(4, kUav) | u32{1} << 30,
                                  entry(7, kCbv)};
  CK(dr::names_the_same(now, before, 4));
  CK(dr::names_the_same({}, {}, 0));
}

TEST(draw_lists_another_index_class_or_length_does_not_carry) {
  const std::array<u32, 2> now{entry(0, kSrv), entry(1, kSrv)};
  CK(!dr::names_the_same(now, std::array<u32, 2>{entry(0, kSrv), entry(2, kSrv)}, 2));
  CK(!dr::names_the_same(now, std::array<u32, 2>{entry(0, kSrv), entry(1, kUav)}, 2));
  CK(!dr::names_the_same(now, std::array<u32, 1>{entry(0, kSrv)}, 2));
}

// Issue 3844: seven entries and seven before them, with six records, was
// built from the list before and wrote a seventh record.
TEST(draw_lists_a_list_before_short_of_records_does_not_carry) {
  std::vector<u32> now;
  for (u32 k = 0; k < 7; ++k) now.push_back(entry(k, kSrv));
  CK(!dr::names_the_same(now, now, 6));
  CK(!dr::names_the_same(now, now, 8));
  CK(dr::names_the_same(now, now, 7));
}

// The words and the places are read and written by an entry's index in the
// same build: a list before whose sizes are not a whole build's for the
// table does not carry either.
TEST(draw_lists_words_or_places_of_another_size_do_not_carry) {
  CK(dr::sized_for(7, 7, 7));
  CK(dr::sized_for(0, 1, 1));
  CK(!dr::sized_for(7, 6, 6));
  CK(!dr::sized_for(7, 8, 8));
  CK(!dr::sized_for(7, 7, 6));
  CK(!dr::sized_for(0, 0, 0));
}

// Through stand: a list before short of a record is built whole (every entry
// taken and put again, not carried), and short_before is told its sizes.
namespace {
struct ShortFake : Fake {
  std::string told;
  void short_before(usize n_entries, usize n_records, usize n_words, usize n_at, u32 count) {
    told += std::format("{}/{}/{}/{}/{}", n_entries, n_records, n_words, n_at, count);
  }
};
}  // namespace

TEST(draw_lists_stand_builds_whole_from_a_list_short_of_records) {
  ShortFake f;
  dr::Built built;
  dr::StandAt s;
  s.part = 1;
  s.list = 2;
  s.live = 3;
  s.heap_key = 4;
  s.described = dr::Described{dr::Described::Kind::Transient, 9};
  s.in_heap = 8;
  s.title_null = 0x3ff;
  const std::array<std::optional<shader::ResourceType>, 1> named{shader::ResourceType::Srv};
  const std::array<u64, 1> bits{1};
  const dr::Reads reads{named, bits, {}};
  CK(dr::stand_by(f, s, reads, built));
  CK(built.made && built.records.size() == 2 && f.told.empty());
  // A new fill (set_table): built from the list before, nothing told.
  built.prior = built.made;
  built.made = false;
  f.said.clear();
  CK(dr::stand_by(f, s, reads, built));
  CK(f.told.empty() && built.made);
  // Again with a record gone: built whole, told 2 entries, 1 record, 3 words and places of a table of 3.
  built.prior = built.made;
  built.made = false;
  built.records.pop_back();
  f.said.clear();
  CK(dr::stand_by(f, s, reads, built));
  CK(f.told == "2/1/3/3/3");
  CK(f.said == " e0r e2 put3" && built.records.size() == 2 && built.words.size() == 3);
  // A word gone: built whole too.
  built.prior = built.made;
  built.made = false;
  built.words.pop_back();
  f.told.clear();
  f.said.clear();
  CK(dr::stand_by(f, s, reads, built));
  CK(f.told == "2/2/2/3/3" && f.said == " e0r e2 put3" && built.words.size() == 3);
}
