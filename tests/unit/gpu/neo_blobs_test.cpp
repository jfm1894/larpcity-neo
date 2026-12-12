// Neo patch common/0005 (gpu/neo_blobs.h): the Rust's own tests of neo/blobs.rs, the writer raised and lowered once
// each through BlobsCalls, and the end's wait and lines. On stand-ins; the tables are put back. The refdiff mode
// gpu-neo-blobs runs these against the Rust's lines.
#include <chrono>
#include <map>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/neo_blobs.h"

using namespace larp;
namespace neo = larp::gpu::neo;
namespace blobs = larp::gpu::neo::blobs;

namespace {

std::map<std::string, std::string, std::less<>> g_env;
std::vector<std::string> g_lines;
std::vector<bool> g_priorities;

struct Fakes {
  neo::NeoCalls saved = neo::neo_calls();
  blobs::BlobsCalls saved_blobs = blobs::blobs_calls();
  Fakes() {
    g_env.clear();
    g_lines.clear();
    g_priorities.clear();
    neo::set_neo_calls(neo::NeoCalls{
        [](std::string_view name) -> std::optional<std::string> {
          const auto it = g_env.find(name);
          return it == g_env.end() ? std::nullopt : std::optional<std::string>(it->second);
        },
        [](Level, std::string_view, std::string_view text) { g_lines.emplace_back(text); }});
    blobs::set_blobs_calls(blobs::BlobsCalls{[](bool normal) { g_priorities.push_back(normal); }});
    blobs::detail::reset();
  }
  ~Fakes() {
    neo::set_neo_calls(saved);
    blobs::set_blobs_calls(saved_blobs);
    blobs::detail::reset();
  }
};

}  // namespace

TEST(gpu_neo_blobs_the_writer_is_raised_for_a_long_queue_and_lowered_once_it_is_short) {
  using blobs::kLowerAt, blobs::kRaiseAt;
  CHECK(!blobs::wants_normal(0, false, false));
  CHECK(!blobs::wants_normal(kRaiseAt - 1, false, false));
  CHECK(blobs::wants_normal(kRaiseAt, false, false));
  CHECK(blobs::wants_normal(kLowerAt + 1, true, false));
  CHECK(!blobs::wants_normal(kLowerAt, true, false));
  CHECK(blobs::wants_normal(0, false, true));
}

TEST(gpu_neo_blobs_the_flush_limit_is_a_bounded_number_of_seconds) {
  CHECK(blobs::flush_s(std::nullopt) == blobs::kFlushDefaultS);
  CHECK(blobs::flush_s(std::string_view("")) == blobs::kFlushDefaultS);
  CHECK(blobs::flush_s(std::string_view("soon")) == blobs::kFlushDefaultS);
  CHECK(blobs::flush_s(std::string_view(" 30 ")) == 30);
  CHECK(blobs::flush_s(std::string_view("0")) == 2);
  CHECK(blobs::flush_s(std::string_view("99999")) == 600);
}

TEST(gpu_neo_blobs_writer_pace_and_the_end) {
  const Fakes f;
  blobs::writer_pace(10);
  blobs::writer_pace(2000);
  blobs::writer_pace(500);
  blobs::writer_pace(64);
  CHECK((g_priorities == std::vector<bool>{true, false}));
  CHECK(blobs::end_wait(0) == blobs::kFlushDefaultS);
  blobs::writer_pace(0);  // normal to the last job at the end
  CHECK((g_priorities == std::vector<bool>{true, false, true}));
  g_env["LARP_NEO_BLOB_FLUSH_S"] = "30";
  CHECK(blobs::end_wait(7) == 30);
  CHECK(g_lines.back().ends_with("queued=7 at_most_s=30"));
  blobs::ended(3, std::chrono::milliseconds(30'500));
  CHECK(g_lines.back().ends_with("left=3 waited_s=30"));
  blobs::ended(0, std::chrono::milliseconds(250));
  CHECK(g_lines.back() == "neo pipeline blobs: every queued blob written waited_ms=250");
  const usize said = g_lines.size();
  blobs::ended(0, std::chrono::milliseconds(50));
  CHECK(g_lines.size() == said);
}

TEST(gpu_neo_blobs_off_is_the_release) {
  const Fakes f;
  g_env["LARP_NEO_BLOB_WRITER"] = "0";
  blobs::writer_pace(5000);
  CHECK(g_priorities.empty());
  CHECK(blobs::end_wait(100) == 2);
  blobs::ended(100, std::chrono::seconds(2));
  CHECK(g_lines.size() == 1);
  CHECK(g_lines[0].ends_with("on=false"));
}
