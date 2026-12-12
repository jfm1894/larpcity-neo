#include "larp/pipeline/cache.h"

#include <map>
#include <memory>
#include <mutex>
#include <system_error>

#include "larp/core/config.h"
#include "larp/core/hash.h"
#include "larp/core/log.h"
#include "larp/core/prof.h"

namespace larp::pipeline {

namespace {

// The conversions under way in this process, by the path they write: callers
// that miss on one path at once convert it once (the Rust's `Flight`). Hits
// never come here.
struct Flights {
  std::mutex mutex;
  std::map<Path, std::shared_ptr<std::mutex>> active;
};
Flights& flights() {
  static Flights all;
  return all;
}

class Flight {
 public:
  explicit Flight(const Path& path) : path_(path) {
    const std::lock_guard held(flights().mutex);
    std::shared_ptr<std::mutex>& slot = flights().active[path];
    if (!slot) slot = std::make_shared<std::mutex>();
    lock_ = slot;
  }
  ~Flight() {
    const std::lock_guard held(flights().mutex);
    // Our share goes under the registry's lock: otherwise two leaving
    // callers could both see another one left and neither remove the entry.
    lock_.reset();
    const auto it = flights().active.find(path_);
    if (it != flights().active.end() && it->second.use_count() == 1) flights().active.erase(it);
  }
  Flight(const Flight&) = delete;
  Flight& operator=(const Flight&) = delete;
  [[nodiscard]] std::mutex& lock() noexcept { return *lock_; }

 private:
  // (a copy: the caller's `return path` moves its own away before this leaves)
  const Path path_;
  std::shared_ptr<std::mutex> lock_;
};

}  // namespace

namespace detail {
bool in_flight(const Path& path) {
  const std::lock_guard held(flights().mutex);
  return flights().active.contains(path);
}
}  // namespace detail

CacheKey CacheKey::of(const Converter& c, std::span<const u8> input) noexcept {
  Blake3 h;
  const auto id = c.id();
  h.update(id.data(), id.size());
  const u8 zero = 0;
  h.pod(zero);
  const u32 v = c.version();  // little-endian on every target we build for
  h.pod(v);
  h.update(input);
  return CacheKey{h.finish256()};
}

std::string CacheKey::hex() const {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string s(64, '0');
  for (usize i = 0; i < 32; ++i) {
    s[2 * i] = kDigits[hash[i] >> 4];
    s[2 * i + 1] = kDigits[hash[i] & 15];
  }
  return s;
}

Result<Cache> Cache::open(Path root) noexcept {
  LARP_TRY(ensure_outside_repo(root));
  std::error_code ec;
  std::filesystem::create_directories(root, ec);
  if (ec) return err(Errc::Io, ec.value());
  return Cache(std::move(root));
}

Path Cache::path_for(const CacheKey& key) const {
  const std::string h = key.hex();
  return root_ / h.substr(0, 2) / h.substr(2);
}

Result<Path> Cache::get_or_convert(const Converter& c, std::span<const u8> input) const noexcept {
  Path path;
  {
    LARP_ZONE("cache: look up");
    path = path_for(CacheKey::of(c, input));
    std::error_code ec;
    if (std::filesystem::is_regular_file(path, ec)) return path;
  }
  // Hits skip the registry; only misses on this path at the same time wait
  // for each other, and all but the first find the file.
  Flight flight(path);
  const std::lock_guard converting(flight.lock());
  {
    std::error_code ec;
    if (std::filesystem::is_regular_file(path, ec)) return path;
  }
  auto out = c.convert(input);
  if (!out) {
    // (Debug, as the Rust says nothing here: the caller says why, and a program that does not translate may have a
    // replacement that is used in its place.)
    LARP_LOG(Debug, "pipeline", "converter failed", log_arg("converter", c.id()), log_arg("version", c.version()));
    return std::unexpected(out.error());
  }
  LARP_ZONE("cache: write");
  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  if (ec) return err(Errc::Io, ec.value());
  // (the temporary file's name is this process's and thread's and it is
  // made anew, so one a crashed process left is no obstacle: the Rust's
  // retry on AlreadyExists has nothing to do here)
  if (const auto written = write_file_atomic(path, *out); !written) {
    // Another process may have published the same key while this one
    // converted (and hold the file open): the file is there, a hit.
    if (std::filesystem::is_regular_file(path, ec)) return path;
    return std::unexpected(written.error());
  }
  return path;
}

}  // namespace larp::pipeline
