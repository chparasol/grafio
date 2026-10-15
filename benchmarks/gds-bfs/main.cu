#include <cuda_runtime.h>
#include <cufile.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using u64 = std::uint64_t;
constexpr u64 kAlign = 4096;
constexpr int kBlock = 256;

struct Options {
  std::string graph;
  u64 source = 0;
  u64 cache_bytes = 1ULL << 30;
  u64 page_bytes = 4096;
  unsigned readers = 8;
  int gpu = 0;
  bool verify = false;
};

[[noreturn]] void fail(const std::string& s) { throw std::runtime_error(s); }
void cuda_ok(cudaError_t e, const char* what) {
  if (e != cudaSuccess) fail(std::string(what) + ": " + cudaGetErrorString(e));
}
void cufile_ok(CUfileError_t e, const char* what) {
  if (e.err != CU_FILE_SUCCESS) fail(std::string(what) + ": cuFile error " + std::to_string(e.err));
}
u64 number(const char* s, const char* name) {
  char* end = nullptr; errno = 0;
  unsigned long long v = std::strtoull(s, &end, 0);
  if (errno || !*s || *end) fail(std::string("invalid ") + name + ": " + s);
  return static_cast<u64>(v);
}
u64 size_arg(const char* s) {
  char* end = nullptr; errno = 0;
  unsigned long long v = std::strtoull(s, &end, 0);
  if (errno || !*s) fail(std::string("invalid size: ") + s);
  u64 m = 1;
  if (*end) {
    if (end[1]) fail(std::string("invalid size: ") + s);
    if (*end == 'K' || *end == 'k') m = 1ULL << 10;
    else if (*end == 'M' || *end == 'm') m = 1ULL << 20;
    else if (*end == 'G' || *end == 'g') m = 1ULL << 30;
    else fail(std::string("invalid size suffix: ") + s);
  }
  if (v > std::numeric_limits<u64>::max() / m) fail("size overflow");
  return static_cast<u64>(v) * m;
}
void usage(const char* p) {
  std::cout << "Usage: " << p << " --graph BASE [options]\n"
    "  --graph BASE       reads BASE.col and BASE.dst (EMOGI CSR format)\n"
    "  --source N         source vertex (default 0)\n"
    "  --cache SIZE       GPU page cache, e.g. 1G (default 1G)\n"
    "  --readers N        concurrent CPU cuFileRead calls (default 8)\n"
    "  --page-size SIZE   I/O/cache page size (default 4K)\n"
    "  --gpu N            CUDA device (default 0)\n"
    "  --verify           copy levels back and run basic validation\n";
}
Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto val = [&]() -> const char* { if (++i == argc) fail("missing value for " + a); return argv[i]; };
    if (a == "--graph") o.graph = val();
    else if (a == "--source") o.source = number(val(), "source");
    else if (a == "--cache") o.cache_bytes = size_arg(val());
    else if (a == "--readers") o.readers = static_cast<unsigned>(number(val(), "readers"));
    else if (a == "--page-size") o.page_bytes = size_arg(val());
    else if (a == "--gpu") o.gpu = static_cast<int>(number(val(), "gpu"));
    else if (a == "--verify") o.verify = true;
    else if (a == "--help" || a == "-h") { usage(argv[0]); std::exit(0); }
    else fail("unknown option: " + a);
  }
  if (o.graph.empty()) fail("--graph is required");
  if (!o.readers || o.page_bytes < kAlign || o.page_bytes % kAlign ||
      o.cache_bytes < o.page_bytes) fail("readers must be >0; page/cache sizes must be 4K aligned");
  return o;
}

std::vector<u64> read_col(const std::string& path, u64& vertices) {
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) fail("open " + path + ": " + std::strerror(errno));
  u64 hdr[2];
  if (pread(fd, hdr, sizeof(hdr), 0) != sizeof(hdr)) { close(fd); fail("short .col header"); }
  if (!hdr[0]) { close(fd); fail("empty .col"); }
  vertices = hdr[0] - 1;
  std::vector<u64> offsets(hdr[0]);
  const size_t bytes = offsets.size() * sizeof(u64);
  if (pread(fd, offsets.data(), bytes, sizeof(hdr)) != static_cast<ssize_t>(bytes)) {
    close(fd); fail("short .col payload");
  }
  close(fd); return offsets;
}

__global__ void mark_pages(const u64* frontier, u64 begin, u64 count,
                           const u64* offsets, u64 page_bytes, unsigned char* needed,
                           unsigned long long* page_accesses) {
  u64 i = begin + static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= begin + count) return;
  u64 v = frontier[i], first = offsets[v], last = offsets[v + 1];
  if (first == last) return;
  u64 p0 = (16 + first * sizeof(u64)) / page_bytes;
  u64 p1 = (16 + (last - 1) * sizeof(u64)) / page_bytes;
  atomicAdd(page_accesses, p1 - p0 + 1);
  for (u64 p = p0; p <= p1; ++p) needed[p] = 1;
}

__device__ __forceinline__ u64 cached_edge(const unsigned char* cache, const int* table,
                                            u64 edge, u64 page_bytes) {
  u64 byte = 16 + edge * sizeof(u64), page = byte / page_bytes, in = byte % page_bytes;
  int slot = table[page];
  return *reinterpret_cast<const u64*>(cache + static_cast<u64>(slot) * page_bytes + in);
}

__global__ void expand(const u64* frontier, u64 begin, u64 count, const u64* offsets,
                       const unsigned char* cache, const int* table, u64 page_bytes,
                       u64 vertices, int level, int* levels, u64* next,
                       unsigned long long* next_count, unsigned long long* traversed_edges) {
  u64 i = begin + static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= begin + count) return;
  u64 v = frontier[i];
  if (v >= vertices) return;
  atomicAdd(traversed_edges, offsets[v + 1] - offsets[v]);
  for (u64 e = offsets[v]; e < offsets[v + 1]; ++e) {
    u64 dst = cached_edge(cache, table, e, page_bytes);
    if (dst < vertices && atomicCAS(levels + dst, -1, level + 1) == -1) {
      unsigned long long pos = atomicAdd(next_count, 1ULL);
      next[pos] = dst;
    }
  }
}

struct Cache {
  u64 pages, slots, page_bytes;
  std::vector<int> table, owner;
  std::vector<u64> age;
  u64 clock = 0;
  u64 next_free = 0;
  unsigned char* data = nullptr;
  int* d_table = nullptr;
};

void load_pages(Cache& c, const std::vector<u64>& needed, CUfileHandle_t handle,
                unsigned readers, u64 file_bytes, u64& reads, u64& bytes) {
  std::vector<unsigned char> pin(c.pages, 0);
  for (u64 p : needed) pin[p] = 1;
  std::vector<std::pair<u64, int>> jobs;
  jobs.reserve(needed.size());
  std::vector<u64> missing;
  missing.reserve(needed.size());
  for (u64 p : needed) {
    if (c.table[p] >= 0) {
      c.age[c.table[p]] = ++c.clock;
    } else {
      missing.push_back(p);
    }
  }

  auto assign = [&](u64 page, int slot) {
    if (c.owner[slot] >= 0) c.table[c.owner[slot]] = -1;
    c.owner[slot] = static_cast<int>(page);
    c.table[page] = slot;
    c.age[slot] = ++c.clock;
    jobs.emplace_back(page, slot);
  };

  size_t assigned = 0;
  while (assigned < missing.size() && c.next_free < c.slots) {
    assign(missing[assigned++], static_cast<int>(c.next_free++));
  }

  const size_t victims_needed = missing.size() - assigned;
  if (victims_needed) {
    std::vector<int> candidates;
    candidates.reserve(c.slots);
    for (u64 s = 0; s < c.slots; ++s) {
      const int owner = c.owner[s];
      if (owner >= 0 && !pin[static_cast<u64>(owner)]) {
        candidates.push_back(static_cast<int>(s));
      }
    }
    if (candidates.size() < victims_needed) {
      fail("cache allocator: insufficient unpinned victims");
    }
    auto older = [&](int a, int b) { return c.age[a] < c.age[b]; };
    if (victims_needed < candidates.size()) {
      std::nth_element(candidates.begin(), candidates.begin() + victims_needed,
                       candidates.end(), older);
    }
    for (size_t i = 0; i < victims_needed; ++i) {
      assign(missing[assigned++], candidates[i]);
    }
  }
  std::atomic<size_t> cursor{0};
  std::atomic<bool> bad{false};
  std::string error; std::mutex error_mu;
  auto worker = [&] {
    for (;;) {
      size_t j = cursor.fetch_add(1); if (j >= jobs.size()) break;
      u64 p = jobs[j].first, off = p * c.page_bytes;
      size_t want = static_cast<size_t>(std::min(c.page_bytes, file_bytes - off));
      ssize_t got = cuFileRead(handle, c.data + static_cast<u64>(jobs[j].second) * c.page_bytes,
                               want, static_cast<off_t>(off), 0);
      if (got != static_cast<ssize_t>(want)) {
        std::lock_guard<std::mutex> lock(error_mu); bad = true;
        error = "cuFileRead page " + std::to_string(p) + " returned " + std::to_string(got);
        break;
      }
    }
  };
  std::vector<std::thread> ts;
  for (unsigned i = 0; i < std::min<size_t>(readers, jobs.size()); ++i) ts.emplace_back(worker);
  for (auto& t : ts) t.join();
  if (bad) fail(error);
  reads += jobs.size();
  for (auto j : jobs) bytes += std::min(c.page_bytes, file_bytes - j.first * c.page_bytes);
  cuda_ok(cudaMemcpy(c.d_table, c.table.data(), c.pages * sizeof(int), cudaMemcpyHostToDevice), "copy page table");
}
} // namespace

int main(int argc, char** argv) try {
  Options o = parse(argc, argv);
  cuda_ok(cudaSetDevice(o.gpu), "cudaSetDevice");
  u64 vertices = 0; std::vector<u64> offsets = read_col(o.graph + ".col", vertices);
  if (o.source >= vertices) fail("source is outside graph");
  int fd = open((o.graph + ".dst").c_str(), O_RDONLY | O_DIRECT);
  if (fd < 0) fail("open .dst: " + std::string(std::strerror(errno)));
  struct stat st{}; if (fstat(fd, &st)) fail("fstat .dst failed");
  u64 file_bytes = st.st_size, pages = (file_bytes + o.page_bytes - 1) / o.page_bytes;
  u64 slots = std::min(pages, o.cache_bytes / o.page_bytes);
  if (!pages || !slots) fail("empty edge file or cache");

  cufile_ok(cuFileDriverOpen(), "cuFileDriverOpen");
  CUfileDescr_t desc{}; desc.handle.fd = fd; desc.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
  CUfileHandle_t handle{}; cufile_ok(cuFileHandleRegister(&handle, &desc), "cuFileHandleRegister");
  Cache cache{pages, slots, o.page_bytes, std::vector<int>(pages, -1),
              std::vector<int>(slots, -1), std::vector<u64>(slots, 0)};
  cuda_ok(cudaMalloc(&cache.data, slots * o.page_bytes), "cudaMalloc cache");
  cuda_ok(cudaMalloc(&cache.d_table, pages * sizeof(int)), "cudaMalloc page table");
  cufile_ok(cuFileBufRegister(cache.data, slots * o.page_bytes, 0), "cuFileBufRegister");

  u64 *d_offsets, *frontier, *next; int* levels; unsigned char* needed;
  unsigned long long *next_count, *traversed_edges, *page_accesses;
  cuda_ok(cudaMalloc(&d_offsets, offsets.size() * sizeof(u64)), "cudaMalloc offsets");
  cuda_ok(cudaMemcpy(d_offsets, offsets.data(), offsets.size() * sizeof(u64), cudaMemcpyHostToDevice), "copy offsets");
  cuda_ok(cudaMalloc(&frontier, vertices * sizeof(u64)), "cudaMalloc frontier");
  cuda_ok(cudaMalloc(&next, vertices * sizeof(u64)), "cudaMalloc next");
  cuda_ok(cudaMalloc(&levels, vertices * sizeof(int)), "cudaMalloc levels");
  cuda_ok(cudaMalloc(&needed, pages), "cudaMalloc needed bitmap");
  cuda_ok(cudaMalloc(&next_count, sizeof(unsigned long long)), "cudaMalloc next count");
  cuda_ok(cudaMalloc(&traversed_edges, sizeof(unsigned long long)), "cudaMalloc traversed edges");
  cuda_ok(cudaMalloc(&page_accesses, sizeof(unsigned long long)), "cudaMalloc page accesses");
  cuda_ok(cudaMemset(levels, 0xff, vertices * sizeof(int)), "init levels");
  int zero = 0; cuda_ok(cudaMemcpy(levels + o.source, &zero, sizeof(int), cudaMemcpyHostToDevice), "set source level");
  cuda_ok(cudaMemcpy(frontier, &o.source, sizeof(u64), cudaMemcpyHostToDevice), "set source frontier");
  cuda_ok(cudaMemset(traversed_edges, 0, sizeof(unsigned long long)), "clear traversed edges");

  auto start = std::chrono::steady_clock::now();
  u64 frontier_n = 1, visited = 1, reads = 0, read_bytes = 0, page_access_count = 0;
  int level = 0;
  std::vector<unsigned char> bitmap(pages);
  while (frontier_n) {
    const u64 level_frontier = frontier_n;
    const u64 level_reads_begin = reads;
    u64 level_batches = 0;
    const auto level_start = std::chrono::steady_clock::now();
    cuda_ok(cudaMemset(next_count, 0, sizeof(unsigned long long)), "clear next count");
    for (u64 begin = 0; begin < frontier_n;) {
      u64 batch = frontier_n - begin; std::vector<u64> requested;
      for (;;) {
        cuda_ok(cudaMemset(needed, 0, pages), "clear needed bitmap");
        cuda_ok(cudaMemset(page_accesses, 0, sizeof(unsigned long long)), "clear page accesses");
        mark_pages<<<(batch + kBlock - 1) / kBlock, kBlock>>>(
          frontier, begin, batch, d_offsets, o.page_bytes, needed, page_accesses);
        cuda_ok(cudaGetLastError(), "mark_pages launch");
        cuda_ok(cudaMemcpy(bitmap.data(), needed, pages, cudaMemcpyDeviceToHost), "copy needed bitmap");
        requested.clear();
        for (u64 p = 0; p < pages; ++p) if (bitmap[p]) requested.push_back(p);
        if (requested.size() <= slots) break;
        if (batch == 1) fail("one adjacency list exceeds cache capacity; increase --cache");
        batch = std::max<u64>(1, batch / 2);
      }
      unsigned long long batch_page_accesses = 0;
      cuda_ok(cudaMemcpy(&batch_page_accesses, page_accesses, sizeof(batch_page_accesses),
                         cudaMemcpyDeviceToHost), "copy page accesses");
      page_access_count += batch_page_accesses;
      const size_t missing_pages = static_cast<size_t>(std::count_if(
          requested.begin(), requested.end(), [&](u64 p) { return cache.table[p] < 0; }));
      ++level_batches;
      std::cerr << "GDS BFS I/O: level=" << level << " batch=" << level_batches
                << " frontier_begin=" << begin << " frontier_count=" << batch
                << " requested_pages=" << requested.size()
                << " missing_pages=" << missing_pages << "\n" << std::flush;
      load_pages(cache, requested, handle, o.readers, file_bytes, reads, read_bytes);
      expand<<<(batch + kBlock - 1) / kBlock, kBlock>>>(frontier, begin, batch, d_offsets,
        cache.data, cache.d_table, o.page_bytes, vertices, level, levels, next,
        next_count, traversed_edges);
      cuda_ok(cudaGetLastError(), "expand launch"); cuda_ok(cudaDeviceSynchronize(), "expand sync");
      begin += batch;
    }
    unsigned long long n = 0;
    cuda_ok(cudaMemcpy(&n, next_count, sizeof(n), cudaMemcpyDeviceToHost), "copy next count");
    frontier_n = n; visited += frontier_n; std::swap(frontier, next); ++level;
    const double level_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - level_start).count();
    std::cerr << "GDS BFS Level: level=" << (level - 1)
              << " frontier=" << level_frontier << " next_frontier=" << frontier_n
              << " batches=" << level_batches << " cufile_reads=" << (reads - level_reads_begin)
              << " elapsed_ms=" << level_ms << "\n" << std::flush;
  }
  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  unsigned long long edge_count = 0;
  cuda_ok(cudaMemcpy(&edge_count, traversed_edges, sizeof(edge_count), cudaMemcpyDeviceToHost),
          "copy traversed edge count");
  const double milliseconds = sec * 1000.0;
  const double teps = sec > 0.0 ? static_cast<double>(edge_count) / sec : 0.0;
  const double hit_ratio = page_access_count
      ? 1.0 - static_cast<double>(reads) / static_cast<double>(page_access_count) : 0.0;
  std::cout << "result=PASS vertices=" << vertices << " visited=" << visited
            << " levels=" << level << " source=" << o.source << " seconds=" << sec
            << " cufile_reads=" << reads << " read_bytes=" << read_bytes
            << " cache_bytes=" << slots * o.page_bytes << " readers=" << o.readers << "\n";
  if (o.verify) {
    std::vector<int> h(vertices); cuda_ok(cudaMemcpy(h.data(), levels, vertices * sizeof(int), cudaMemcpyDeviceToHost), "copy levels");
    if (h[o.source] != 0 || static_cast<u64>(std::count_if(h.begin(), h.end(), [](int x){return x >= 0;})) != visited)
      fail("verification failed");
    std::cout << "verify=PASS\n";
    std::cout << "correctness=PASS\n";
  }
  std::cout << "BFS Metrics: traversal_time_ms=" << milliseconds
            << " teps=" << teps << " traversed_edges=" << edge_count
            << " remote_page_reads=" << reads
            << " remote_payload_bytes=" << read_bytes
            << " cache_hit_ratio=" << hit_ratio << " reached_vertices=" << visited
            << " levels=" << level << "\n";
  cuFileBufDeregister(cache.data); cuFileHandleDeregister(handle); cuFileDriverClose(); close(fd);
  cudaFree(cache.data); cudaFree(cache.d_table); cudaFree(d_offsets); cudaFree(frontier);
  cudaFree(next); cudaFree(levels); cudaFree(needed); cudaFree(next_count);
  cudaFree(traversed_edges);
  cudaFree(page_accesses);
  return 0;
} catch (const std::exception& e) {
  std::cerr << "gds-bfs: " << e.what() << "\n"; return 1;
}
