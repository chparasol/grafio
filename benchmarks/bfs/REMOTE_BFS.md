# Remote BFS page-window benchmark

The remote BFS modes keep the existing level-synchronous traversal. The new
sync and async modes use the same `kernel_frontier_window_pc`, fixed 128-thread
blocks, fixed worker-warp budget, frontier assignment, page-level API, and
neighbor expansion. Sync uses a one-task window and polls a PENDING page in
place. Async uses a fixed multi-task window (8 by default), so a warp can scan
and execute another READY task while a page is PENDING.

The old `FRONTIER_COALESCE_PTR_PC` kernel is intentionally retained as the
`blocking` legacy baseline. It reads through `bam_ptr[i]`; it is useful as the
most basic historical baseline, but is not an isolated sync-vs-async
comparison because its cache access and accounting path differ from the new
page-level kernel.

Build with:

```bash
SPDK_ROOT=/path/to/spdk GPU_ARCH=89 scripts/build_spdk_nvmf_bfs_bench.sh
```

The remote namespace must contain each complete `.dst` file (including its
16-byte header) at the byte offset recorded in the manifest. The `.col` and
`.dst` files must also be locally visible so the benchmark can read graph
metadata and optionally run CPU verification.

Use a TSV manifest with one small correctness graph and at least two large
performance graphs:

```text
# graph_basename  namespace_file_offset  source  class  verify
/data/tiny        0                      1       small  true
/data/GAP-kron    1073741824             1       large  false
/data/GAP-urand   68719476736            1       large  false
```

Columns are tab-separated. A `large` graph is rejected unless its edge-list
payload exceeds `CACHE_BYTES`. Run both remote modes with:

```bash
TRID='trtype:rdma adrfam:ipv4 traddr:10.0.0.2 trsvcid:4420 subnqn:nqn.example' \
EXPERIMENT_FILE=/path/to/bfs.tsv MODE=all CACHE_BYTES=$((512*1024*1024)) \
scripts/run_spdk_nvmf_bfs_bench.sh
```

`MODE=all` runs the legacy blocking baseline followed by the comparable sync
and async page-window modes. `MODE=sync` always uses `WINDOW=1`;
`MODE=async` accepts `WINDOW` (2-32). Both use the same `WORKER_WARPS` budget
(4096 by default) and require GPU Direct. `MODE=gpu` runs the in-memory
frontier baseline for a separately provisioned comparison.

Reported primary metrics are traversal time, TEPS, traversed edges, remote
page reads and bytes, cache hit ratio, and suspend/resume counts. Backend and
SPDK initialization finishes before the traversal CUDA event is recorded;
`backend_initialization_ms` is reported separately and is explicitly excluded
from `traversal_time_ms`.
