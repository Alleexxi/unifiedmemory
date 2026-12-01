# unifiedmemory — plan (v3)

Goal: a Rust library (with a C ABI) that gives emulators of unified-memory hardware — primary
target: **Nintendo Switch 2 emulation in Eden** (12 GiB LPDDR5X shared by 8× A78C CPU cores and an
NVIDIA T239/Ampere GPU), 4 KiB pages — a **fast, coherent view of guest
memory on both the host CPU and a host Vulkan GPU**, without the CPU and GPU threads
constantly waiting on each other.

Measurability is a hard requirement: every design choice must be benchmarkable, and the repo
ships the tooling (micro benches, scenario runner, trace replay, flamegraphs, Tracy timelines,
regression compare) to iterate on it.

Changelog v1→v2 (after two independent reviews): ownership/handoff protocol is now the core of the
design; dirty-bit race fixed via write-then-mark + asymmetric barrier; GPU-write ranges are
protected *before* submit, not after; canonical GPU mirror replaces per-buffer regions; zero-copy
host import demoted to an optional spike; graphics-queue copies are the baseline; M1 scope
tightened; "wait time by cause" is the primary benchmark metric.

Changelog v2→v3 (protocol review): single per-queue handoff sequencer; ownership locks held
across alias copy + publication + protection (stale resolvers can no longer corrupt RAM);
generation-tagged claims; atomic bitmap + atomic memcpy (no language-level data races); masked
edge-word clears; fallback marking mode where the OS barrier coverage is uncertain; library-tracked
GPU-side hazards with per-queue timeline tokens; `CpuStale` state for `Never` mode; CPU leases.

## Decisions (from the user)

| Topic | Decision |
|---|---|
| GPU side | Real host GPU; guest GPU commands are translated by the emulator |
| GPU API | Vulkan (`ash`); `Device` trait so a deterministic `MockDevice` exists for tests/benches |
| CPU write detection | Both explicit marking (JIT/interpreter, inline fast path) and page-protection faults |
| Platforms | Windows x64, Linux x64 |
| C++ interop | C ABI + cbindgen header; hot path as `static inline` header functions |
| Memory ownership | Library reserves/allocates guest memory |
| GPU→CPU visibility | Per region: lazy (default), eager (at fence), never (perf hack) |
| Size | 12 GiB guest (Switch 2), 4 KiB tracking pages (runtime-configurable) |
| Consumer | Eden (yuzu-derived C++ emulator, dynarmic JIT with fastmem, Vulkan renderer) |

Dev hardware: Ryzen 9 9950X3D, **RTX 5080** (discrete, ReBAR) + **Radeon iGPU** (UMA). Every
GPU benchmark runs on both; UMA is our "real unified memory" reference point.

## Why existing implementations stall (what we design against)

1. Coarse sync: `vkQueueWaitIdle` / waiting on the newest fence before any CPU access.
2. A global lock around the buffer cache on every CPU write.
3. One `VirtualProtect`/`mprotect` per page (syscall + TLB shootdown each).
4. Whole-buffer re-uploads when one page changed; no range coalescing.
5. Eager readback of every GPU write "just in case".
6. Wrong residency: GPU-hot data read over PCIe, or CPU-hot data copied to VRAM every frame.

## 1. Coherence protocol (the core)

Model it as a two-cache coherence protocol (CPU view = guest RAM in system memory, GPU view =
canonical GPU mirror). Per page:

| State | CPU view | GPU mirror | CPU access | Meaning |
|---|---|---|---|---|
| `CpuOnly` | valid | none | RW | GPU never touched it; zero tracking cost |
| `Shared` | valid | valid | RW (fault mode: RO) | clean on both sides |
| `CpuDirty` | newer | stale | RW | upload needed before next GPU read |
| `GpuOwned(gen, tok)` | stale | newer @ token | **none** (`PROT_NONE`) or explicit lease | readback needed before CPU access |
| `CpuStale(gen)` | stale, accepted | newer | RW | `Never` readback policy: CPU keeps old bytes; generation still bumped |

### 1.0 Ground rules
- **Single handoff sequencer.** All GPU-side handoffs (`acquire_gpu_read`, `acquire_gpu_write`,
  submit, cancel) go through a `SubmitContext`, one per host queue, called in submission order.
  Ownership classification → dirty claim → snapshot → command recording → queue submit is
  serialized per overlapping range; claims are tagged with the ownership generation they were made
  under, and a failure restores only claims whose generation is still current.
- **Slow-path ownership locks** (striped per page cluster) cover every state transition,
  protection change, alias-view copy and publication. Waits (GPU completion, copy completion)
  always happen **outside** the lock; after waking, re-check state + generation under the lock.
- **Language-level memory model.** The bitmap is `AtomicU64` everywhere (relaxed loads, no plain
  loads); the C header uses `_Atomic`/`__atomic` builtins. Guest bytes are copied by the library
  only with an "atomic memcpy" (per-word relaxed atomics or an inline-asm `rep movsb`, opaque to the
  compiler), never `ptr::copy`/`memcpy` racing with stores. JIT-emitted guest stores are machine
  code, outside any language model.
- **Guarantee, stated precisely:** a guest store whose *complete store-and-mark operation*
  happens-before the guest's GPU submit is visible to that submit. A store racing with the submit
  is guaranteed to be uploaded at a later handoff (its bit stays set), with no promise about which
  bytes the racing submit saw — as on the real hardware.

### 1a. CPU → GPU (upload)
- **Writer (hot path), write-then-mark:** `store data; compiler_fence; if relaxed_load(word) & m == 0
  { fetch_or(word, m) }` — no hardware fence in the common case.
- **Drain (in the SubmitContext):**
  1. Claim: `swap(word, 0)` for whole words, **masked `fetch_and`** at partial edge words.
  2. **Process-wide asymmetric barrier** — `membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED)` (Linux;
     registered at init, documented for descheduled/migrating threads) / `FlushProcessWriteBuffers`
     (Windows; documented for processors in the process affinity — we verify coverage across
     affinity/processor-group changes). Makes any store whose writer saw the bit still set visible
     before the copy. A few µs per *drain*, amortised per submission.
  3. Snapshot claimed pages to private staging (atomic memcpy); compiler fences order 1→2→3.
- **Fallback marking mode** (config + automatic when barrier coverage can't be guaranteed):
  unconditional `lock or`, or `mfence` before the test. Benchmarked against the default.
- **Partial / read-modify-write GPU access to a CpuDirty or not-yet-mirrored page:** revoke CPU
  writes, barrier, upload the authoritative CPU page first. A declared full-page overwrite skips it.
- **Fault mode:** drains and faults share the ownership lock for every overlapping page. The drain
  holds it through claim → successful re-protect → snapshot; the fault handler marks **before**
  granting write access. A write in the claim→protect window therefore lands in this snapshot.
  The explicit process barrier is kept (TLB-shootdown semantics only guarantee translation
  visibility, not ordering of earlier user stores).
- loom models writer/drain/fault interleavings with the barrier as a SeqCst fence on all threads
  (that validates the protocol, not the OS barrier — the OS barrier gets a dedicated stress test).

### 1b. GPU writes → CPU (readback) — arm before submit
- `acquire_gpu_write(range)` happens **before** the submit that can write it: under the ownership
  lock pages move to `GpuOwned(gen+1, token)` and (lazy mode) the primary view becomes
  `PROT_NONE` *now*. Pages the lock confirms are already protected skip the syscall (render
  targets every frame cost nothing).
- **Resolver:** on CPU fault, one resolver per (cluster, gen) is elected; others futex-wait and
  recheck. Resolver: wait for the writer token (outside lock) → schedule mirror→staging copy with a
  transfer→host dependency → wait for *that copy* (outside lock) → invalidate non-coherent staging →
  **take the ownership lock, re-check gen; only if unchanged:** copy staging → RAM via alias view,
  publish `Shared`, unprotect. A stale resolver (newer gen exists) discards its data — it can
  never overwrite RAM.
- Armed submissions must be able to submit or cancel independently of any fault waiter (the
  SubmitContext never waits on a fault). Cancel / device loss wake waiters with a configurable
  policy (zero-fill + continue, or abort).
- **Explicit mode:** `acquire_cpu(range, Read|Write) -> CpuLease`; the lease keeps the range
  CPU-owned until dropped (or the caller guarantees serialization).
- **Cross-page instructions:** a guest op straddling a CpuDirty and a GpuOwned page faults on the
  second page; `REP` stores may have committed earlier iterations — fine, they are restartable and
  the first page's mark stands. Guest atomics that must be indivisible across pages acquire the
  full footprint first.
- **Eager mode:** the worker resolves when the token signals; CPU access still traps until done.
  **Never mode:** pages become `CpuStale(gen)` — CPU-writable, not readback'd, generation bumped so
  derived caches still observe the GPU write.

### 1c. Canonical GPU mirror
- One GPU-side mirror of guest memory: device-local chunks (e.g. 64 MiB, allocated on first use)
  or one sparse-bound buffer (spike). Guest address → `(VkBuffer, offset)` is arithmetic; buffer
  device addresses are available too.
- **GPU-side hazards are tracked by the library:** per page cluster, last writer token and readers
  since that write (readbacks count as readers). `acquire_gpu_read/write` returns (or records into
  a supplied command buffer) the needed dependency: a scoped pipeline barrier on the same queue, a
  semaphore wait across queues, plus queue-family ownership transfer for exclusive buffers.
  Tokens are `(queue, timeline value)` per queue, so an unrelated higher value on another queue
  can never satisfy a wait.
- A GPU read of `GpuOwned` data needs only that GPU-side dependency — no CPU readback, no host wait.
- Derived resources (textures needing detiling, format conversion, …) live in the emulator's own
  caches; the library exposes per-page **generation counters** (bumped by CPU uploads *and* GPU
  writes, including `Never` mode) with a cheap "changed since gen G?" range query.

## 2. Components

```
 crates/
   um-core/        page state, bitmaps, generations, coalescing, drain protocol (no OS deps; Miri+loom)
   um-os/          reservation, alias views, batched protection, fault dispatch, process barrier
   um-device/      Device trait + MockDevice (manually advanced completions, bandwidth/latency model)
   um-vulkan/      ash backend: mirror chunks, staging ring, timeline sync, readback
   unifiedmemory/  facade + public Rust API
   um-capi/        extern "C" + cbindgen header + C/C++ example
   um-bench/       scenario runner, trace record/replay, JSON output
   um-model/       reference model + proptest oracle (dev-only)
 xtask/            bench / compare / flame / headers
```

### um-os details
- **Windows:** two `VirtualAlloc2` placeholders replaced (`MEM_REPLACE_PLACEHOLDER`) by views of
  one paging-file section via `MapViewOfFile3` (Win10 1803+). Benchmark `SEC_COMMIT` vs
  `SEC_RESERVE` + incremental commit (commit-charge budget for 16 GiB). VEH handles owned access
  violations only. `MEM_WRITE_WATCH` works only for private `VirtualAlloc` memory → separate
  benchmark-only tracker, not compatible with the alias view.
- **Linux:** `memfd_create` + `ftruncate`, mapped twice `MAP_SHARED`, `MAP_FIXED` only over our own
  reservations. Fault entry primarily via the emulator's existing SIGSEGV dispatcher
  (`um_handle_fault(addr, is_write)`), optional own `sigaction` with chaining + per-thread
  alt stacks. Watch `vm.max_map_count` (fragmented `mprotect` splits VMAs) — keep protection runs
  coarse. userfaultfd-WP on memfd needs kernel ≥ 5.19 (runtime-probed, write-only — not usable
  for lazy reads) → spike only.
- `protect_ranges(&[Range], Prot)`: sort, merge, one syscall per run.

### Hot-path data structures (start simple, alternatives must win a benchmark)
- Flat atomic bitmaps (16 GiB → 512 KiB each). One 64-byte line covers 2 MiB of guest RAM.
- Per-page `u32` generation (bumped on CPU-dirty→upload and GPU-write publication).
- Candidates for later, benchmark-gated: summary level (monotonic within an epoch), per-thread
  bounded range logs with overflow fallback, clean-gap merging (only where source bytes are
  authoritative — never across `GpuOwned` pages).
- JIT sequence (x64) for single-page stores: page/word/mask arithmetic, aligned `test` + branch,
  `lock or` on miss; cross-page stores out of line.

### Vulkan baseline (um-vulkan)
- Guest RAM stays in system memory. GPU mirror = device-local chunks.
- Uploads: persistently-mapped staging ring, reclaimed by copy completion; backpressure; high-water
  tracking; non-coherent atom alignment. Copies recorded on the **emulator's graphics queue**
  before the first consumer with a transfer→consumer barrier. Dedicated transfer queue is a
  benchmarked alternative, not the default.
- Timeline semaphores everywhere; never `WaitIdle`.
- Later residency options (benchmarked on UMA and ReBAR separately): host-visible streaming
  buffers for CPU-hot data, `HOST_VISIBLE|DEVICE_LOCAL` (ReBAR) direct writes, staging-buffer
  renaming for streaming ranges. **Zero-copy `VK_EXT_external_memory_host` import of the
  shared-view guest RAM is a per-driver probe spike** (RADV rejects file-backed userptr; NVIDIA/
  Windows unknown) — must verify byte visibility, not just a successful allocation.
- Residency/readback policy starts from **caller hints**; automatic migration (with hysteresis)
  only after we collect the signals: dirty bytes per publication, GPU uses per uploaded version,
  CPU readback hit rate & time-to-first-read, wasted prefetch bytes, memory pressure.

## 3. Testing

- **Byte oracle (most important):** reference model = `Vec<u8>` CPU memory + `Vec<u8>` mirror with
  synchronous copies. proptest generates op sequences (CPU writes incl. late marks, GPU
  reads/writes, submits, completions in arbitrary order, partial overwrites, ring wrap, readbacks,
  faults) and checks bytes at every guest-visible sync point. MockDevice has manually advanced
  completions so the test controls interleavings. Same harness runs against Vulkan when available.
- loom: drain protocol, generation publication, resolver election.
- Miri: `um-core`.
- Fault-handler tests run in a subprocess.
- Vulkan tests: `--features vulkan` + `UM_VK_TESTS=1`; validation layers on (needs Vulkan SDK).

## 4. Benchmarks & profiling

**Primary metric: waiting, by cause.** Every scenario reports:
- CPU blocked time by cause (fault-readback, staging backpressure, explicit acquire, drain).
- GPU dependency bubbles on the frame critical path (upload→consumer, producer→readback).
- p50/p99/max frame time and per-handoff latency; bytes up/down; #copy regions; #faults;
  #protect syscalls; staging high-water bytes.
- GPU timing: timestamp queries read asynchronously, calibrated timestamps
  (`VK_KHR_calibrated_timestamps`) with recorded calibration error; gaps attributed via dependency
  IDs, cross-checked with forced-sync / independent-work control runs.

**Micro (criterion):** mark hot path (same word / same line / separate lines, N threads), drain
incl. barrier cost, bitmap scan at varying densities, protect batch cost, fault round trip, alias
copy, staging throughput.

**Scenarios (custom runner, `um-bench`):** `stream_vb`, `sparse_random`, `rt_readback` (M1);
later `static_tex`, `ping_pong`, `same_addr_multi_inflight`, `ring_burst`, `gpu_write_no_reader`,
`mixed_trace`.

**Trace record/replay:** versioned binary trace (thread/submission IDs, dependencies, ranges,
optional payload checksums). Replay paced (overlap realism) or unpaced (throughput).

**Reproducibility & regression loop:**
- Warmup, record CPU/GPU/driver/power plan/topology, optional core pinning, interleaved
  baseline/candidate runs on the same machine.
- Schema-versioned JSON: units, sample counts, raw run summaries, seed, commit, config.
- `cargo xtask bench --save <name>`, `cargo xtask compare <a> <b>` → concise worst-regressions
  table, flagged only if over both a practical threshold *and* measured run-to-run noise.
  Output is designed to be read by a human or an agent iterating on the code.
- `cargo xtask flame <scenario>` (samply on Windows, perf on Linux); `--features tracy` for
  timelines.

## 5. Milestones

- **M0** scaffold: workspace, CI (Win + Linux), xtask skeleton.
- **M1** ✅ (2026-12-01) core + measurement loop: guest reservation (single view), coherence state machine,
  explicit tracking + drain protocol, MockDevice, byte oracle, loom, criterion micros, `um-bench`
  with 3 scenarios, JSON, compare, working `flame` command. **Exit:** oracle green under long
  proptest runs; baseline saved.
- **M2** minimal Vulkan: mirror chunks, staging ring, graphics-queue uploads, timeline sync,
  explicit-acquire readback → first real GPU wait/latency baseline on RTX 5080 + Radeon iGPU.
- **M3** fault mode: alias views, batched protection, VEH/SIGSEGV integration, lazy + eager readback.
- **M4** C ABI + inline header + C++ example; trace recording for integration into your emulators.
- **M5+** optimisation loop, each item benchmark-gated: transfer queue, ReBAR/UMA direct residency,
  host-import spike, summary bitmaps, per-thread logs, readback predictor, write-watch / uffd-WP,
  huge pages.

### M1 notes (implementation decisions)
- Cluster = 64 pages = one bitmap word; all per-cluster transitions are word ops under the cluster lock.
- Guest RAM is reserved whole (12 GiB) and **committed lazily** (`UnifiedMemory::commit`): the dev box
  had only 7.6 GiB of free commit charge, so committing 12 GiB up front fails. Eden commits as the
  guest kernel allocates.
- Dropping a `SubmitContext` submits what it acquired (acquisitions are commitments); real
  cancellation/device-loss handling arrives with Vulkan (M2).
- First measurements and optimisation candidates: `docs/BENCHMARKING.md` → Findings log.

## Open risks

1. Asymmetric-barrier cost under heavy submit rates (many drains per frame) → batch drains per
   frame, or switch to the fallback marking mode; and `FlushProcessWriteBuffers` coverage across
   processor groups on Windows must be verified by a stress test.
2. Fault-handler coexistence with each emulator's fastmem handler (integration API covers this).
3. Commit charge for a 16 GiB paging-file section on Windows.
4. Mirror chunk granularity vs guest buffers spanning chunk boundaries (sparse buffer spike, or
   chunk-crossing copies).
