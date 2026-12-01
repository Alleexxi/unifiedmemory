# Benchmarking & the optimisation loop

The library is meant to be improved iteratively from measurements. This is the loop:

```sh
cargo xtask bench --save base          # 1. baseline (3 runs per scenario, ~1-2 min)
# ... change something ...
cargo xtask bench --save try1          # 2. measure the change
cargo xtask compare base try1          # 3. noise-aware diff (regressions sorted first)
cargo xtask flame <scenario> --quick   # 4. where does the time go? (text table + samply GUI)
cargo xtask micro <filter>             # 5. isolate a primitive with criterion
cargo test --workspace                 # 6. never trade correctness: oracle + stress must stay green
```

## What is measured

**Primary metric: waiting.** Every scenario reports how long the CPU side and the GPU side block
on each other, by cause:

| metric | meaning |
|---|---|
| `wait_gpu_*` | emulator thread blocked on frame N-2 completing (GPU too slow / bubbles) |
| `cpu_readback_*` | CPU blocked reading GPU-written memory |
| `handoff_*` | GPU thread time spent in `acquire_*` + `submit` (claim, barrier, snapshot copy) |
| `lib.cpu_wait_readback` | library-internal: time CPU threads waited for downloads |
| `lib.cpu_wait_unsubmitted` | CPU waited for a GPU writer that was not yet submitted |
| `lib.cpu_wait_resolver` | CPU waited for another thread's readback of the same cluster |
| `lib.staging_wait` | submitter waited for staging ring space |
| `lib.*` counters | uploads, regions, drains, barriers, readbacks per frame (explain the result) |
| `gpu.busy_us_per_frame` | mock GPU busy time (copies + work + modelled latency/bandwidth) |

Each metric has a direction: `↓` lower is better, `↑` higher is better, unmarked = informational.
`compare` only flags a change when it exceeds both `--threshold` (default 5 %) and the
run-to-run spread of either result.

## Scenarios (`um-bench --list`)

| name | models |
|---|---|
| `stream_vb` | CPU rewrites 4 MiB/frame of vertex/uniform data with 64 B stores; GPU reads it |
| `sparse_random` | N CPU threads (`--writers`, default 8) random 8 B writes over 1 GiB; GPU reads 16 random 256 KiB windows per 1 ms frame |
| `rt_readback/{lazy,eager,never}` | GPU renders an 8 MiB target per frame; CPU reads 64 KiB of the previous one |

All scenarios use a 12 GiB lazily committed guest (Switch 2) and a mock discrete GPU
(24 GB/s copies, 15 µs per submission). Useful knobs: `--quick`, `--runs N`,
`--mark-mode barrier|fenced|unconditional`, `--gap PAGES`, `--copy rep|atomic`, `--writers N`.

## JSON schema (v1)

`bench-results/NAME.json`:

```json
{
  "schema": 1, "created_unix": 0,
  "git": {"commit": "abc1234", "dirty": false},
  "host": {"os": "windows", "cpu": "...", "threads": 32},
  "config": {"quick": false, "runs": 3, "mark_mode": "Barrier", "barrier": "...", "...": "..."},
  "scenarios": [
    {"name": "stream_vb", "params": {"...": "..."},
     "summary": {"frame_p99_us": {"median": 0, "min": 0, "max": 0, "spread_pct": 0,
                                   "unit": "us", "better": "lower", "samples": [0, 0, 0]}}}
  ]
}
```

## Profiling

`cargo xtask flame <scenario> [--quick] [--top N]` builds `um-bench` with full debug info in
`target/flame`, records with [samply](https://github.com/mstange/samply) (ETW on Windows, perf
events on Linux) and prints self/inclusive tables per thread group (`um-bench.exe` = emulated
GPU thread, `cpu-writer` = guest CPU threads, `um-mock-gpu` = the mock device). Open the full
flame graph with `samply load profiles/<scenario>.json`. `cargo xtask report <profile.json>`
re-prints the table.

## Noise control

* Close heavy apps; plug in laptops; prefer the "High performance" power plan.
* Compare results from the same machine and build profile only (`config` + `host` are recorded).
* Use `--runs 5` for small effects; `spread_pct` shows run-to-run noise per metric.
* The scenario numbers include the mock GPU thread competing for cores; micro benches
  (`cargo xtask micro`) isolate primitives.

## Findings log

Record notable results here (newest first) so later iterations know what was tried.

* **Noise (2026-12-01).** With 3 runs, `stream_vb` metrics spread 18–40 % on the dev box, and
  quick runs differ systematically from full runs. Compare like with like (`compare` warns on
  config mismatch); use `--runs 5` for decisions; the mock GPU thread spins and competes for
  cores, so close other heavy processes.
* **M1 baseline (2026-12-01, 9950X3D, Win11)** saved as `bench-results/baseline-m1.json`.
  * Isolated drain of a dirty window (`handoff/acquire_read_dirty`) costs 5–11 GB/s: 21–47 µs
    per 256 KiB, 0.4–0.7 ms per 4 MiB. It is bound by the guest→staging snapshot copy and is
    the dominant GPU-thread cost.
  * `sparse_random` with 8 random-DRAM writers slows the drain to ~1 GB/s, because the
    writers' read-for-ownership traffic competes with the snapshot. The drain cost scales
    with writer count (1 writer → 1.2 ms per 4 MiB).
  * Candidates: a smaller L3-resident staging ring, a parallel snapshot, GPU DMA straight
    from guest RAM (host-pointer import), and batching the barrier per submit instead of per
    acquire (16 → 1 barrier per frame).
  * `rt_readback/lazy`: the CPU waits ~370 µs because the download queues behind the next
    frame's GPU work on the in-order queue.
  * `rt_readback/eager`: removes that wait (3 µs), but downloads the whole 8 MiB target per
    frame. Candidates: a transfer-queue readback, a range-predicted eager readback.
  * Process barrier: ~2 µs idle and ~18 µs with 8 busy threads (`FlushProcessWriteBuffers`).
