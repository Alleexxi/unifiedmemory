# unifiedmemory — agent notes

Emulated unified memory for a Switch 2 emulator (Eden, C++/Vulkan, 12 GiB guest). Read
`docs/PLAN.md` §1 (coherence protocol) before touching `crates/unifiedmemory/src/{submit,resolve}.rs`
or `crates/um-core/src/bitmap.rs`.

## Rules

* Correctness gates (must stay green): `cargo test --workspace`,
  `cargo test --release -p unifiedmemory --test concurrency`, and the loom model
  (`RUSTFLAGS="--cfg loom" cargo test -p um-core --release loom --target-dir target/loom`).
* When you change protocol code, prove the tests can catch the bug you are guarding against
  (inject the bug, watch a test fail, revert).
* Performance claims need numbers: `cargo xtask bench --save X` + `cargo xtask compare base X`.
  Log notable findings in `docs/BENCHMARKING.md` → "Findings log".
* Guest memory is shared with other threads: never form `&[u8]`/`&mut [u8]` over it and never
  `memcpy` it — use `um_core::shared_copy`.
* The writer hot path (`mark_written`, `AtomicBitmap::mark`) must stay a load + branch in the
  already-dirty case: no locks, no counters, no hardware fences in `MarkMode::Barrier`.
* Waits (device, token, condvar) never happen while holding a cluster lock.

## Commands

`cargo xtask ci` · `cargo xtask bench [--quick] --save NAME` · `cargo xtask compare A B` ·
`cargo xtask flame SCENARIO --quick` · `cargo xtask micro FILTER`. On Windows samply uses ETW;
run `xtask flame` from PowerShell if the Bash tool mangles paths.
