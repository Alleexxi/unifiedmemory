<img src="assets/icon.svg" width="64" height="64" alt="">

# unifiedmemory

Fast emulated **unified memory** for emulators of unified-memory consoles (primary target:
Nintendo Switch 2 emulation in Eden — 12 GiB shared by CPU and GPU) running on hosts with a
separate GPU. Guest CPU threads write guest RAM directly; the library keeps a canonical GPU mirror
coherent with as little CPU↔GPU waiting as possible.

Design and roadmap: [docs/PLAN.md](docs/PLAN.md). Measuring and iterating: [docs/BENCHMARKING.md](docs/BENCHMARKING.md).

## Status (M1)

| Piece | State |
|---|---|
| Coherence protocol (CpuOnly/Shared/CpuDirty/GpuOwned/CpuStale per 4 KiB page) | ✅ |
| Lock-free write-then-mark + process-barrier drains (`FlushProcessWriteBuffers` / `membarrier`) | ✅ |
| Lazy / eager / never GPU→CPU readback, generation-checked publication | ✅ |
| 12 GiB guest reservation with lazy commit | ✅ |
| `MockDevice` (deterministic manual mode + timing model) | ✅ |
| Byte-oracle proptests, threaded stress tests, loom model | ✅ |
| `um-bench` scenarios → JSON, `cargo xtask compare`, `cargo xtask flame` | ✅ |
| Vulkan backend | M2 |
| Page-fault tracking, alias views | M3 |
| C ABI / header for Eden | M4 |

## Quick tour

```rust
use unifiedmemory::{Config, Readback, UnifiedMemory, WriteKind};
use unifiedmemory::um_device::mock::{MockConfig, MockDevice, MockGpu};

let um = UnifiedMemory::new(Config::switch2(), MockDevice::new(MockConfig::discrete_gpu(12 << 30)))?;
um.commit(0, 64 << 20)?;                       // guest kernel allocated this

// Emulated CPU (JIT): store directly, then mark (one load + branch when already dirty).
unsafe { *um.host_base().add(0x1000) = 42 };
um.mark_written(0x1000, 1);

// Emulated GPU thread: hand ranges to the GPU, record work, submit.
let mut ctx = um.begin_submit();
ctx.acquire_gpu_read(0x1000, 4096);                                   // uploads dirty pages
ctx.acquire_gpu_write(0x10_0000, 8 << 20, WriteKind::FullOverwrite, Readback::Lazy);
ctx.record(Box::new(|gpu: &mut MockGpu<'_>| gpu.fill(0x10_0000, 8 << 20, 0xFF)));
ctx.submit();

// CPU touches GPU-written memory: read back on demand.
let mut px = [0u8; 4];
um.read(0x10_0000, &mut px);
```

## Workspace

```
crates/um-core        bitmaps, page runs, shared-memory copies (no OS deps; loom-checked)
crates/um-os          guest reservation/commit, process-wide barrier
crates/um-device      Device trait + MockDevice
crates/unifiedmemory  the protocol + public API
crates/um-bench       scenario benchmarks → JSON
xtask                 bench / compare / flame / report / micro / ci
```

## Commands

```sh
cargo test --workspace                                   # unit + oracle + stress tests
cargo xtask bench --save my-change                       # scenario benches → bench-results/my-change.json
cargo xtask compare baseline my-change                   # noise-aware diff, regressions first
cargo xtask flame sparse_random --quick                  # samply profile + text hot-spot table
cargo xtask micro handoff                                # criterion micro benches
cargo xtask ci                                           # fmt + clippy + tests
```
