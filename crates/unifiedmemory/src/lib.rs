//! Emulated unified memory: one guest RAM, coherent between guest CPU threads and a host GPU.
//!
//! See `docs/PLAN.md` for the protocol. In short, per 4 KiB guest page:
//!
//! | state        | bitmaps                         | CPU view | GPU mirror |
//! |--------------|---------------------------------|----------|------------|
//! | CpuOnly      | `!mirrored`                     | valid    | none       |
//! | Shared       | `mirrored`                      | valid    | valid      |
//! | CpuDirty     | `mirrored & dirty`              | newer    | stale      |
//! | GpuOwned     | `gpu_owned` (+`eager`)          | stale    | newer      |
//! | CpuStale     | `cpu_stale` (`Readback::Never`) | stale*   | newer      |
//!
//! * CPU threads write guest memory directly and call [`UnifiedMemory::mark_written`]
//!   (write-then-mark; lock-free, usually one load + branch).
//! * The GPU thread hands ranges to the GPU through a [`SubmitContext`]; CPU-dirty pages are
//!   uploaded, GPU-written pages become GPU-owned *before* the work is submitted.
//! * CPU access to GPU-owned pages goes through [`UnifiedMemory::acquire_cpu`] (explicit mode,
//!   M1) or a page fault (M3), which performs a lazy readback — or picks up an eager one.

mod resolve;
mod stats;
mod submit;
mod token;

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64};

use parking_lot::{Condvar, Mutex};
use um_core::bitmap::{AtomicBitmap, MarkMode};
use um_core::shared_copy::{self, CopyMethod};
use um_core::{PageGeometry, PageRun};
use um_device::{Device, ReadbackId};
use um_os::{GuestMemory, ProcessBarrier};

pub use stats::StatsSnapshot;
pub use submit::GpuSpan;
pub use submit::SubmitContext;
pub use um_core;
pub use um_device;
pub use um_device::TimelineValue;
pub use um_os::BarrierKind;

use crate::resolve::EagerReadback;
use crate::stats::Stats;
use crate::submit::SubmitShared;
use crate::token::SubmitToken;

/// Fixed: one cluster = 64 pages = one bitmap word.
pub const CLUSTER_SHIFT: u32 = 6;

/// What happens to GPU-written data before the CPU may access it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Readback {
    /// Download on first CPU access (default).
    #[default]
    Lazy,
    /// Schedule the download in the same submission; CPU access waits only for completion.
    Eager,
    /// Never download: the CPU keeps its stale bytes (performance hack). Derived caches still
    /// observe the GPU write through page generations.
    Never,
}

/// How much of the acquired range the GPU write covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WriteKind {
    /// The GPU may write part of the range: CPU-dirty pages are uploaded first.
    #[default]
    Partial,
    /// The GPU overwrites every byte of the range: fully covered pages skip the upload.
    FullOverwrite,
}

#[derive(Clone, Debug)]
pub struct Config {
    /// Guest RAM size in bytes (Switch 2: 12 GiB).
    pub guest_size: u64,
    /// Tracking page size (log2). Default 12 (4 KiB).
    pub page_shift: u32,
    /// Writer-side marking mode. `None` picks [`MarkMode::Barrier`] when the OS offers a
    /// process-wide barrier, else [`MarkMode::Unconditional`].
    pub mark_mode: Option<MarkMode>,
    /// Merge upload runs separated by at most this many clean pages.
    pub upload_gap_pages: usize,
    /// Largest single staging copy (bigger runs are split).
    pub max_copy_bytes: usize,
    /// Commit the whole guest range up front. If false, the emulator commits ranges with
    /// [`UnifiedMemory::commit`] as the guest allocates memory (recommended for 12 GiB guests on
    /// Windows, where committed memory counts against the system commit limit).
    pub commit_all: bool,
    pub copy_method: CopyMethod,
}

impl Config {
    pub fn new(guest_size: u64) -> Self {
        Self {
            guest_size,
            page_shift: 12,
            mark_mode: None,
            upload_gap_pages: 1,
            max_copy_bytes: 1 << 20,
            commit_all: true,
            copy_method: CopyMethod::best(),
        }
    }

    /// Switch 2: 12 GiB, committed lazily.
    pub fn switch2() -> Self {
        Self { commit_all: false, ..Self::new(12 << 30) }
    }
}

#[derive(Debug)]
pub enum Error {
    Memory(um_os::MemoryError),
    Config(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Memory(e) => e.fmt(f),
            Error::Config(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for Error {}

pub(crate) struct ClusterState {
    /// Which batch may write which GPU-owned pages of this cluster: `(page mask, token)`,
    /// masks disjoint. Per-page tracking matters: a readback of page A must not wait for an
    /// unsubmitted batch that only writes page B.
    pub writers: Vec<(u64, Arc<SubmitToken>)>,
    /// Pages a thread is currently reading back (others needing them wait on `cv`).
    /// Per page, not per cluster: a resolver must never block an unrelated page.
    pub resolving: u64,
    /// Pending eager readbacks covering pages of this cluster.
    pub eager: Vec<Arc<EagerReadback>>,
}

impl ClusterState {
    /// `token` becomes the writer of `mask`.
    pub fn set_writer(&mut self, mask: u64, token: &Arc<SubmitToken>) {
        self.clear_writer(mask);
        match self.writers.last_mut() {
            Some((m, t)) if Arc::ptr_eq(t, token) => *m |= mask,
            _ => self.writers.push((mask, token.clone())),
        }
    }

    /// Pages in `mask` are no longer GPU-owned.
    pub fn clear_writer(&mut self, mask: u64) {
        for (m, _) in self.writers.iter_mut() {
            *m &= !mask;
        }
        self.writers.retain(|(m, _)| *m != 0);
    }

    /// Writer token of `mask` that is not yet submitted, if any.
    pub fn pending_writer_of(&self, mask: u64) -> Option<Arc<SubmitToken>> {
        self.writers
            .iter()
            .find(|(m, t)| m & mask != 0 && t.peek() == crate::token::TokenState::Pending)
            .map(|(_, t)| t.clone())
    }

    /// Writer tokens covering any page of `mask`.
    pub fn writers_of(&self, mask: u64) -> Vec<Arc<SubmitToken>> {
        self.writers.iter().filter(|(m, _)| m & mask != 0).map(|(_, t)| t.clone()).collect()
    }
}

pub(crate) struct Cluster {
    pub state: Mutex<ClusterState>,
    pub cv: Condvar,
}

/// The unified memory instance. `Sync`: share it between CPU threads and the GPU thread.
pub struct UnifiedMemory<D: Device> {
    pub(crate) geo: PageGeometry,
    pub(crate) mem: GuestMemory,
    pub(crate) cfg: Config,
    pub(crate) mark_mode: MarkMode,
    /// CPU wrote since last upload.
    pub(crate) dirty: AtomicBitmap,
    /// Mirror holds a copy of the page (at some generation).
    pub(crate) mirrored: AtomicBitmap,
    /// Mirror is newer; CPU must acquire before access.
    pub(crate) gpu_owned: AtomicBitmap,
    /// GPU-owned page with a pending eager readback.
    pub(crate) eager: AtomicBitmap,
    /// `Readback::Never` page: CPU bytes are stale by choice.
    pub(crate) cpu_stale: AtomicBitmap,
    /// Per-page content generation (bumped by uploads and GPU write acquisitions).
    pub(crate) gens: Box<[AtomicU32]>,
    pub(crate) clusters: Box<[Cluster]>,
    pub(crate) device: D,
    pub(crate) barrier: ProcessBarrier,
    pub(crate) submit: Mutex<SubmitShared>,
    pub(crate) eager_pending: Mutex<Vec<Arc<EagerReadback>>>,
    pub(crate) readbacks_to_free: Arc<Mutex<Vec<ReadbackId>>>,
    pub(crate) last_submitted: AtomicU64,
    pub(crate) stats: Stats,
}

impl<D: Device> UnifiedMemory<D> {
    pub fn new(cfg: Config, device: D) -> Result<Self, Error> {
        if cfg.page_shift < 12 {
            return Err(Error::Config("page_shift must be >= 12 (host page size)"));
        }
        let geo = PageGeometry::new(cfg.guest_size, cfg.page_shift, CLUSTER_SHIFT);
        let mem = if cfg.commit_all {
            GuestMemory::new(cfg.guest_size as usize)
        } else {
            GuestMemory::new_reserved(cfg.guest_size as usize)
        }
        .map_err(Error::Memory)?;
        let barrier = ProcessBarrier::new();
        let mark_mode =
            cfg.mark_mode.unwrap_or(if barrier.is_available() { MarkMode::Barrier } else { MarkMode::Unconditional });
        if mark_mode == MarkMode::Barrier && !barrier.is_available() {
            return Err(Error::Config("MarkMode::Barrier requires an OS process-wide barrier"));
        }
        let n = geo.num_pages();
        let staging = device.upload_staging();
        if staging.len < cfg.max_copy_bytes * 2 {
            return Err(Error::Config("device staging must be at least 2 * max_copy_bytes"));
        }
        let clusters = (0..geo.num_clusters())
            .map(|_| Cluster {
                state: Mutex::new(ClusterState { writers: Vec::new(), resolving: 0, eager: Vec::new() }),
                cv: Condvar::new(),
            })
            .collect();
        Ok(Self {
            geo,
            mem,
            mark_mode,
            dirty: AtomicBitmap::new(n),
            mirrored: AtomicBitmap::new(n),
            gpu_owned: AtomicBitmap::new(n),
            eager: AtomicBitmap::new(n),
            cpu_stale: AtomicBitmap::new(n),
            gens: (0..n).map(|_| AtomicU32::new(0)).collect(),
            clusters,
            submit: Mutex::new(SubmitShared::new(staging)),
            device,
            barrier,
            eager_pending: Mutex::new(Vec::new()),
            readbacks_to_free: Arc::new(Mutex::new(Vec::new())),
            last_submitted: AtomicU64::new(0),
            stats: Stats::default(),
            cfg,
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }
    pub fn geometry(&self) -> PageGeometry {
        self.geo
    }
    pub fn device(&self) -> &D {
        &self.device
    }
    pub fn mark_mode(&self) -> MarkMode {
        self.mark_mode
    }
    pub fn barrier_kind(&self) -> um_os::BarrierKind {
        self.barrier.kind()
    }
    pub fn stats(&self) -> StatsSnapshot {
        self.stats.snapshot()
    }

    /// Commits `[addr, addr+len)` of guest memory (no-op if already committed). Guest memory
    /// must be committed before the CPU touches it or the GPU acquires it.
    pub fn commit(&self, addr: u64, len: u64) -> Result<(), Error> {
        assert!(self.geo.check_range(addr, len), "guest range out of bounds");
        self.mem.commit(addr as usize, len as usize).map_err(Error::Memory)
    }

    /// Host address of guest address 0. Guest address `a` lives at `host_base() + a`.
    #[inline(always)]
    pub fn host_base(&self) -> *mut u8 {
        self.mem.base()
    }

    /// Pointer to the dirty bitmap words (bit `p` = page `p`), for inline marking in JIT code
    /// or the C header. Marking must follow the write-then-mark rule of [`MarkMode`].
    pub fn dirty_words(&self) -> *const std::sync::atomic::AtomicU64 {
        self.dirty.words_ptr()
    }

    /// Records that the CPU wrote `[addr, addr+len)`. Call **after** the store.
    #[inline(always)]
    pub fn mark_written(&self, addr: u64, len: u64) {
        debug_assert!(self.geo.check_range(addr, len));
        let first = (addr >> self.geo.page_shift) as usize;
        if len <= 8 && ((addr ^ (addr + len.max(1) - 1)) >> self.geo.page_shift) == 0 {
            // Single-page store: the JIT-shaped fast path.
            self.dirty.mark(first, self.mark_mode);
        } else {
            let (a, b) = self.geo.page_span(addr, len);
            self.dirty.mark_range(a, b, self.mark_mode);
        }
    }

    /// Does `[addr, addr+len)` contain GPU-owned pages (CPU must call `acquire_cpu` first)?
    #[inline]
    pub fn needs_acquire(&self, addr: u64, len: u64) -> bool {
        let (a, b) = self.geo.page_span(addr, len);
        self.gpu_owned.any(a, b)
    }

    /// Writes guest memory from the CPU side: acquire, copy, mark.
    pub fn write(&self, addr: u64, data: &[u8]) {
        let len = data.len() as u64;
        assert!(self.geo.check_range(addr, len), "guest range out of bounds");
        self.acquire_cpu(addr, len);
        // SAFETY: range checked; guest memory is shared, so use the shared-copy primitive.
        unsafe {
            shared_copy::copy_to_shared(
                self.host_base().add(addr as usize),
                data.as_ptr(),
                data.len(),
                self.cfg.copy_method,
            )
        };
        self.mark_written(addr, len);
    }

    /// Reads guest memory from the CPU side (acquires GPU-owned pages first).
    pub fn read(&self, addr: u64, out: &mut [u8]) {
        let len = out.len() as u64;
        assert!(self.geo.check_range(addr, len), "guest range out of bounds");
        self.acquire_cpu(addr, len);
        // SAFETY: range checked.
        unsafe {
            shared_copy::copy_from_shared(
                out.as_mut_ptr(),
                self.host_base().add(addr as usize),
                out.len(),
                self.cfg.copy_method,
            )
        };
    }

    /// Current generation of a page (changes whenever its content changes hands).
    pub fn page_generation(&self, page: usize) -> u32 {
        self.gens[page].load(std::sync::atomic::Ordering::Acquire)
    }

    /// Did any page in the range change generation since the caller sampled `gens`?
    /// (For derived caches such as texture caches.)
    pub fn changed_since(&self, first_page: usize, gens: &[u32]) -> bool {
        gens.iter().enumerate().any(|(i, &g)| self.page_generation(first_page + i) != g)
    }

    /// Starts recording a GPU submission. Only one context exists at a time (M1: single queue).
    pub fn begin_submit(&self) -> SubmitContext<'_, D> {
        SubmitContext::new(self)
    }

    /// Debug/test helper: page runs currently in a state bitmap.
    #[doc(hidden)]
    pub fn debug_state(&self, page: usize) -> PageDebug {
        PageDebug {
            dirty: self.dirty.test(page),
            mirrored: self.mirrored.test(page),
            gpu_owned: self.gpu_owned.test(page),
            eager: self.eager.test(page),
            cpu_stale: self.cpu_stale.test(page),
            generation: self.page_generation(page),
        }
    }

    pub(crate) fn page_ptr(&self, page: usize) -> *mut u8 {
        // SAFETY: page < num_pages, so the offset is inside the mapping.
        unsafe { self.host_base().add(self.geo.page_addr(page) as usize) }
    }

    pub(crate) fn runs_bytes(&self, runs: &[PageRun]) -> usize {
        runs.iter().map(|r| r.len() << self.geo.page_shift).sum()
    }
}

#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageDebug {
    pub dirty: bool,
    pub mirrored: bool,
    pub gpu_owned: bool,
    pub eager: bool,
    pub cpu_stale: bool,
    pub generation: u32,
}

impl<D: Device> Drop for UnifiedMemory<D> {
    fn drop(&mut self) {
        // Make sure the device is not still copying into memory we are about to free.
        let last = *self.last_submitted.get_mut();
        if last > 0 {
            self.device.wait(last);
        }
        let pending = std::mem::take(self.eager_pending.get_mut());
        drop(pending);
        for c in self.clusters.iter() {
            c.state.lock().eager.clear();
        }
        for id in self.readbacks_to_free.lock().drain(..) {
            self.device.free_readback(id);
        }
    }
}
