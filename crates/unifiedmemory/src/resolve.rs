//! GPU → CPU: making GPU-owned pages CPU-visible (lazy and eager readback).
//!
//! Publication rule (PLAN §1b): a readback result for page `p` is copied into guest RAM only
//! under `p`'s cluster lock, and only if `p` is still GPU-owned **and** its generation equals the
//! one sampled when the readback was scheduled. A stale or duplicate readback therefore can never
//! overwrite newer CPU data or reopen a page a newer GPU write has claimed.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use parking_lot::Mutex;
use um_core::bitmap::{for_each_bit, word_masks};
use um_core::runs::RunBuilder;
use um_core::shared_copy;
use um_device::{Batch, Device, DownloadCopy, ReadbackId};

use crate::stats::add;
use crate::token::{SubmitToken, TokenState};
use crate::{ClusterState, UnifiedMemory};

/// A download scheduled in the same submission as the GPU write (`Readback::Eager`).
pub(crate) struct EagerReadback {
    pub token: Arc<SubmitToken>,
    pub id: ReadbackId,
    ptr: *const u8,
    pub first: usize,
    pub last: usize,
    gens: Box<[u32]>,
    pub applied: AtomicBool,
    free: Arc<Mutex<Vec<ReadbackId>>>,
}

// SAFETY: `ptr` points to device readback memory that lives until `free_readback`, which only
// happens after this struct is dropped (see Drop).
unsafe impl Send for EagerReadback {}
unsafe impl Sync for EagerReadback {}

impl EagerReadback {
    pub fn new(
        token: Arc<SubmitToken>,
        id: ReadbackId,
        ptr: *const u8,
        first: usize,
        last: usize,
        gens: Box<[u32]>,
        free: Arc<Mutex<Vec<ReadbackId>>>,
    ) -> Self {
        Self { token, id, ptr, first, last, gens, applied: AtomicBool::new(false), free }
    }
}

impl Drop for EagerReadback {
    fn drop(&mut self) {
        self.free.lock().push(self.id);
    }
}

/// Bits of cluster `wi` that fall in page range `[first, last)`.
fn cluster_mask(wi: usize, first: usize, last: usize) -> u64 {
    let lo = first.max(wi * 64);
    let hi = last.min(wi * 64 + 64);
    if lo >= hi {
        return 0;
    }
    let n = hi - lo;
    (if n == 64 { u64::MAX } else { (1u64 << n) - 1 }) << (lo - wi * 64)
}

impl<D: Device> UnifiedMemory<D> {
    /// Makes `[addr, addr+len)` CPU-accessible: GPU-owned pages are read back (or picked up
    /// from a completed eager readback). Cheap when nothing in the range is GPU-owned.
    ///
    /// Explicit-mode contract: call before CPU reads/writes of memory the GPU may own. The
    /// caller must not race this with `acquire_gpu_write` of the same range (guest-level sync).
    #[inline]
    pub fn acquire_cpu(&self, addr: u64, len: u64) {
        let (a, b) = self.geo.page_span(addr, len);
        if self.gpu_owned.any(a, b) {
            self.acquire_cpu_slow(a, b);
        }
    }

    #[cold]
    fn acquire_cpu_slow(&self, a: usize, b: usize) {
        for (wi, m) in word_masks(a, b) {
            if self.gpu_owned.load_word(wi) & m != 0 {
                self.resolve_cluster(wi, m);
            }
        }
    }

    fn resolve_cluster(&self, wi: usize, m: u64) {
        let c = &self.clusters[wi];
        let ps = self.geo.page_size() as usize;
        loop {
            let mut st = c.state.lock();
            let owned = self.gpu_owned.load_word(wi) & m;
            if owned == 0 {
                return;
            }
            if st.resolving & owned != 0 {
                let t0 = Instant::now();
                c.cv.wait(&mut st);
                add(&self.stats.cpu_wait_resolver_ns, t0.elapsed().as_nanos() as u64);
                continue;
            }
            // Wait for unsubmitted writers *before* claiming anything: a claimed page blocks
            // other threads, and the submitting thread may be one of them (deadlock).
            if let Some(w) = st.pending_writer_of(owned) {
                drop(st);
                let t0 = Instant::now();
                w.wait_submitted();
                add(&self.stats.cpu_wait_unsubmitted_ns, t0.elapsed().as_nanos() as u64);
                continue;
            }
            st.eager.retain(|e| !e.applied.load(Ordering::Acquire));

            // 1. A pending eager readback covers some of these pages: wait for it and apply.
            let eager_bits = self.eager.load_word(wi) & owned;
            if eager_bits != 0 {
                let lo = wi * 64 + eager_bits.trailing_zeros() as usize;
                if let Some(e) = st.eager.iter().find(|e| e.first <= lo && lo < e.last).cloned() {
                    let claim = owned & cluster_mask(wi, e.first, e.last);
                    st.resolving |= claim;
                    drop(st);
                    let t0 = Instant::now();
                    // Writers of `owned` are all submitted (checked above), so this never blocks.
                    if let Some(v) = e.token.wait_submitted() {
                        self.device.wait(v);
                        self.apply_eager(&e);
                    }
                    add(&self.stats.cpu_wait_readback_ns, t0.elapsed().as_nanos() as u64);
                    let mut st = c.state.lock();
                    st.resolving &= !claim;
                    st.eager.retain(|x| !Arc::ptr_eq(x, &e));
                    c.cv.notify_all();
                    continue;
                }
            }

            // 2. Lazy readback of the owned pages in range. All their writers are submitted and
            // the queue is in order, so a download submitted now executes after them.
            debug_assert!(!st.writers_of(owned).is_empty(), "GPU-owned page without a writer token");
            let mut snap = Vec::with_capacity(owned.count_ones() as usize);
            for_each_bit(wi, owned, |p| snap.push((p, self.gens[p].load(Ordering::Acquire))));
            st.resolving |= owned;
            drop(st);
            let t1 = Instant::now();
            let mut rb = RunBuilder::new(0);
            rb.push_word(wi, owned, |_, _| false);
            let runs = rb.finish();
            let total = snap.len() * ps;
            let (id, ptr) = self.device.alloc_readback(total);
            let mut downloads = Vec::with_capacity(runs.len());
            let mut off = 0;
            for r in &runs {
                let len = r.len() * ps;
                downloads.push(DownloadCopy {
                    readback: id,
                    readback_offset: off,
                    guest_offset: self.geo.page_addr(r.first),
                    len,
                });
                off += len;
            }
            let v = self.submit_batch(Batch { uploads: Vec::new(), work: Vec::new(), downloads });
            self.device.wait(v);
            add(&self.stats.cpu_wait_readback_ns, t1.elapsed().as_nanos() as u64);

            let mut st = c.state.lock();
            let mut published = 0u64;
            // `snap` is ascending and so is the readback layout.
            for (i, &(p, g)) in snap.iter().enumerate() {
                if self.gpu_owned.test(p) && self.gens[p].load(Ordering::Acquire) == g {
                    // SAFETY: readback holds `total` bytes, page p is in the mapping.
                    unsafe { shared_copy::copy_to_shared(self.page_ptr(p), ptr.add(i * ps), ps, self.cfg.copy_method) };
                    published |= 1u64 << (p & 63);
                }
            }
            self.publish_cpu_visible(&mut st, wi, published);
            st.resolving &= !owned;
            c.cv.notify_all();
            drop(st);
            self.device.free_readback(id);
            add(&self.stats.lazy_readbacks, 1);
            add(&self.stats.lazy_pages, published.count_ones() as u64);
            add(&self.stats.stale_readback_pages, snap.len() as u64 - published.count_ones() as u64);
            add(&self.stats.download_bytes, total as u64);
        }
    }

    /// Pages `bits` of cluster `wi` now hold the GPU's data in RAM. Caller holds the lock.
    fn publish_cpu_visible(&self, st: &mut ClusterState, wi: usize, bits: u64) {
        st.clear_writer(bits);
        // Order: RAM bytes were written before the bits clear (AcqRel RMW), so a CPU thread that
        // observes the page as not owned also observes the data.
        self.dirty.andnot_word(wi, bits); // racy CPU writes to GPU-owned pages lose (guest race)
        self.eager.andnot_word(wi, bits);
        self.gpu_owned.andnot_word(wi, bits);
    }

    /// Copies a completed eager readback into RAM (pages that are still current only).
    fn apply_eager(&self, e: &Arc<EagerReadback>) {
        if e.applied.swap(true, Ordering::AcqRel) {
            return;
        }
        let ps = self.geo.page_size() as usize;
        let mut pages = 0u64;
        for (wi, m) in word_masks(e.first, e.last) {
            let c = &self.clusters[wi];
            let mut st = c.state.lock();
            let cand = self.gpu_owned.load_word(wi) & self.eager.load_word(wi) & m;
            let mut published = 0u64;
            for_each_bit(wi, cand, |p| {
                let i = p - e.first;
                if self.gens[p].load(Ordering::Acquire) == e.gens[i] {
                    // SAFETY: the readback holds (last-first) pages; the batch has completed.
                    unsafe {
                        shared_copy::copy_to_shared(self.page_ptr(p), e.ptr.add(i * ps), ps, self.cfg.copy_method)
                    };
                    published |= 1u64 << (p & 63);
                }
            });
            self.publish_cpu_visible(&mut st, wi, published);
            pages += published.count_ones() as u64;
            st.eager.retain(|x| !Arc::ptr_eq(x, e));
            c.cv.notify_all();
        }
        add(&self.stats.eager_pages, pages);
        add(&self.stats.download_bytes, ((e.last - e.first) * ps) as u64);
    }

    /// Housekeeping, call regularly (e.g. once per frame) from any thread: applies completed
    /// eager readbacks to RAM without blocking, and frees readback buffers.
    pub fn poll(&self) {
        let completed = self.device.completed();
        let done: Vec<Arc<EagerReadback>> = {
            let mut pending = self.eager_pending.lock();
            let mut done = Vec::new();
            pending.retain(|e| {
                let ready = match e.token.peek() {
                    TokenState::Submitted(v) => v <= completed,
                    TokenState::Cancelled => true,
                    TokenState::Pending => false,
                };
                if ready {
                    done.push(e.clone());
                }
                !ready && !e.applied.load(Ordering::Acquire)
            });
            done
        };
        for e in &done {
            if matches!(e.token.peek(), TokenState::Submitted(_)) {
                self.apply_eager(e);
            }
        }
        drop(done);
        let ids: Vec<ReadbackId> = std::mem::take(&mut *self.readbacks_to_free.lock());
        for id in ids {
            self.device.free_readback(id);
        }
    }
}
