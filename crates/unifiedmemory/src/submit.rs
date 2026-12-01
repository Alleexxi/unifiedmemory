//! The GPU-side handoff sequencer: uploads, GPU write acquisition, submission.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use parking_lot::MutexGuard;
use um_core::bitmap::{for_each_bit, word_masks};
use um_core::runs::{PageRun, RunBuilder};
use um_core::shared_copy;
use um_device::{Batch, Device, DownloadCopy, StagingRegion, TimelineValue, UploadCopy};

use crate::resolve::EagerReadback;
use crate::stats::add;
use crate::token::{SubmitToken, TokenState};
use crate::{Readback, UnifiedMemory, WriteKind};

const STAGING_ALIGN: u64 = 256;

/// Upload staging ring over the device's persistently mapped staging memory.
pub(crate) struct UploadRing {
    base: *mut u8,
    size: u64,
    /// Monotonic byte positions; `head - tail` bytes are in use.
    head: u64,
    tail: u64,
    /// `(end position, value)` of submitted batches still reading the ring.
    inflight: VecDeque<(u64, TimelineValue)>,
    batch_start: u64,
    pub high_water: u64,
}

impl UploadRing {
    fn reclaim(&mut self, completed: TimelineValue) {
        while let Some(&(end, v)) = self.inflight.front() {
            if v > completed {
                break;
            }
            self.tail = end;
            self.inflight.pop_front();
        }
        if self.inflight.is_empty() && self.head == self.batch_start {
            // Ring idle: restart at 0 to keep big allocations contiguous.
            self.tail = self.head;
        }
    }

    fn try_alloc(&mut self, len: u64) -> Option<usize> {
        let len = len.div_ceil(STAGING_ALIGN) * STAGING_ALIGN;
        debug_assert!(len <= self.size);
        let pos = self.head % self.size;
        let pad = if pos + len > self.size { self.size - pos } else { 0 };
        if self.head + pad + len - self.tail > self.size {
            return None;
        }
        self.head += pad;
        let off = (self.head % self.size) as usize;
        self.head += len;
        self.high_water = self.high_water.max(self.head - self.tail);
        Some(off)
    }

    fn seal(&mut self, value: TimelineValue) {
        if self.head > self.batch_start {
            self.inflight.push_back((self.head, value));
        }
        self.batch_start = self.head;
    }
}

pub(crate) struct SubmitShared {
    pub ring: UploadRing,
}

// SAFETY: the ring's base pointer refers to device staging memory that outlives the instance.
unsafe impl Send for SubmitShared {}

impl SubmitShared {
    pub fn new(st: StagingRegion) -> Self {
        Self {
            ring: UploadRing {
                base: st.ptr,
                size: st.len as u64 / STAGING_ALIGN * STAGING_ALIGN,
                head: 0,
                tail: 0,
                inflight: VecDeque::new(),
                batch_start: 0,
                high_water: 0,
            },
        }
    }
}

/// Records one GPU submission. Created by [`UnifiedMemory::begin_submit`].
///
/// Call order per submission: any number of `acquire_gpu_read` / `acquire_gpu_write` /
/// `record`, then `submit`. Uploads always execute before the recorded work; eager readbacks
/// after it.
///
/// Dropping a context without `submit`:
/// * if work was recorded, everything is submitted (the work may write what was acquired);
/// * if no work was recorded (e.g. the emulator skipped a draw), GPU write acquisitions are
///   rolled back — pages return to CPU ownership, discarded CPU-dirty data is re-marked dirty —
///   and only the uploads are submitted.
pub struct SubmitContext<'a, D: Device> {
    um: &'a UnifiedMemory<D>,
    shared: MutexGuard<'a, SubmitShared>,
    batch: Batch<D::Work>,
    token: Arc<SubmitToken>,
    eager_ranges: Vec<(usize, usize)>,
    runs: Vec<PageRun>,
    work_recorded: bool,
    /// Per cluster word: pages this context made GPU-owned that were not GPU-owned before.
    rollback_owned: Vec<(usize, u64)>,
    /// Per cluster word: `(dirty bits discarded by FullOverwrite, pages newly marked mirrored)`.
    rollback_discard: Vec<(usize, u64, u64)>,
}

/// Where an acquired range lives on the GPU. The mirror is canonical: mirror offset == guest
/// address (Vulkan backend: chunk buffer + offset, M2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuSpan {
    pub guest_addr: u64,
    pub len: u64,
}

impl<'a, D: Device> SubmitContext<'a, D> {
    pub(crate) fn new(um: &'a UnifiedMemory<D>) -> Self {
        Self {
            um,
            shared: um.submit.lock(),
            batch: Batch::default(),
            token: Arc::new(SubmitToken::new()),
            eager_ranges: Vec::new(),
            runs: Vec::new(),
            work_recorded: false,
            rollback_owned: Vec::new(),
            rollback_discard: Vec::new(),
        }
    }

    /// Makes `[addr, addr+len)` valid in the GPU mirror for reading by this submission.
    pub fn acquire_gpu_read(&mut self, addr: u64, len: u64) -> GpuSpan {
        assert!(self.um.geo.check_range(addr, len), "guest range out of bounds");
        let (a, b) = self.um.geo.page_span(addr, len);
        self.upload_range(a, b);
        GpuSpan { guest_addr: addr, len }
    }

    /// Declares that this submission's work may write `[addr, addr+len)`. Must be called before
    /// recording that work. CPU access to the range traps (explicit mode: `acquire_cpu`) until
    /// the data is read back according to `readback`.
    pub fn acquire_gpu_write(&mut self, addr: u64, len: u64, kind: WriteKind, readback: Readback) -> GpuSpan {
        let um = self.um;
        assert!(um.geo.check_range(addr, len), "guest range out of bounds");
        let (a, b) = um.geo.page_span(addr, len);
        if a == b {
            return GpuSpan { guest_addr: addr, len };
        }
        match kind {
            WriteKind::Partial => self.upload_range(a, b),
            WriteKind::FullOverwrite => {
                let (f0, f1) = um.geo.full_page_span(addr, len);
                let (f0, f1) = (f0.clamp(a, b), f1.clamp(a, b).max(f0.clamp(a, b)));
                // Partially covered edge pages still need the CPU's bytes.
                if a < f0 {
                    self.upload_range(a, f0);
                }
                if f1 < b {
                    self.upload_range(f1, b);
                }
                self.discard_full_pages(f0, f1);
            }
        }
        add(&um.stats.gpu_write_acquires, 1);
        for (wi, m) in word_masks(a, b) {
            let c = &um.clusters[wi];
            let mut st = c.state.lock();
            for_each_bit(wi, m, |p| {
                um.gens[p].fetch_add(1, Ordering::AcqRel);
            });
            if readback != Readback::Never {
                let newly = m & !um.gpu_owned.load_word(wi);
                if newly != 0 {
                    self.rollback_owned.push((wi, newly));
                }
            }
            match readback {
                Readback::Lazy => {
                    um.gpu_owned.or_word(wi, m);
                    um.eager.andnot_word(wi, m);
                    um.cpu_stale.andnot_word(wi, m);
                }
                Readback::Eager => {
                    um.gpu_owned.or_word(wi, m);
                    um.eager.or_word(wi, m);
                    um.cpu_stale.andnot_word(wi, m);
                }
                Readback::Never => {
                    // Already GPU-owned pages stay owned (an earlier write still needs readback;
                    // that readback will include this write too).
                    let owned = um.gpu_owned.load_word(wi) & m;
                    um.cpu_stale.or_word(wi, m & !owned);
                }
            }
            if readback == Readback::Never {
                // Pages that stay GPU-owned (from an earlier write) now also wait for this batch.
                let owned = um.gpu_owned.load_word(wi) & m;
                if owned != 0 {
                    st.set_writer(owned, &self.token);
                }
            } else {
                st.set_writer(m, &self.token);
            }
        }
        if readback == Readback::Eager {
            match self.eager_ranges.last_mut() {
                Some(r) if r.1 == a => r.1 = b,
                _ => self.eager_ranges.push((a, b)),
            }
        }
        GpuSpan { guest_addr: addr, len }
    }

    /// Records the emulator's GPU work (executes after this submission's uploads).
    pub fn record(&mut self, work: D::Work) {
        self.work_recorded = true;
        self.batch.work.push(work);
    }

    /// Submits uploads + work (+ eager downloads). Returns the timeline value.
    pub fn submit(mut self) -> TimelineValue {
        self.submit_inner()
    }

    fn submit_inner(&mut self) -> TimelineValue {
        let um = self.um;
        let ps = um.geo.page_size();
        for (a, b) in std::mem::take(&mut self.eager_ranges) {
            let len = ((b - a) as u64 * ps) as usize;
            let (id, ptr) = um.device.alloc_readback(len);
            self.batch.downloads.push(DownloadCopy {
                readback: id,
                readback_offset: 0,
                guest_offset: um.geo.page_addr(a),
                len,
            });
            let gens = (a..b).map(|p| um.gens[p].load(Ordering::Acquire)).collect();
            let e = Arc::new(EagerReadback::new(self.token.clone(), id, ptr, a, b, gens, um.readbacks_to_free.clone()));
            let (c0, c1) = um.geo.cluster_span(a, b);
            for c in c0..c1 {
                um.clusters[c].state.lock().eager.push(e.clone());
            }
            um.eager_pending.lock().push(e);
        }
        let batch = std::mem::take(&mut self.batch);
        let v = um.submit_batch(batch);
        self.shared.ring.seal(v);
        let token = std::mem::replace(&mut self.token, Arc::new(SubmitToken::new()));
        token.resolve(TokenState::Submitted(v));
        add(&um.stats.submits, 1);
        v
    }

    /// Upload CPU-dirty / never-mirrored pages of `[a, b)` that the GPU does not own.
    fn upload_range(&mut self, a: usize, b: usize) {
        let um = self.um;
        if a >= b {
            return;
        }
        let t0 = Instant::now();
        let mut builder = RunBuilder::with_buffer(um.cfg.upload_gap_pages, std::mem::take(&mut self.runs));
        let mut pages = 0u64;
        let bridge = |x: usize, y: usize| !um.gpu_owned.any(x, y) && !um.cpu_stale.any(x, y);
        for (wi, m) in word_masks(a, b) {
            let c = &um.clusters[wi];
            let _st = c.state.lock();
            let owned = um.gpu_owned.load_word(wi) & m;
            let claimed = um.dirty.claim_word(wi, m & !owned);
            let missing = !um.mirrored.load_word(wi) & m & !owned;
            let need = claimed | missing;
            if need == 0 {
                continue;
            }
            um.mirrored.or_word(wi, need);
            um.cpu_stale.andnot_word(wi, need);
            for_each_bit(wi, need, |p| {
                um.gens[p].fetch_add(1, Ordering::AcqRel);
            });
            pages += need.count_ones() as u64;
            builder.push_word(wi, need, bridge);
        }
        let runs = builder.finish();
        if runs.is_empty() {
            self.runs = runs;
            return;
        }
        add(&um.stats.drains, 1);
        if um.mark_mode.drain_needs_process_barrier() {
            let tb = Instant::now();
            um.barrier.execute();
            add(&um.stats.barriers, 1);
            add(&um.stats.barrier_ns, tb.elapsed().as_nanos() as u64);
        }
        let max = um.cfg.max_copy_bytes as u64;
        for r in &runs {
            let mut addr = um.geo.page_addr(r.first);
            let end = um.geo.page_addr(r.last);
            while addr < end {
                let n = (end - addr).min(max);
                let off = self.alloc_staging(n);
                let ring = &self.shared.ring;
                // SAFETY: `off..off+n` lies inside the staging region and is not referenced by
                // any in-flight batch; the guest range is in bounds.
                unsafe {
                    shared_copy::copy_from_shared(
                        ring.base.add(off),
                        um.host_base().add(addr as usize),
                        n as usize,
                        um.cfg.copy_method,
                    )
                };
                self.batch.uploads.push(UploadCopy { staging_offset: off, guest_offset: addr, len: n as usize });
                add(&um.stats.upload_regions, 1);
                addr += n;
            }
        }
        add(&um.stats.pages_uploaded, pages);
        add(&um.stats.upload_bytes, um.runs_bytes(&runs) as u64);
        add(&um.stats.drain_ns, t0.elapsed().as_nanos() as u64);
        self.runs = runs;
    }

    /// Fully overwritten pages: CPU-dirty data is dead, skip the upload.
    fn discard_full_pages(&mut self, a: usize, b: usize) {
        let um = self.um;
        for (wi, m) in word_masks(a, b) {
            let _st = um.clusters[wi].state.lock();
            let owned = um.gpu_owned.load_word(wi) & m;
            let claimed = um.dirty.claim_word(wi, m & !owned);
            add(&um.stats.pages_discarded, claimed.count_ones() as u64);
            let newly_mirrored = m & !um.mirrored.load_word(wi);
            um.mirrored.or_word(wi, m);
            if claimed | newly_mirrored != 0 {
                self.rollback_discard.push((wi, claimed, newly_mirrored));
            }
        }
    }

    /// Undo GPU write acquisitions of a context that is dropped without recorded work.
    fn rollback_writes(&mut self) {
        let um = self.um;
        for (wi, newly) in std::mem::take(&mut self.rollback_owned) {
            let mut st = um.clusters[wi].state.lock();
            // Only pages whose writer is still this context (no later acquisition in it changed
            // that) — the GPU never wrote them, so RAM is authoritative again.
            let mine = st.writers.iter().filter(|(_, t)| Arc::ptr_eq(t, &self.token)).fold(0, |a, (m, _)| a | m);
            let back = newly & mine;
            st.clear_writer(back);
            um.gpu_owned.andnot_word(wi, back);
            um.eager.andnot_word(wi, back);
            for_each_bit(wi, back, |p| {
                um.gens[p].fetch_add(1, Ordering::AcqRel);
            });
            um.clusters[wi].cv.notify_all();
        }
        for (wi, discarded, newly_mirrored) in std::mem::take(&mut self.rollback_discard) {
            let _st = um.clusters[wi].state.lock();
            // The mirror never received these bytes: re-upload on the next GPU access.
            um.dirty.restore(wi, discarded);
            um.mirrored.andnot_word(wi, newly_mirrored & !discarded);
        }
        self.eager_ranges.clear();
    }

    fn alloc_staging(&mut self, len: u64) -> usize {
        let um = self.um;
        loop {
            let ring = &mut self.shared.ring;
            ring.reclaim(um.device.completed());
            if let Some(off) = ring.try_alloc(len) {
                return off;
            }
            if let Some(&(_, v)) = ring.inflight.front() {
                let t0 = Instant::now();
                um.device.wait(v);
                add(&um.stats.staging_wait_ns, t0.elapsed().as_nanos() as u64);
                continue;
            }
            // The ring is full of this (unsubmitted) batch's uploads: submit them on their own.
            // Order is preserved — uploads always precede this batch's work.
            let uploads = std::mem::take(&mut self.batch.uploads);
            let v = um.submit_batch(Batch { uploads, work: Vec::new(), downloads: Vec::new() });
            self.shared.ring.seal(v);
            add(&um.stats.staging_flushes, 1);
        }
    }
}

impl<D: Device> Drop for SubmitContext<'_, D> {
    fn drop(&mut self) {
        if self.token.peek() != TokenState::Pending {
            return;
        }
        if !self.work_recorded {
            self.rollback_writes();
        }
        if !self.batch.is_empty() || !self.eager_ranges.is_empty() || Arc::strong_count(&self.token) > 1 {
            self.submit_inner();
        }
    }
}

impl<D: Device> UnifiedMemory<D> {
    pub(crate) fn submit_batch(&self, batch: Batch<D::Work>) -> TimelineValue {
        let v = self.device.submit(batch);
        self.last_submitted.fetch_max(v, Ordering::AcqRel);
        v
    }
}
