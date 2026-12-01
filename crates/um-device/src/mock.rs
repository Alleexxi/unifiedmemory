//! CPU-only device with a deterministic manual mode and a timing model.
//!
//! * [`ExecMode::Manual`]: nothing executes until a thread calls [`Device::wait`] or
//!   [`MockDevice::step`]. Tests use this to control interleavings exactly.
//! * [`ExecMode::Threaded`]: a worker thread plays the GPU, executing batches in order and
//!   spinning for the modelled duration (`batch_latency + bytes / copy_bandwidth`), so benchmark
//!   waits look like real GPU waits.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use crate::{Batch, Device, ReadbackId, StagingRegion, TimelineValue};

/// GPU work for the mock: a closure that operates on the mirror.
pub type MockWork = Box<dyn FnOnce(&mut MockGpu<'_>) + Send>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecMode {
    Manual,
    Threaded,
}

#[derive(Clone, Debug)]
pub struct MockConfig {
    pub guest_size: u64,
    pub staging_size: usize,
    pub exec: ExecMode,
    /// Bytes/second for uploads and downloads; `None` = only the real memcpy cost.
    pub copy_bandwidth: Option<f64>,
    /// Fixed cost per batch (submission + scheduling latency of a real GPU).
    pub batch_latency: Duration,
    /// Mirror allocation granularity.
    pub chunk_size: usize,
}

impl MockConfig {
    /// Deterministic config for tests.
    pub fn manual(guest_size: u64) -> Self {
        Self {
            guest_size,
            staging_size: 4 << 20,
            exec: ExecMode::Manual,
            copy_bandwidth: None,
            batch_latency: Duration::ZERO,
            chunk_size: 1 << 20,
        }
    }

    /// Roughly a discrete GPU behind PCIe 4.0 x16: ~24 GB/s copies, ~15 µs per submission.
    pub fn discrete_gpu(guest_size: u64) -> Self {
        Self {
            guest_size,
            staging_size: 64 << 20,
            exec: ExecMode::Threaded,
            copy_bandwidth: Some(24e9),
            batch_latency: Duration::from_micros(15),
            chunk_size: 64 << 20,
        }
    }
}

/// Execution statistics (GPU side).
#[derive(Default, Debug)]
pub struct MockStats {
    pub batches: AtomicU64,
    pub busy_ns: AtomicU64,
    pub upload_bytes: AtomicU64,
    pub download_bytes: AtomicU64,
    pub upload_regions: AtomicU64,
    pub download_regions: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MockStatsSnapshot {
    pub batches: u64,
    pub busy_ns: u64,
    pub upload_bytes: u64,
    pub download_bytes: u64,
    pub upload_regions: u64,
    pub download_regions: u64,
}

/// Mirror access handed to [`MockWork`] closures.
pub struct MockGpu<'a> {
    mirror: &'a mut Mirror,
}

impl MockGpu<'_> {
    pub fn read(&mut self, guest: u64, out: &mut [u8]) {
        self.mirror.read_zeroing(guest, out)
    }
    pub fn write(&mut self, guest: u64, data: &[u8]) {
        self.mirror.write(guest, data)
    }
    pub fn fill(&mut self, guest: u64, len: usize, byte: u8) {
        self.mirror.fill(guest, len, byte)
    }
    /// Cheap checksum of a mirror range (FNV-1a), for benchmarks that "consume" data.
    pub fn checksum(&mut self, guest: u64, len: usize) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        self.mirror.for_each_chunk(guest, len, |slice| {
            if let Some(s) = slice {
                for &b in s.iter().step_by(64) {
                    h = (h ^ b as u64).wrapping_mul(0x100000001b3);
                }
            }
        });
        h
    }
}

/// Lazily allocated chunked mirror. Never-written bytes read as zero.
struct Mirror {
    chunk_shift: u32,
    chunks: Vec<Option<Box<[u8]>>>,
}

impl Mirror {
    fn new(guest_size: u64, chunk_size: usize) -> Self {
        assert!(chunk_size.is_power_of_two());
        let n = guest_size.div_ceil(chunk_size as u64) as usize;
        Self { chunk_shift: chunk_size.trailing_zeros(), chunks: (0..n).map(|_| None).collect() }
    }

    fn for_each_chunk(&mut self, guest: u64, len: usize, mut f: impl FnMut(Option<&mut [u8]>)) {
        let cs = 1usize << self.chunk_shift;
        let mut addr = guest;
        let end = guest + len as u64;
        while addr < end {
            let ci = (addr >> self.chunk_shift) as usize;
            let off = (addr as usize) & (cs - 1);
            let n = (cs - off).min((end - addr) as usize);
            f(self.chunks[ci].as_deref_mut().map(|c| &mut c[off..off + n]));
            addr += n as u64;
        }
    }

    fn chunk_mut(&mut self, ci: usize) -> &mut [u8] {
        let cs = 1usize << self.chunk_shift;
        self.chunks[ci].get_or_insert_with(|| vec![0u8; cs].into_boxed_slice())
    }

    fn write(&mut self, guest: u64, data: &[u8]) {
        let cs = 1usize << self.chunk_shift;
        let mut done = 0;
        while done < data.len() {
            let addr = guest + done as u64;
            let ci = (addr >> self.chunk_shift) as usize;
            let off = (addr as usize) & (cs - 1);
            let n = (cs - off).min(data.len() - done);
            self.chunk_mut(ci)[off..off + n].copy_from_slice(&data[done..done + n]);
            done += n;
        }
    }

    /// # Safety
    /// `src..src+len` must be readable.
    unsafe fn write_from_ptr(&mut self, guest: u64, src: *const u8, len: usize) {
        // SAFETY: forwarded from the caller.
        self.write(guest, unsafe { std::slice::from_raw_parts(src, len) })
    }

    fn fill(&mut self, guest: u64, len: usize, byte: u8) {
        let cs = 1usize << self.chunk_shift;
        let mut done = 0;
        while done < len {
            let addr = guest + done as u64;
            let ci = (addr >> self.chunk_shift) as usize;
            let off = (addr as usize) & (cs - 1);
            let n = (cs - off).min(len - done);
            self.chunk_mut(ci)[off..off + n].fill(byte);
            done += n;
        }
    }

    fn read_zeroing(&mut self, guest: u64, out: &mut [u8]) {
        let cs = 1usize << self.chunk_shift;
        let mut done = 0;
        while done < out.len() {
            let addr = guest + done as u64;
            let ci = (addr >> self.chunk_shift) as usize;
            let off = (addr as usize) & (cs - 1);
            let n = (cs - off).min(out.len() - done);
            match &self.chunks[ci] {
                Some(c) => out[done..done + n].copy_from_slice(&c[off..off + n]),
                None => out[done..done + n].fill(0),
            }
            done += n;
        }
    }
}

struct Queued {
    value: TimelineValue,
    batch: Batch<MockWork>,
}

struct Readbacks {
    slots: Vec<Option<(*mut u8, usize)>>,
    free: Vec<u32>,
    /// Recycled buffers `(ptr, capacity)`; capacities are powers of two (like a driver's
    /// suballocator, so steady-state readbacks don't pay allocation + page faults).
    pool: Vec<(*mut u8, usize)>,
}

// SAFETY: raw pointers to heap buffers owned by this struct.
unsafe impl Send for Readbacks {}

struct Inner {
    cfg: MockConfig,
    staging_ptr: *mut u8,
    queue: Mutex<VecDeque<Queued>>,
    queue_cv: Condvar,
    next_value: AtomicU64,
    completed: AtomicU64,
    done_mx: Mutex<()>,
    done_cv: Condvar,
    exec: Mutex<Mirror>,
    readbacks: Mutex<Readbacks>,
    shutdown: AtomicBool,
    stats: MockStats,
}

// SAFETY: staging_ptr points to a heap buffer owned by Inner; access is coordinated by the
// library's staging ring protocol (no byte is written while a pending batch references it).
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

impl Drop for Inner {
    fn drop(&mut self) {
        // SAFETY: allocated in MockDevice::new via Box::into_raw of a boxed slice.
        unsafe { drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.staging_ptr, self.cfg.staging_size))) };
        let rb = self.readbacks.get_mut();
        let pooled = std::mem::take(&mut rb.pool);
        for (p, len) in rb.slots.drain(..).flatten().chain(pooled) {
            // SAFETY: allocated in alloc_readback.
            unsafe { drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, len))) };
        }
    }
}

impl Inner {
    /// Executes the oldest queued batch. Returns false when the queue is empty.
    fn execute_one(&self) -> bool {
        let mut mirror = self.exec.lock();
        let Some(Queued { value, batch }) = self.queue.lock().pop_front() else {
            return false;
        };
        let t0 = Instant::now();
        let mut bytes = 0u64;
        for c in &batch.uploads {
            // SAFETY: the staging ring guarantees these bytes are stable until completion.
            unsafe { mirror.write_from_ptr(c.guest_offset, self.staging_ptr.add(c.staging_offset), c.len) };
            bytes += c.len as u64;
        }
        for w in batch.work {
            w(&mut MockGpu { mirror: &mut mirror });
        }
        if !batch.downloads.is_empty() {
            let rb = self.readbacks.lock();
            for c in &batch.downloads {
                let (p, len) = rb.slots[c.readback.0 as usize].expect("download into freed readback buffer");
                assert!(c.readback_offset + c.len <= len);
                // SAFETY: readback buffer is owned by us and not read until completion.
                let out = unsafe { std::slice::from_raw_parts_mut(p.add(c.readback_offset), c.len) };
                mirror.read_zeroing(c.guest_offset, out);
                bytes += c.len as u64;
            }
        }
        // Timing model: spin until the modelled duration has elapsed.
        let mut modelled = self.cfg.batch_latency;
        if let Some(bw) = self.cfg.copy_bandwidth {
            modelled += Duration::from_secs_f64(bytes as f64 / bw);
        }
        while t0.elapsed() < modelled {
            std::hint::spin_loop();
        }
        let s = &self.stats;
        s.batches.fetch_add(1, Ordering::Relaxed);
        s.busy_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        s.upload_bytes.fetch_add(batch.uploads.iter().map(|c| c.len as u64).sum(), Ordering::Relaxed);
        s.download_bytes.fetch_add(batch.downloads.iter().map(|c| c.len as u64).sum(), Ordering::Relaxed);
        s.upload_regions.fetch_add(batch.uploads.len() as u64, Ordering::Relaxed);
        s.download_regions.fetch_add(batch.downloads.len() as u64, Ordering::Relaxed);
        drop(mirror);
        self.completed.store(value, Ordering::Release);
        let _g = self.done_mx.lock();
        self.done_cv.notify_all();
        true
    }
}

pub struct MockDevice {
    inner: Arc<Inner>,
    worker: Option<JoinHandle<()>>,
}

impl MockDevice {
    pub fn new(cfg: MockConfig) -> Self {
        let staging = vec![0u8; cfg.staging_size].into_boxed_slice();
        let staging_ptr = Box::into_raw(staging) as *mut u8;
        let inner = Arc::new(Inner {
            exec: Mutex::new(Mirror::new(cfg.guest_size, cfg.chunk_size)),
            cfg,
            staging_ptr,
            queue: Mutex::new(VecDeque::new()),
            queue_cv: Condvar::new(),
            next_value: AtomicU64::new(1),
            completed: AtomicU64::new(0),
            done_mx: Mutex::new(()),
            done_cv: Condvar::new(),
            readbacks: Mutex::new(Readbacks { slots: Vec::new(), free: Vec::new(), pool: Vec::new() }),
            shutdown: AtomicBool::new(false),
            stats: MockStats::default(),
        });
        let worker = (inner.cfg.exec == ExecMode::Threaded).then(|| {
            let inner = inner.clone();
            std::thread::Builder::new()
                .name("um-mock-gpu".into())
                .spawn(move || {
                    loop {
                        {
                            let mut q = inner.queue.lock();
                            while q.is_empty() && !inner.shutdown.load(Ordering::Acquire) {
                                inner.queue_cv.wait(&mut q);
                            }
                            if q.is_empty() {
                                return;
                            }
                        }
                        inner.execute_one();
                    }
                })
                .expect("spawn mock gpu thread")
        });
        Self { inner, worker }
    }

    pub fn config(&self) -> &MockConfig {
        &self.inner.cfg
    }

    /// Manual mode: execute one queued batch. Returns false if nothing was queued.
    pub fn step(&self) -> bool {
        self.inner.execute_one()
    }

    /// Number of submitted-but-not-executed batches.
    pub fn pending(&self) -> usize {
        self.inner.queue.lock().len()
    }

    /// Direct mirror read (tests/diagnostics). Takes the execution lock.
    pub fn read_mirror(&self, guest: u64, out: &mut [u8]) {
        self.inner.exec.lock().read_zeroing(guest, out)
    }

    pub fn stats(&self) -> MockStatsSnapshot {
        let s = &self.inner.stats;
        MockStatsSnapshot {
            batches: s.batches.load(Ordering::Relaxed),
            busy_ns: s.busy_ns.load(Ordering::Relaxed),
            upload_bytes: s.upload_bytes.load(Ordering::Relaxed),
            download_bytes: s.download_bytes.load(Ordering::Relaxed),
            upload_regions: s.upload_regions.load(Ordering::Relaxed),
            download_regions: s.download_regions.load(Ordering::Relaxed),
        }
    }
}

impl Drop for MockDevice {
    fn drop(&mut self) {
        self.inner.shutdown.store(true, Ordering::Release);
        {
            let _q = self.inner.queue.lock();
            self.inner.queue_cv.notify_all();
        }
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

impl Device for MockDevice {
    type Work = MockWork;

    fn upload_staging(&self) -> StagingRegion {
        StagingRegion { ptr: self.inner.staging_ptr, len: self.inner.cfg.staging_size }
    }

    fn alloc_readback(&self, len: usize) -> (ReadbackId, *const u8) {
        let cap = len.max(4096).next_power_of_two();
        let mut rb = self.inner.readbacks.lock();
        let p = match rb.pool.iter().position(|&(_, c)| c == cap) {
            Some(i) => rb.pool.swap_remove(i).0,
            None => Box::into_raw(vec![0u8; cap].into_boxed_slice()) as *mut u8,
        };
        let id = match rb.free.pop() {
            Some(i) => {
                rb.slots[i as usize] = Some((p, cap));
                i
            }
            None => {
                rb.slots.push(Some((p, cap)));
                (rb.slots.len() - 1) as u32
            }
        };
        (ReadbackId(id), p)
    }

    fn free_readback(&self, id: ReadbackId) {
        let mut rb = self.inner.readbacks.lock();
        if let Some(entry) = rb.slots[id.0 as usize].take() {
            rb.pool.push(entry);
            rb.free.push(id.0);
        }
    }

    fn submit(&self, batch: Batch<MockWork>) -> TimelineValue {
        let mut q = self.inner.queue.lock();
        let value = self.inner.next_value.fetch_add(1, Ordering::Relaxed);
        q.push_back(Queued { value, batch });
        self.inner.queue_cv.notify_one();
        value
    }

    fn completed(&self) -> TimelineValue {
        self.inner.completed.load(Ordering::Acquire)
    }

    fn wait(&self, value: TimelineValue) {
        if self.completed() >= value {
            return;
        }
        assert!(value < self.inner.next_value.load(Ordering::Relaxed), "wait for unsubmitted value {value}");
        match self.inner.cfg.exec {
            ExecMode::Manual => {
                while self.completed() < value {
                    if !self.inner.execute_one() {
                        // Another thread is executing the batch we need; wait for it.
                        let mut g = self.inner.done_mx.lock();
                        if self.completed() < value {
                            self.inner.done_cv.wait_for(&mut g, Duration::from_millis(1));
                        }
                    }
                }
            }
            ExecMode::Threaded => {
                let mut g = self.inner.done_mx.lock();
                while self.completed() < value {
                    self.inner.done_cv.wait(&mut g);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DownloadCopy, UploadCopy};

    fn roundtrip(cfg: MockConfig) {
        let dev = MockDevice::new(cfg);
        let st = dev.upload_staging();
        unsafe { std::ptr::copy_nonoverlapping(b"hello".as_ptr(), st.ptr, 5) };
        let (rb, rp) = dev.alloc_readback(16);
        let mut b = Batch::<MockWork>::default();
        b.uploads.push(UploadCopy { staging_offset: 0, guest_offset: (1 << 20) - 2, len: 5 });
        b.work.push(Box::new(|g: &mut MockGpu<'_>| g.write(1 << 20, b"L")));
        b.downloads.push(DownloadCopy { readback: rb, readback_offset: 1, guest_offset: (1 << 20) - 2, len: 5 });
        let v = dev.submit(b);
        dev.wait(v);
        assert_eq!(unsafe { std::slice::from_raw_parts(rp.add(1), 5) }, b"heLlo");
        dev.free_readback(rb);
        assert_eq!(dev.stats().batches, 1);
    }

    #[test]
    fn manual_roundtrip() {
        roundtrip(MockConfig::manual(4 << 20));
    }

    #[test]
    fn threaded_roundtrip() {
        let mut c = MockConfig::discrete_gpu(4 << 20);
        c.staging_size = 1 << 20;
        c.chunk_size = 1 << 20;
        roundtrip(c);
    }

    #[test]
    fn manual_is_lazy() {
        let dev = MockDevice::new(MockConfig::manual(1 << 20));
        let v = dev.submit(Batch::default());
        assert_eq!(dev.completed(), 0);
        assert_eq!(dev.pending(), 1);
        dev.wait(v);
        assert_eq!(dev.completed(), v);
    }
}
