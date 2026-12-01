//! The GPU side of unifiedmemory, abstracted.
//!
//! The library owns guest RAM (CPU view) and drives a [`Device`] that holds the **canonical GPU
//! mirror** of guest memory: guest address `a` lives at mirror offset `a`. The library sends
//! [`Batch`]es: staging→mirror uploads, then the emulator's own GPU work, then mirror→readback
//! downloads, all completing at one timeline value.
//!
//! [`mock::MockDevice`] implements this on the CPU with a configurable bandwidth/latency model and
//! a manual execution mode, so correctness tests control every interleaving and benchmarks run
//! without a GPU. The Vulkan backend (M2) implements the same trait.

pub mod mock;

/// Monotonic completion value of a device queue (Vulkan timeline semaphore value).
pub type TimelineValue = u64;

/// Copy from the upload staging region into the mirror.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UploadCopy {
    pub staging_offset: usize,
    pub guest_offset: u64,
    pub len: usize,
}

/// Identifies a readback buffer handed out by [`Device::alloc_readback`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReadbackId(pub u32);

/// Copy from the mirror into a readback buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DownloadCopy {
    pub readback: ReadbackId,
    pub readback_offset: usize,
    pub guest_offset: u64,
    pub len: usize,
}

/// One submission: uploads execute first, then `work` in order, then downloads. The batch's
/// timeline value is signalled when all of it has completed.
pub struct Batch<W> {
    pub uploads: Vec<UploadCopy>,
    pub work: Vec<W>,
    pub downloads: Vec<DownloadCopy>,
}

impl<W> Default for Batch<W> {
    fn default() -> Self {
        Self { uploads: Vec::new(), work: Vec::new(), downloads: Vec::new() }
    }
}

impl<W> Batch<W> {
    pub fn is_empty(&self) -> bool {
        self.uploads.is_empty() && self.work.is_empty() && self.downloads.is_empty()
    }
    pub fn upload_bytes(&self) -> u64 {
        self.uploads.iter().map(|c| c.len as u64).sum()
    }
    pub fn download_bytes(&self) -> u64 {
        self.downloads.iter().map(|c| c.len as u64).sum()
    }
}

/// Persistently mapped, host-visible upload staging memory owned by the device.
#[derive(Clone, Copy, Debug)]
pub struct StagingRegion {
    pub ptr: *mut u8,
    pub len: usize,
}

// SAFETY: plain pointer + length to device-owned memory that lives as long as the device.
unsafe impl Send for StagingRegion {}
unsafe impl Sync for StagingRegion {}

/// A device holding the canonical GPU mirror of guest memory.
///
/// Queue semantics: batches execute in submission order (one in-order queue). `submit` is
/// thread-safe; values are assigned in submission order.
pub trait Device: Send + Sync + 'static {
    /// The emulator's own GPU work (Vulkan: a recorded command buffer; mock: a closure).
    type Work: Send + 'static;

    /// The upload staging ring memory. The library guarantees it never overwrites bytes
    /// referenced by a batch that has not completed.
    fn upload_staging(&self) -> StagingRegion;

    /// Allocates host-readable memory for downloads. The pointer stays valid until
    /// [`Device::free_readback`]; its contents are defined once the batch that wrote it completed.
    fn alloc_readback(&self, len: usize) -> (ReadbackId, *const u8);

    fn free_readback(&self, id: ReadbackId);

    /// Submits a batch and returns the timeline value it will signal.
    fn submit(&self, batch: Batch<Self::Work>) -> TimelineValue;

    /// Highest completed value.
    fn completed(&self) -> TimelineValue;

    /// Blocks until `value` has completed. `value` must have been returned by `submit`.
    fn wait(&self, value: TimelineValue);
}
