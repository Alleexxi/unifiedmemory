//! Always-on slow-path counters. Nothing here is touched by the CPU write hot path.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

macro_rules! stats {
    ($($(#[$m:meta])* $name:ident),* $(,)?) => {
        #[derive(Default, Debug)]
        pub(crate) struct Stats { $(pub $name: AtomicU64,)* }

        /// Point-in-time copy of the library counters. All durations are nanoseconds.
        #[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
        pub struct StatsSnapshot { $($(#[$m])* pub $name: u64,)* }

        impl Stats {
            pub fn snapshot(&self) -> StatsSnapshot {
                StatsSnapshot { $($name: self.$name.load(Relaxed),)* }
            }
        }

        impl StatsSnapshot {
            /// `(name, value)` pairs, for generic reporting (JSON, tables).
            pub fn fields(&self) -> Vec<(&'static str, u64)> {
                vec![$((stringify!($name), self.$name),)*]
            }

            /// Counter deltas `self - earlier`.
            pub fn since(&self, earlier: &StatsSnapshot) -> StatsSnapshot {
                StatsSnapshot { $($name: self.$name.wrapping_sub(earlier.$name),)* }
            }
        }
    };
}

stats! {
    /// Submissions made through a `SubmitContext`.
    submits,
    /// Upload-only batches flushed early because the staging ring was full of the current batch.
    staging_flushes,
    /// Drains (dirty-bit claims that found something to upload).
    drains,
    /// Process-wide barriers executed.
    barriers,
    /// Pages uploaded CPU → mirror.
    pages_uploaded,
    /// Bytes uploaded CPU → mirror.
    upload_bytes,
    /// Upload copy regions issued (after coalescing).
    upload_regions,
    /// Full-page GPU overwrites that discarded CPU-dirty data instead of uploading it.
    pages_discarded,
    /// GPU write acquisitions.
    gpu_write_acquires,
    /// Lazy readbacks (fault/acquire triggered downloads).
    lazy_readbacks,
    /// Pages made CPU-visible by lazy readbacks.
    lazy_pages,
    /// Pages made CPU-visible from eager readbacks.
    eager_pages,
    /// Bytes downloaded mirror → CPU.
    download_bytes,
    /// Pages whose readback was discarded because a newer GPU write superseded it.
    stale_readback_pages,
    /// Time CPU threads blocked waiting for GPU data (lazy readback + eager completion).
    cpu_wait_readback_ns,
    /// Time CPU threads blocked waiting for an unsubmitted GPU writer to be submitted.
    cpu_wait_unsubmitted_ns,
    /// Time CPU threads waited for another thread's in-flight readback of the same cluster.
    cpu_wait_resolver_ns,
    /// Time the submitter blocked waiting for staging space.
    staging_wait_ns,
    /// Time spent in drains (claim + barrier + snapshot copy).
    drain_ns,
    /// Time spent in process-wide barriers.
    barrier_ns,
}

#[inline]
pub(crate) fn add(c: &AtomicU64, v: u64) {
    c.fetch_add(v, Relaxed);
}
