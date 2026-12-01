//! OS layer: guest memory reservation and process-wide store barriers.
//!
//! M1 provides a single read-write view. Alias views, batched protection and fault handling
//! arrive in M3 (see `docs/PLAN.md`).

mod barrier;
mod memory;

pub use barrier::{BarrierKind, ProcessBarrier};
pub use memory::{GuestMemory, MemoryError, host_page_size};
