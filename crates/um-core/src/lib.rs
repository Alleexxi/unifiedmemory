//! OS-independent building blocks of `unifiedmemory`.
//!
//! * [`bitmap::AtomicBitmap`] — one bit per guest page, lock-free marking and claiming.
//! * [`runs`] — turning claimed bits into coalesced page runs.
//! * [`shared_copy`] — copies to/from memory that other threads may be writing concurrently
//!   (guest RAM), without creating language-level data races in the library.
//! * [`geometry::PageGeometry`] — address ↔ page ↔ cluster arithmetic.

pub mod bitmap;
pub mod geometry;
pub mod runs;
pub mod shared_copy;
mod sync;

pub use bitmap::AtomicBitmap;
pub use geometry::PageGeometry;
pub use runs::PageRun;
