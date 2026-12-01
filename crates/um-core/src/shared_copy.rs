//! Copies to/from *shared* guest memory that other threads (guest CPU threads, JIT code) may be
//! writing concurrently.
//!
//! A plain `memcpy`/`ptr::copy` racing with another thread's stores is a data race (undefined
//! behaviour) at the language level, even though the hardware does something sensible. The
//! library therefore only touches guest bytes through these functions:
//!
//! * [`CopyMethod::RepMovsb`] — an inline-asm `rep movsb` (x86-64 ERMSB). The compiler treats
//!   the asm block as opaque, so no language-level race exists; it is also the fastest option
//!   for medium/large copies on modern CPUs.
//! * [`CopyMethod::AtomicWords`] — relaxed atomic loads/stores per aligned word, portable and
//!   Miri/loom friendly.
//!
//! Benchmarked against plain `memcpy` in `benches/core.rs`.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyMethod {
    RepMovsb,
    AtomicWords,
}

impl CopyMethod {
    /// Best method for this build target.
    pub const fn best() -> Self {
        if cfg!(all(target_arch = "x86_64", not(miri))) { CopyMethod::RepMovsb } else { CopyMethod::AtomicWords }
    }
}

impl Default for CopyMethod {
    fn default() -> Self {
        Self::best()
    }
}

/// Copies `len` bytes from shared memory `src` to private memory `dst`.
///
/// # Safety
/// `src..src+len` must be valid for reads (mapped, readable) and `dst..dst+len` valid for writes
/// and not concurrently accessed by anyone else.
#[inline]
pub unsafe fn copy_from_shared(dst: *mut u8, src: *const u8, len: usize, method: CopyMethod) {
    match method {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        CopyMethod::RepMovsb => unsafe { rep_movsb(dst, src, len) },
        _ => unsafe { atomic_copy_from(dst, src, len) },
    }
}

/// Copies `len` bytes from private memory `src` into shared memory `dst`.
///
/// # Safety
/// `dst..dst+len` must be valid for writes; `src..src+len` valid for reads and not concurrently
/// written by anyone else.
#[inline]
pub unsafe fn copy_to_shared(dst: *mut u8, src: *const u8, len: usize, method: CopyMethod) {
    match method {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        CopyMethod::RepMovsb => unsafe { rep_movsb(dst, src, len) },
        _ => unsafe { atomic_copy_to(dst, src, len) },
    }
}

/// Fills shared memory with `byte`.
///
/// # Safety
/// `dst..dst+len` must be valid for writes.
pub unsafe fn fill_shared(dst: *mut u8, byte: u8, len: usize) {
    for i in 0..len {
        // SAFETY: caller guarantees validity; AtomicU8 has the same layout as u8.
        unsafe { (*(dst.add(i) as *const AtomicU8)).store(byte, Ordering::Relaxed) };
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
unsafe fn rep_movsb(dst: *mut u8, src: *const u8, len: usize) {
    // SAFETY: the caller guarantees both ranges are valid. DF is clear per the SysV and Win64
    // ABIs. The asm is opaque to the compiler, so the concurrent access is not a language-level
    // data race.
    unsafe {
        core::arch::asm!(
            "rep movsb",
            inout("rcx") len => _,
            inout("rdi") dst => _,
            inout("rsi") src => _,
            options(nostack, preserves_flags)
        );
    }
}

unsafe fn atomic_copy_from(dst: *mut u8, src: *const u8, len: usize) {
    let mut i = 0;
    // SAFETY (whole fn): caller guarantees validity; AtomicU8/AtomicU64 have the layout of
    // u8/u64 and we only form them at suitably aligned addresses.
    unsafe {
        while i < len && (src.add(i) as usize) % 8 != 0 {
            *dst.add(i) = (*(src.add(i) as *const AtomicU8)).load(Ordering::Relaxed);
            i += 1;
        }
        while i + 8 <= len {
            let v = (*(src.add(i) as *const AtomicU64)).load(Ordering::Relaxed);
            (dst.add(i) as *mut u64).write_unaligned(v);
            i += 8;
        }
        while i < len {
            *dst.add(i) = (*(src.add(i) as *const AtomicU8)).load(Ordering::Relaxed);
            i += 1;
        }
    }
}

unsafe fn atomic_copy_to(dst: *mut u8, src: *const u8, len: usize) {
    let mut i = 0;
    // SAFETY: as in `atomic_copy_from`, with the roles of shared/private swapped.
    unsafe {
        while i < len && (dst.add(i) as usize) % 8 != 0 {
            (*(dst.add(i) as *const AtomicU8)).store(*src.add(i), Ordering::Relaxed);
            i += 1;
        }
        while i + 8 <= len {
            let v = (src.add(i) as *const u64).read_unaligned();
            (*(dst.add(i) as *const AtomicU64)).store(v, Ordering::Relaxed);
            i += 8;
        }
        while i < len {
            (*(dst.add(i) as *const AtomicU8)).store(*src.add(i), Ordering::Relaxed);
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(method: CopyMethod) {
        let src: Vec<u8> = (0..300u32).map(|i| (i * 7 + 3) as u8).collect();
        for off in 0..9 {
            for len in [0, 1, 7, 8, 9, 63, 64, 65, 200] {
                let mut dst = vec![0u8; 300];
                unsafe { copy_from_shared(dst.as_mut_ptr().add(off), src.as_ptr().add(off), len, method) };
                assert_eq!(&dst[off..off + len], &src[off..off + len]);
                let mut dst2 = vec![0u8; 300];
                unsafe { copy_to_shared(dst2.as_mut_ptr().add(off), src.as_ptr(), len, method) };
                assert_eq!(&dst2[off..off + len], &src[..len]);
            }
        }
    }

    #[test]
    fn atomic_words() {
        check(CopyMethod::AtomicWords);
    }

    #[test]
    fn best() {
        check(CopyMethod::best());
    }
}
