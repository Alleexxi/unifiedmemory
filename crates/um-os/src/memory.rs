//! Guest address-space reservation.
//!
//! M1: one read-write view backed by demand-zero anonymous memory.
//!
//! The full guest range is always *reserved*. It can be committed up front
//! ([`GuestMemory::new`]) or lazily ([`GuestMemory::new_reserved`] + [`GuestMemory::commit`]).
//! Lazy commit matters on Windows: a 12 GiB guest committed up front charges 12 GiB against the
//! system commit limit even if the guest never touches most of it. Emulators commit ranges when
//! the guest kernel allocates memory. Touching uncommitted memory is an access violation.

use std::fmt;

#[derive(Debug)]
pub enum MemoryError {
    Reserve { size: usize, os_error: std::io::Error },
    Commit { offset: usize, len: usize, os_error: std::io::Error },
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemoryError::Reserve { size, os_error } => {
                write!(f, "failed to reserve {size} bytes of guest memory: {os_error}")
            }
            MemoryError::Commit { offset, len, os_error } => {
                write!(f, "failed to commit guest memory {offset:#x}+{len:#x}: {os_error}")
            }
        }
    }
}

impl std::error::Error for MemoryError {}

/// The guest RAM backing. Owned by the library; dropped (unmapped) with it.
pub struct GuestMemory {
    base: *mut u8,
    size: usize,
}

// SAFETY: GuestMemory is a plain owned mapping; all concurrent access goes through raw pointers
// and the shared-copy primitives.
unsafe impl Send for GuestMemory {}
unsafe impl Sync for GuestMemory {}

impl GuestMemory {
    /// Reserves and commits `size` bytes of zeroed, read-write memory.
    pub fn new(size: usize) -> Result<Self, MemoryError> {
        let m = Self::new_reserved(size)?;
        m.commit(0, size)?;
        Ok(m)
    }

    /// Reserves `size` bytes of address space; nothing is accessible until [`Self::commit`].
    pub fn new_reserved(size: usize) -> Result<Self, MemoryError> {
        assert!(size > 0 && size.is_multiple_of(host_page_size()), "size must be a multiple of the host page size");
        let base = imp::reserve(size).map_err(|os_error| MemoryError::Reserve { size, os_error })?;
        Ok(Self { base, size })
    }

    /// Makes `[offset, offset+len)` (rounded out to host pages) readable/writable, zero-filled on
    /// first touch. Committing an already committed range is a no-op.
    pub fn commit(&self, offset: usize, len: usize) -> Result<(), MemoryError> {
        let ps = host_page_size();
        let start = offset / ps * ps;
        let end = (offset + len).div_ceil(ps) * ps;
        assert!(end <= self.size, "commit out of bounds");
        if end > start {
            // SAFETY: inside our reservation.
            unsafe { imp::commit(self.base.add(start), end - start) }.map_err(|os_error| MemoryError::Commit {
                offset,
                len,
                os_error,
            })?;
        }
        Ok(())
    }

    #[inline(always)]
    pub fn base(&self) -> *mut u8 {
        self.base
    }

    #[inline(always)]
    pub fn size(&self) -> usize {
        self.size
    }
}

impl Drop for GuestMemory {
    fn drop(&mut self) {
        // SAFETY: base/size came from imp::alloc.
        unsafe { imp::free(self.base, self.size) };
    }
}

impl fmt::Debug for GuestMemory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GuestMemory").field("base", &self.base).field("size", &self.size).finish()
    }
}

/// Host page size (4 KiB on x86-64 Windows/Linux).
pub fn host_page_size() -> usize {
    imp::page_size()
}

#[cfg(windows)]
mod imp {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

    pub fn reserve(size: usize) -> std::io::Result<*mut u8> {
        // SAFETY: plain reservation call.
        let p = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_NOACCESS) };
        if p.is_null() { Err(std::io::Error::last_os_error()) } else { Ok(p as *mut u8) }
    }

    pub unsafe fn commit(p: *mut u8, len: usize) -> std::io::Result<()> {
        // SAFETY: caller passes a range inside our reservation.
        let r = unsafe { VirtualAlloc(p as _, len, MEM_COMMIT, PAGE_READWRITE) };
        if r.is_null() { Err(std::io::Error::last_os_error()) } else { Ok(()) }
    }

    pub unsafe fn free(base: *mut u8, _size: usize) {
        // SAFETY: base was returned by VirtualAlloc.
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) };
    }

    pub fn page_size() -> usize {
        // SAFETY: GetSystemInfo fills the struct.
        unsafe {
            let mut si: SYSTEM_INFO = std::mem::zeroed();
            GetSystemInfo(&mut si);
            si.dwPageSize as usize
        }
    }
}

#[cfg(unix)]
mod imp {
    pub fn reserve(size: usize) -> std::io::Result<*mut u8> {
        // SAFETY: anonymous private mapping, no fixed address.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED { Err(std::io::Error::last_os_error()) } else { Ok(p as *mut u8) }
    }

    pub unsafe fn commit(p: *mut u8, len: usize) -> std::io::Result<()> {
        // SAFETY: caller passes a range inside our reservation. MAP_NORESERVE: no swap charge.
        let r = unsafe { libc::mprotect(p as _, len, libc::PROT_READ | libc::PROT_WRITE) };
        if r != 0 { Err(std::io::Error::last_os_error()) } else { Ok(()) }
    }

    pub unsafe fn free(base: *mut u8, size: usize) {
        // SAFETY: base/size describe our mapping.
        unsafe { libc::munmap(base as _, size) };
    }

    pub fn page_size() -> usize {
        // SAFETY: sysconf is always safe to call.
        unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserve_huge_commit_lazily() {
        // 12 GiB (Switch 2) must not need 12 GiB of commit charge.
        let m = GuestMemory::new_reserved(12 << 30).unwrap();
        m.commit((8 << 30) + 5, 10).unwrap();
        unsafe {
            *m.base().add(8 << 30) = 7;
            assert_eq!(*m.base().add((8 << 30) + 4095), 0);
        }
    }

    #[test]
    fn reserve_large_and_touch() {
        let m = GuestMemory::new(1 << 30).unwrap();
        unsafe {
            *m.base() = 1;
            *m.base().add((1 << 30) - 1) = 2;
            assert_eq!(*m.base().add(4096), 0);
        }
    }
}
