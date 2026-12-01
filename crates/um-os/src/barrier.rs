//! Process-wide asymmetric memory barrier.
//!
//! After `ProcessBarrier::execute` returns, every store issued by any thread of this process
//! before the barrier is globally visible. This lets writers skip hardware fences on the hot
//! path (see `um_core::bitmap`).
//!
//! * Linux: `membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED)` (registered once at creation).
//! * Windows: `FlushProcessWriteBuffers` (IPIs every processor running a thread of the process).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BarrierKind {
    /// `membarrier(PRIVATE_EXPEDITED)`.
    LinuxMembarrier,
    /// `FlushProcessWriteBuffers`.
    WindowsFlushProcessWriteBuffers,
    /// No OS support: callers must use a fenced/unconditional marking mode. `execute` is a
    /// `SeqCst` fence only.
    Unavailable,
}

#[derive(Debug)]
pub struct ProcessBarrier {
    kind: BarrierKind,
}

impl ProcessBarrier {
    /// Probes and (on Linux) registers for the expedited barrier.
    pub fn new() -> Self {
        Self { kind: imp::init() }
    }

    pub fn kind(&self) -> BarrierKind {
        self.kind
    }

    pub fn is_available(&self) -> bool {
        self.kind != BarrierKind::Unavailable
    }

    /// Executes the barrier. Cost: a few microseconds (IPIs to the CPUs running our threads).
    #[inline]
    pub fn execute(&self) {
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
        match self.kind {
            BarrierKind::Unavailable => std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst),
            _ => imp::execute(),
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

impl Default for ProcessBarrier {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(windows)]
mod imp {
    use super::BarrierKind;

    pub fn init() -> BarrierKind {
        BarrierKind::WindowsFlushProcessWriteBuffers
    }

    #[inline]
    pub fn execute() {
        // SAFETY: no preconditions.
        unsafe { windows_sys::Win32::System::Threading::FlushProcessWriteBuffers() };
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use super::BarrierKind;

    const MEMBARRIER_CMD_QUERY: libc::c_int = 0;
    const MEMBARRIER_CMD_PRIVATE_EXPEDITED: libc::c_int = 1 << 3;
    const MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED: libc::c_int = 1 << 4;

    fn membarrier(cmd: libc::c_int) -> libc::c_long {
        // SAFETY: membarrier takes (cmd, flags[, cpu_id]) integers only.
        unsafe { libc::syscall(libc::SYS_membarrier, cmd, 0 as libc::c_uint, 0 as libc::c_int) }
    }

    pub fn init() -> BarrierKind {
        let supported = membarrier(MEMBARRIER_CMD_QUERY);
        if supported < 0 || supported & MEMBARRIER_CMD_PRIVATE_EXPEDITED as libc::c_long == 0 {
            return BarrierKind::Unavailable;
        }
        if membarrier(MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED) != 0 {
            return BarrierKind::Unavailable;
        }
        BarrierKind::LinuxMembarrier
    }

    #[inline]
    pub fn execute() {
        let r = membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED);
        assert_eq!(r, 0, "membarrier failed after successful registration");
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod imp {
    use super::BarrierKind;
    pub fn init() -> BarrierKind {
        BarrierKind::Unavailable
    }
    pub fn execute() {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn barrier_runs() {
        let b = ProcessBarrier::new();
        if cfg!(any(windows, target_os = "linux")) {
            // Linux kernels < 4.14 lack PRIVATE_EXPEDITED; CI runners are newer.
            assert!(b.is_available(), "{:?}", b.kind());
        }
        for _ in 0..100 {
            b.execute();
        }
    }
}
