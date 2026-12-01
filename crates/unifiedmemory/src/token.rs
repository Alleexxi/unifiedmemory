//! Submission tokens: "the batch that will write these pages", before and after it is submitted.

use parking_lot::{Condvar, Mutex};
use um_device::TimelineValue;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TokenState {
    Pending,
    Submitted(TimelineValue),
    /// Reserved for device loss handling (M2).
    #[allow(dead_code)]
    Cancelled,
}

#[derive(Debug)]
pub(crate) struct SubmitToken {
    state: Mutex<TokenState>,
    cv: Condvar,
    /// Thread that owns the recording `SubmitContext` (deadlock detection).
    owner: std::thread::ThreadId,
}

impl SubmitToken {
    pub fn new() -> Self {
        Self { state: Mutex::new(TokenState::Pending), cv: Condvar::new(), owner: std::thread::current().id() }
    }

    pub fn resolve(&self, s: TokenState) {
        let mut g = self.state.lock();
        debug_assert_eq!(*g, TokenState::Pending);
        *g = s;
        self.cv.notify_all();
    }

    /// Blocks until the batch was submitted (→ `Some(value)`) or cancelled (→ `None`).
    ///
    /// Panics instead of deadlocking when called from the thread that is still recording the
    /// batch: that thread acquired the range for GPU writing and then touched it from the CPU
    /// before submitting, which can never make progress.
    pub fn wait_submitted(&self) -> Option<TimelineValue> {
        let mut g = self.state.lock();
        if *g == TokenState::Pending && std::thread::current().id() == self.owner {
            panic!(
                "CPU access to guest memory that this thread acquired for GPU writing in a \
                 SubmitContext it has not submitted yet (would deadlock)"
            );
        }
        loop {
            match *g {
                TokenState::Pending => self.cv.wait(&mut g),
                TokenState::Submitted(v) => return Some(v),
                TokenState::Cancelled => return None,
            }
        }
    }

    pub fn peek(&self) -> TokenState {
        *self.state.lock()
    }
}
