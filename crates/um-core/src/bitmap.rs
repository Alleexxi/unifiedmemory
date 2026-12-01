//! Lock-free page bitmap.
//!
//! # Marking protocol (see `docs/PLAN.md` §1a)
//!
//! Writers use **write-then-mark**: the guest data store happens first (program order), then
//! the bit is tested and only set (`lock or`) if clear. The common already-dirty case is one
//! relaxed load + branch, with no hardware fence and no cache-line ownership transfer.
//!
//! Drains **claim** bits (`swap`/masked `fetch_and`), then issue a *process-wide* barrier
//! (`um_os::ProcessBarrier`), then snapshot the data. The barrier makes every store whose
//! writer saw the bit still set globally visible before the snapshot; any writer that runs
//! after the claim sees the bit clear and re-sets it, so the page is uploaded next handoff.
//! No mark can be lost.
//!
//! When the process barrier is unavailable, use [`MarkMode::Fenced`] or
//! [`MarkMode::Unconditional`] on the writer side instead.

use crate::sync::{AtomicU64, Ordering, compiler_fence, fence};

/// Writer-side marking strategy. Every mode is correct when paired with the matching drain;
/// they differ only in hot-path cost (benchmark them, see `benches/core.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MarkMode {
    /// Test-before-set, no hardware fence. Requires drains to issue a process-wide barrier.
    #[default]
    Barrier,
    /// Full fence between data store and test. Drain-side barrier not required.
    Fenced,
    /// Always `lock or` (a full barrier on x86). Drain-side barrier not required.
    Unconditional,
}

impl MarkMode {
    /// Whether drains paired with this mode must run a process-wide barrier between
    /// claiming bits and reading data.
    pub const fn drain_needs_process_barrier(self) -> bool {
        matches!(self, MarkMode::Barrier)
    }
}

/// One bit per page, stored in `AtomicU64` words.
pub struct AtomicBitmap {
    words: Box<[AtomicU64]>,
    bits: usize,
}

/// Yields `(word_index, mask)` for the bit range `[first, last)`.
#[inline]
pub fn word_masks(first: usize, last: usize) -> impl Iterator<Item = (usize, u64)> {
    let empty = first >= last;
    let (w0, w1) = if empty { (1, 0) } else { (first >> 6, (last - 1) >> 6) };
    (w0..=w1).map(move |w| {
        let lo = if w == w0 { first & 63 } else { 0 };
        let hi = if w == w1 { ((last - 1) & 63) + 1 } else { 64 };
        let mask = if hi - lo == 64 { u64::MAX } else { ((1u64 << (hi - lo)) - 1) << lo };
        (w, mask)
    })
}

impl AtomicBitmap {
    pub fn new(bits: usize) -> Self {
        let n = bits.div_ceil(64);
        let words = (0..n).map(|_| AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice();
        Self { words, bits }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.bits
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.bits == 0
    }

    /// Base pointer of the word array, for inline marking from C/C++/JIT code.
    pub fn words_ptr(&self) -> *const AtomicU64 {
        self.words.as_ptr()
    }

    pub fn num_words(&self) -> usize {
        self.words.len()
    }

    /// Writer-side mark. The caller's data store must precede this call in program order.
    #[inline(always)]
    pub fn mark(&self, bit: usize, mode: MarkMode) {
        debug_assert!(bit < self.bits);
        let w = &self.words[bit >> 6];
        let m = 1u64 << (bit & 63);
        match mode {
            MarkMode::Barrier => {
                // Keep the compiler from sinking the data store below the test.
                compiler_fence(Ordering::SeqCst);
                if w.load(Ordering::Relaxed) & m == 0 {
                    w.fetch_or(m, Ordering::Relaxed);
                }
            }
            MarkMode::Fenced => {
                fence(Ordering::SeqCst);
                if w.load(Ordering::Relaxed) & m == 0 {
                    w.fetch_or(m, Ordering::Relaxed);
                }
            }
            MarkMode::Unconditional => {
                w.fetch_or(m, Ordering::SeqCst);
            }
        }
    }

    /// Writer-side mark of `[first, last)`.
    #[inline]
    pub fn mark_range(&self, first: usize, last: usize, mode: MarkMode) {
        debug_assert!(last <= self.bits);
        if last == first + 1 {
            return self.mark(first, mode);
        }
        match mode {
            MarkMode::Barrier => compiler_fence(Ordering::SeqCst),
            MarkMode::Fenced => fence(Ordering::SeqCst),
            MarkMode::Unconditional => {}
        }
        for (wi, mask) in word_masks(first, last) {
            let w = &self.words[wi];
            if mode == MarkMode::Unconditional {
                w.fetch_or(mask, Ordering::SeqCst);
            } else if w.load(Ordering::Relaxed) & mask != mask {
                w.fetch_or(mask, Ordering::Relaxed);
            }
        }
    }

    #[inline(always)]
    pub fn test(&self, bit: usize) -> bool {
        self.words[bit >> 6].load(Ordering::Relaxed) & (1u64 << (bit & 63)) != 0
    }

    /// Any bit set in `[first, last)`?
    #[inline]
    pub fn any(&self, first: usize, last: usize) -> bool {
        word_masks(first, last).any(|(wi, m)| self.words[wi].load(Ordering::Relaxed) & m != 0)
    }

    /// Number of set bits in `[first, last)`.
    pub fn count(&self, first: usize, last: usize) -> usize {
        word_masks(first, last).map(|(wi, m)| (self.words[wi].load(Ordering::Relaxed) & m).count_ones() as usize).sum()
    }

    /// Set bits (slow-path / state publication, not the writer hot path).
    pub fn set_range(&self, first: usize, last: usize) {
        for (wi, mask) in word_masks(first, last) {
            self.words[wi].fetch_or(mask, Ordering::AcqRel);
        }
    }

    pub fn set(&self, bit: usize) {
        self.words[bit >> 6].fetch_or(1u64 << (bit & 63), Ordering::AcqRel);
    }

    /// Clear bits without reporting them (masked; never touches bits outside the range).
    pub fn clear_range(&self, first: usize, last: usize) {
        for (wi, mask) in word_masks(first, last) {
            self.words[wi].fetch_and(!mask, Ordering::AcqRel);
        }
    }

    pub fn clear(&self, bit: usize) {
        self.words[bit >> 6].fetch_and(!(1u64 << (bit & 63)), Ordering::AcqRel);
    }

    /// Drain-side claim of one word: atomically clears `mask` bits and returns the ones that
    /// were set. Bits outside `mask` are untouched.
    #[inline]
    pub fn claim_word(&self, wi: usize, mask: u64) -> u64 {
        let w = &self.words[wi];
        // Clean words are the common case for big ranges: skip the RMW. Safe: a bit set after
        // this load is linearised after the claim and stays set for the next drain.
        if w.load(Ordering::Relaxed) & mask == 0 {
            return 0;
        }
        if mask == u64::MAX { w.swap(0, Ordering::AcqRel) } else { w.fetch_and(!mask, Ordering::AcqRel) & mask }
    }

    /// Claims every set bit in `[first, last)`; calls `f(word_index, claimed_bits)` for each
    /// non-empty word. Bit `b` of word `w` is page `w * 64 + b`.
    #[inline]
    pub fn claim_range(&self, first: usize, last: usize, mut f: impl FnMut(usize, u64)) {
        for (wi, mask) in word_masks(first, last) {
            let got = self.claim_word(wi, mask);
            if got != 0 {
                f(wi, got);
            }
        }
    }

    /// Whole-word load (slow path; one word = 64 pages = one cluster in `unifiedmemory`).
    #[inline(always)]
    pub fn load_word(&self, wi: usize) -> u64 {
        self.words[wi].load(Ordering::Acquire)
    }

    /// Sets `bits` in word `wi`.
    #[inline(always)]
    pub fn or_word(&self, wi: usize, bits: u64) {
        if bits != 0 {
            self.words[wi].fetch_or(bits, Ordering::AcqRel);
        }
    }

    /// Clears `bits` in word `wi`.
    #[inline(always)]
    pub fn andnot_word(&self, wi: usize, bits: u64) {
        if bits != 0 {
            self.words[wi].fetch_and(!bits, Ordering::AcqRel);
        }
    }

    /// Puts previously claimed bits back (e.g. staging/submission failure).
    pub fn restore(&self, wi: usize, bits: u64) {
        if bits != 0 {
            self.words[wi].fetch_or(bits, Ordering::AcqRel);
        }
    }

    /// Non-claiming scan: `f(word_index, set_bits ∩ range)`.
    #[inline]
    pub fn scan(&self, first: usize, last: usize, mut f: impl FnMut(usize, u64)) {
        for (wi, mask) in word_masks(first, last) {
            let v = self.words[wi].load(Ordering::Relaxed) & mask;
            if v != 0 {
                f(wi, v);
            }
        }
    }
}

impl std::fmt::Debug for AtomicBitmap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AtomicBitmap").field("bits", &self.bits).field("set", &self.count(0, self.bits)).finish()
    }
}

/// Calls `f(bit)` for each set bit of `word_bits` in word `wi`.
#[inline]
pub fn for_each_bit(wi: usize, mut word_bits: u64, mut f: impl FnMut(usize)) {
    while word_bits != 0 {
        let b = word_bits.trailing_zeros() as usize;
        f(wi * 64 + b);
        word_bits &= word_bits - 1;
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn masks() {
        let v: Vec<_> = word_masks(3, 5).collect();
        assert_eq!(v, vec![(0, 0b11000)]);
        let v: Vec<_> = word_masks(60, 130).collect();
        assert_eq!(v, vec![(0, 0xF << 60), (1, u64::MAX), (2, 0b11)]);
        assert_eq!(word_masks(7, 7).count(), 0);
        assert_eq!(word_masks(0, 64).collect::<Vec<_>>(), vec![(0, u64::MAX)]);
    }

    #[test]
    fn claim_keeps_neighbours() {
        let b = AtomicBitmap::new(256);
        b.mark_range(0, 256, MarkMode::Barrier);
        let mut claimed = 0;
        b.claim_range(10, 70, |_, bits| claimed += bits.count_ones());
        assert_eq!(claimed, 60);
        assert!(b.test(9) && b.test(70) && !b.test(10) && !b.test(69));
        assert_eq!(b.count(0, 256), 196);
    }

    proptest! {
        #[test]
        fn claim_matches_model(ops in prop::collection::vec((0usize..300, 0usize..300, 0u8..3), 1..60)) {
            let b = AtomicBitmap::new(300);
            let mut model = vec![false; 300];
            for (a, c, op) in ops {
                let (lo, hi) = (a.min(c), a.max(c));
                match op {
                    0 => {
                        b.mark_range(lo, hi, MarkMode::Barrier);
                        model[lo..hi].iter_mut().for_each(|x| *x = true);
                    }
                    1 => {
                        let mut got = vec![];
                        b.claim_range(lo, hi, |wi, bits| for_each_bit(wi, bits, |p| got.push(p)));
                        let want: Vec<_> = (lo..hi).filter(|&i| model[i]).collect();
                        prop_assert_eq!(got, want);
                        model[lo..hi].iter_mut().for_each(|x| *x = false);
                    }
                    _ => {
                        prop_assert_eq!(b.any(lo, hi), model[lo..hi].iter().any(|&x| x));
                    }
                }
            }
            for (i, &m) in model.iter().enumerate() {
                prop_assert_eq!(b.test(i), m);
            }
        }
    }
}

/// Loom model of the write-then-mark / claim-barrier-snapshot protocol.
/// Run with: `RUSTFLAGS="--cfg loom" cargo test -p um-core --release loom`
#[cfg(all(test, loom))]
mod loom_tests {
    use super::*;
    use loom::sync::Arc;
    use loom::sync::atomic::AtomicU64 as Data;

    /// The process-wide barrier is modelled as a SeqCst fence in the drain plus, for the
    /// interrupted writer, a SeqCst fence between its store and its test (an IPI serialises the
    /// interrupted instruction stream). That is exactly `MarkMode::Fenced`, so Barrier mode is
    /// checked through it; the OS barrier itself is covered by a stress test in `unifiedmemory`.
    fn run(mode: MarkMode) {
        loom::model(move || {
            let bm = Arc::new(AtomicBitmap::new(64));
            let data = Arc::new(Data::new(0));
            bm.set(0); // page already dirty from an earlier write: the dangerous case.
            let (bm2, d2) = (bm.clone(), data.clone());
            let writer = loom::thread::spawn(move || {
                d2.store(1, Ordering::Relaxed);
                let m = if mode == MarkMode::Barrier { MarkMode::Fenced } else { mode };
                bm2.mark(0, m);
            });
            let claimed = bm.claim_word(0, 1);
            fence(Ordering::SeqCst);
            let seen = data.load(Ordering::Relaxed);
            writer.join().unwrap();
            assert_eq!(claimed, 1);
            // No lost write: either the snapshot saw it, or the page is dirty again.
            assert!(seen == 1 || bm.test(0), "lost write");
        });
    }

    #[test]
    fn loom_barrier_mode() {
        run(MarkMode::Barrier);
    }

    #[test]
    fn loom_unconditional_mode() {
        run(MarkMode::Unconditional);
    }
}
