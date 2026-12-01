//! Coalescing pages into copy runs.

/// Half-open page range `[first, last)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageRun {
    pub first: usize,
    pub last: usize,
}

impl PageRun {
    #[inline]
    pub fn len(&self) -> usize {
        self.last - self.first
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.last <= self.first
    }
}

/// Builds ascending, coalesced page runs.
///
/// Runs closer than `max_gap` pages are merged into one (copying the clean gap is cheaper than
/// another copy region), but only when `bridge_ok(gap_first, gap_last)` confirms the gap's
/// source bytes are authoritative (e.g. no GPU-owned page in it).
#[derive(Debug)]
pub struct RunBuilder {
    cur: Option<PageRun>,
    max_gap: usize,
    out: Vec<PageRun>,
}

impl RunBuilder {
    pub fn new(max_gap: usize) -> Self {
        Self { cur: None, max_gap, out: Vec::new() }
    }

    /// Reuses an existing allocation.
    pub fn with_buffer(max_gap: usize, mut buf: Vec<PageRun>) -> Self {
        buf.clear();
        Self { cur: None, max_gap, out: buf }
    }

    /// Pushes `[first, last)`; pushes must be ascending and non-overlapping.
    #[inline]
    pub fn push(&mut self, first: usize, last: usize, bridge_ok: impl FnOnce(usize, usize) -> bool) {
        debug_assert!(first < last);
        match &mut self.cur {
            Some(c) if first == c.last => c.last = last,
            Some(c) if first - c.last <= self.max_gap && bridge_ok(c.last, first) => c.last = last,
            Some(c) => {
                debug_assert!(first > c.last, "runs must be ascending");
                self.out.push(*c);
                self.cur = Some(PageRun { first, last });
            }
            None => self.cur = Some(PageRun { first, last }),
        }
    }

    /// Pushes every set bit of a claimed bitmap word as single pages.
    #[inline]
    pub fn push_word(&mut self, wi: usize, mut bits: u64, mut bridge_ok: impl FnMut(usize, usize) -> bool) {
        while bits != 0 {
            let lo = bits.trailing_zeros() as usize;
            // length of the run of ones starting at `lo`
            let ones = (!(bits >> lo)).trailing_zeros() as usize;
            let first = wi * 64 + lo;
            self.push(first, first + ones, &mut bridge_ok);
            if lo + ones >= 64 {
                break;
            }
            bits &= !(((1u64 << ones) - 1) << lo);
        }
    }

    pub fn finish(mut self) -> Vec<PageRun> {
        if let Some(c) = self.cur.take() {
            self.out.push(c);
        }
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesce() {
        let mut b = RunBuilder::new(2);
        b.push(0, 2, |_, _| true);
        b.push(2, 3, |_, _| true);
        b.push(5, 6, |_, _| true); // gap of 2 -> merged
        b.push(10, 11, |_, _| true); // gap of 4 -> new run
        b.push(12, 13, |_, _| false); // bridge refused
        assert_eq!(
            b.finish(),
            vec![PageRun { first: 0, last: 6 }, PageRun { first: 10, last: 11 }, PageRun { first: 12, last: 13 }]
        );
    }

    #[test]
    fn words() {
        let mut b = RunBuilder::new(0);
        b.push_word(0, 0b1110_0110, |_, _| true);
        b.push_word(1, u64::MAX, |_, _| true);
        b.push_word(2, 1 | (1 << 63), |_, _| true);
        assert_eq!(
            b.finish(),
            vec![
                PageRun { first: 1, last: 3 },
                PageRun { first: 5, last: 8 },
                PageRun { first: 64, last: 129 },
                PageRun { first: 191, last: 192 }
            ]
        );
    }
}
