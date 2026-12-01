//! Guest address / page / cluster arithmetic.

/// Describes how the guest address space is divided into tracking pages and clusters.
///
/// A *page* is the tracking granularity (default 4 KiB). A *cluster* is a power-of-two group of
/// pages that share one slow-path lock and one set of GPU hazard metadata (default 64 pages).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageGeometry {
    pub guest_size: u64,
    pub page_shift: u32,
    pub cluster_shift: u32,
}

impl PageGeometry {
    pub const fn new(guest_size: u64, page_shift: u32, cluster_shift: u32) -> Self {
        assert!(page_shift >= 6 && page_shift <= 24);
        assert!(cluster_shift <= 16);
        assert!(guest_size.is_multiple_of(1 << page_shift), "guest size must be page aligned");
        Self { guest_size, page_shift, cluster_shift }
    }

    #[inline(always)]
    pub const fn page_size(&self) -> u64 {
        1 << self.page_shift
    }
    #[inline(always)]
    pub const fn num_pages(&self) -> usize {
        (self.guest_size >> self.page_shift) as usize
    }
    #[inline(always)]
    pub const fn pages_per_cluster(&self) -> usize {
        1 << self.cluster_shift
    }
    #[inline(always)]
    pub const fn num_clusters(&self) -> usize {
        self.num_pages().div_ceil(self.pages_per_cluster())
    }
    #[inline(always)]
    pub const fn page_of(&self, addr: u64) -> usize {
        (addr >> self.page_shift) as usize
    }
    #[inline(always)]
    pub const fn cluster_of_page(&self, page: usize) -> usize {
        page >> self.cluster_shift
    }
    #[inline(always)]
    pub const fn page_addr(&self, page: usize) -> u64 {
        (page as u64) << self.page_shift
    }

    /// Half-open page range `[first, last)` covering `[addr, addr+len)`. Empty for `len == 0`.
    #[inline(always)]
    pub fn page_span(&self, addr: u64, len: u64) -> (usize, usize) {
        if len == 0 {
            let p = self.page_of(addr);
            return (p, p);
        }
        let first = self.page_of(addr);
        let last = ((addr + len - 1) >> self.page_shift) as usize + 1;
        (first, last)
    }

    /// Page range of pages *fully* covered by `[addr, addr+len)`.
    pub fn full_page_span(&self, addr: u64, len: u64) -> (usize, usize) {
        let ps = self.page_size();
        let start = addr.div_ceil(ps);
        let end = (addr + len) / ps;
        if end <= start { (start as usize, start as usize) } else { (start as usize, end as usize) }
    }

    /// Cluster range `[first, last)` covering the page range.
    #[inline]
    pub fn cluster_span(&self, first_page: usize, last_page: usize) -> (usize, usize) {
        if first_page >= last_page {
            return (0, 0);
        }
        (self.cluster_of_page(first_page), self.cluster_of_page(last_page - 1) + 1)
    }

    pub fn check_range(&self, addr: u64, len: u64) -> bool {
        addr.checked_add(len).is_some_and(|end| end <= self.guest_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans() {
        let g = PageGeometry::new(1 << 20, 12, 2);
        assert_eq!(g.page_span(0, 1), (0, 1));
        assert_eq!(g.page_span(4095, 2), (0, 2));
        assert_eq!(g.page_span(4096, 4096), (1, 2));
        assert_eq!(g.page_span(10, 0), (0, 0));
        assert_eq!(g.full_page_span(1, 8192), (1, 2));
        assert_eq!(g.full_page_span(0, 4095), (0, 0));
        assert_eq!(g.full_page_span(4096, 8192), (1, 3));
        assert_eq!(g.cluster_span(3, 9), (0, 3));
        assert_eq!(g.num_clusters(), 64);
    }
}
