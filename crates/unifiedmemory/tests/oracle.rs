//! Byte oracle: random sequences of CPU/GPU operations against a trivially correct model of
//! unified memory (one coherent byte array). Every CPU read and every GPU read must observe
//! exactly the model's bytes at that point of the sequence.
//!
//! The device runs in manual mode, so batches execute only when the sequence says `Step`, or
//! when the library itself must wait (lazy readback). That exercises GPU work that is submitted
//! but not yet executed, readbacks racing later writes, ring wrap and early staging flushes.
//!
//! Long run: `PROPTEST_CASES=20000 cargo test --release -p unifiedmemory --test oracle`

use std::sync::Arc;

use parking_lot::Mutex;
use proptest::prelude::*;
use unifiedmemory::um_device::Device;
use unifiedmemory::um_device::mock::{MockConfig, MockDevice, MockGpu, MockWork};
use unifiedmemory::{Config, Readback, UnifiedMemory, WriteKind};

const PAGE: u64 = 4096;
const GUEST: u64 = 160 * PAGE; // 2.5 clusters: exercises cluster boundaries and a partial cluster

#[derive(Clone, Debug)]
enum Op {
    CpuWrite {
        addr: u64,
        len: u64,
        seed: u8,
    },
    CpuRead {
        addr: u64,
        len: u64,
    },
    GpuRead {
        addr: u64,
        len: u64,
    },
    GpuWrite {
        addr: u64,
        len: u64,
        seed: u8,
        full: bool,
        readback: Readback,
    },
    /// GPU write followed by a GPU read of an overlapping range in the same submission.
    GpuWriteThenRead {
        w: (u64, u64),
        r: (u64, u64),
        seed: u8,
    },
    Step,
    Poll,
}

fn range() -> impl Strategy<Value = (u64, u64)> {
    prop_oneof![
        // small, often unaligned
        (0..GUEST - 1, 1u64..300).prop_map(|(a, l)| (a, l.min(GUEST - a))),
        // page-ish
        (0..GUEST / PAGE, 1u64..4).prop_map(|(p, n)| (p * PAGE, (n * PAGE).min(GUEST - p * PAGE))),
        // large, crossing clusters
        (0..GUEST - 1, 1u64..(GUEST / 2)).prop_map(|(a, l)| (a, l.min(GUEST - a))),
    ]
}

fn op() -> impl Strategy<Value = Op> {
    let rb = prop_oneof![Just(Readback::Lazy), Just(Readback::Eager)];
    prop_oneof![
        4 => (range(), any::<u8>()).prop_map(|((addr, len), seed)| Op::CpuWrite { addr, len, seed }),
        3 => range().prop_map(|(addr, len)| Op::CpuRead { addr, len }),
        3 => range().prop_map(|(addr, len)| Op::GpuRead { addr, len }),
        3 => (range(), any::<u8>(), any::<bool>(), rb)
            .prop_map(|((addr, len), seed, full, readback)| Op::GpuWrite { addr, len, seed, full, readback }),
        1 => (range(), range(), any::<u8>()).prop_map(|(w, r, seed)| Op::GpuWriteThenRead { w, r, seed }),
        2 => Just(Op::Step),
        1 => Just(Op::Poll),
    ]
}

fn pattern(seed: u8, addr: u64, len: u64) -> Vec<u8> {
    (0..len).map(|i| seed.wrapping_mul(31).wrapping_add((addr + i) as u8).wrapping_add((i >> 8) as u8)).collect()
}

type Capture = Arc<Mutex<Option<Vec<u8>>>>;

fn gpu_write_work(addr: u64, data: Vec<u8>) -> MockWork {
    Box::new(move |g: &mut MockGpu<'_>| g.write(addr, &data))
}

fn gpu_read_work(addr: u64, len: u64, cap: Capture) -> MockWork {
    Box::new(move |g: &mut MockGpu<'_>| {
        let mut v = vec![0u8; len as usize];
        g.read(addr, &mut v);
        *cap.lock() = Some(v);
    })
}

fn run(ops: Vec<Op>, cfg_mut: impl FnOnce(&mut Config, &mut MockConfig)) -> Result<(), TestCaseError> {
    let mut cfg = Config::new(GUEST);
    let mut mcfg = MockConfig::manual(GUEST);
    // Tiny staging so the ring wraps and early flushes happen.
    mcfg.staging_size = 32 * 1024;
    mcfg.chunk_size = 64 * 1024;
    cfg.max_copy_bytes = 8 * 1024;
    cfg_mut(&mut cfg, &mut mcfg);
    let um = UnifiedMemory::new(cfg, MockDevice::new(mcfg)).unwrap();
    let mut model = vec![0u8; GUEST as usize];
    let mut checks: Vec<(String, Vec<u8>, Capture)> = Vec::new();

    for (i, op) in ops.iter().enumerate() {
        match *op {
            Op::CpuWrite { addr, len, seed } => {
                let d = pattern(seed, addr, len);
                um.write(addr, &d);
                model[addr as usize..(addr + len) as usize].copy_from_slice(&d);
            }
            Op::CpuRead { addr, len } => {
                let mut out = vec![0u8; len as usize];
                um.read(addr, &mut out);
                prop_assert!(
                    out == model[addr as usize..(addr + len) as usize],
                    "op {i}: CPU read {addr:#x}+{len:#x} mismatch"
                );
            }
            Op::GpuRead { addr, len } => {
                let cap: Capture = Default::default();
                let mut ctx = um.begin_submit();
                ctx.acquire_gpu_read(addr, len);
                ctx.record(gpu_read_work(addr, len, cap.clone()));
                ctx.submit();
                checks.push((
                    format!("op {i}: GPU read {addr:#x}+{len:#x}"),
                    model[addr as usize..(addr + len) as usize].to_vec(),
                    cap,
                ));
            }
            Op::GpuWrite { addr, len, seed, full, readback } => {
                let mut ctx = um.begin_submit();
                let kind = if full { WriteKind::FullOverwrite } else { WriteKind::Partial };
                ctx.acquire_gpu_write(addr, len, kind, readback);
                let d = pattern(seed ^ 0x5A, addr, len);
                model[addr as usize..(addr + len) as usize].copy_from_slice(&d);
                ctx.record(gpu_write_work(addr, d));
                ctx.submit();
            }
            Op::GpuWriteThenRead { w, r, seed } => {
                let cap: Capture = Default::default();
                let mut ctx = um.begin_submit();
                ctx.acquire_gpu_write(w.0, w.1, WriteKind::Partial, Readback::Lazy);
                let d = pattern(seed ^ 0xA5, w.0, w.1);
                model[w.0 as usize..(w.0 + w.1) as usize].copy_from_slice(&d);
                ctx.record(gpu_write_work(w.0, d));
                ctx.acquire_gpu_read(r.0, r.1);
                ctx.record(gpu_read_work(r.0, r.1, cap.clone()));
                ctx.submit();
                checks.push((
                    format!("op {i}: GPU write-then-read {r:x?}"),
                    model[r.0 as usize..(r.0 + r.1) as usize].to_vec(),
                    cap,
                ));
            }
            Op::Step => {
                um.device().step();
            }
            Op::Poll => um.poll(),
        }
    }
    // Drain the device, then check every GPU read, then the whole memory from the CPU side.
    while um.device().step() {}
    for (what, want, cap) in checks {
        let got = cap.lock().take();
        prop_assert!(got.as_deref() == Some(&want[..]), "{what}: mismatch");
    }
    let mut all = vec![0u8; GUEST as usize];
    um.read(0, &mut all);
    prop_assert!(all == model, "final CPU view differs from model");
    // And the GPU view after one more full upload.
    let cap: Capture = Default::default();
    let mut ctx = um.begin_submit();
    ctx.acquire_gpu_read(0, GUEST);
    ctx.record(gpu_read_work(0, GUEST, cap.clone()));
    let v = ctx.submit();
    um.device().wait(v);
    prop_assert!(cap.lock().as_deref() == Some(&model[..]), "final GPU view differs from model");
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 400, ..ProptestConfig::default() })]

    #[test]
    fn oracle_default(ops in prop::collection::vec(op(), 1..60)) {
        run(ops, |_, _| {})?;
    }

    #[test]
    fn oracle_no_gap_merge_atomic_copy(ops in prop::collection::vec(op(), 1..60)) {
        run(ops, |c, _| {
            c.upload_gap_pages = 0;
            c.copy_method = unifiedmemory::um_core::shared_copy::CopyMethod::AtomicWords;
        })?;
    }

    #[test]
    fn oracle_unconditional_marking(ops in prop::collection::vec(op(), 1..40)) {
        run(ops, |c, _| c.mark_mode = Some(unifiedmemory::um_core::bitmap::MarkMode::Unconditional))?;
    }
}

#[test]
fn never_readback_keeps_cpu_bytes_but_bumps_generation() {
    let um = UnifiedMemory::new(Config::new(GUEST), MockDevice::new(MockConfig::manual(GUEST))).unwrap();
    um.write(0, &[1; 16]);
    let g0 = um.page_generation(0);
    let mut ctx = um.begin_submit();
    ctx.acquire_gpu_write(0, 16, WriteKind::Partial, Readback::Never);
    ctx.record(gpu_write_work(0, vec![9; 16]));
    ctx.submit();
    while um.device().step() {}
    let mut out = [0u8; 16];
    um.read(0, &mut out);
    assert_eq!(out, [1; 16], "Never: CPU keeps its bytes");
    assert_ne!(um.page_generation(0), g0, "derived caches must see the GPU write");
    let mut m = [0u8; 16];
    um.device().read_mirror(0, &mut m);
    assert_eq!(m, [9; 16]);
    // A CPU write after a Never write wins on the next GPU read.
    um.write(4, &[7; 4]);
    let cap: Capture = Default::default();
    let mut ctx = um.begin_submit();
    ctx.acquire_gpu_read(0, 16);
    ctx.record(gpu_read_work(0, 16, cap.clone()));
    let v = ctx.submit();
    um.device().wait(v);
    assert_eq!(cap.lock().as_deref().unwrap(), &[1, 1, 1, 1, 7, 7, 7, 7, 1, 1, 1, 1, 1, 1, 1, 1]);
}

#[test]
fn full_overwrite_skips_upload_of_dirty_pages() {
    let um = UnifiedMemory::new(Config::new(GUEST), MockDevice::new(MockConfig::manual(GUEST))).unwrap();
    um.write(0, &vec![1; 3 * PAGE as usize]);
    let before = um.stats();
    let mut ctx = um.begin_submit();
    // Covers page 0 partially (from 100), pages 1 fully, page 2 partially.
    ctx.acquire_gpu_write(100, 2 * PAGE, WriteKind::FullOverwrite, Readback::Lazy);
    ctx.record(gpu_write_work(100, vec![2; 2 * PAGE as usize]));
    ctx.submit();
    let d = um.stats().since(&before);
    assert_eq!(d.pages_uploaded, 2, "only the two edge pages are uploaded");
    assert_eq!(d.pages_discarded, 1);
    let mut out = vec![0u8; 3 * PAGE as usize];
    um.read(0, &mut out);
    assert!(out[..100].iter().all(|&b| b == 1));
    assert!(out[100..100 + 2 * PAGE as usize].iter().all(|&b| b == 2));
    assert!(out[100 + 2 * PAGE as usize..].iter().all(|&b| b == 1));
}

#[test]
fn eager_readback_needs_no_extra_download() {
    let um = UnifiedMemory::new(Config::new(GUEST), MockDevice::new(MockConfig::manual(GUEST))).unwrap();
    let mut ctx = um.begin_submit();
    ctx.acquire_gpu_write(0, 2 * PAGE, WriteKind::FullOverwrite, Readback::Eager);
    ctx.record(gpu_write_work(0, vec![3; 2 * PAGE as usize]));
    ctx.submit();
    while um.device().step() {}
    um.poll();
    let s = um.stats();
    assert_eq!(s.eager_pages, 2);
    assert_eq!(s.lazy_readbacks, 0);
    assert!(!um.needs_acquire(0, 2 * PAGE));
    let mut out = vec![0u8; 2 * PAGE as usize];
    um.read(0, &mut out);
    assert!(out.iter().all(|&b| b == 3));
}

#[test]
fn stale_eager_readback_is_discarded() {
    // Eager write #1, then lazy write #2 to the same page before #1's readback is applied:
    // #1's readback must not be published.
    let um = UnifiedMemory::new(Config::new(GUEST), MockDevice::new(MockConfig::manual(GUEST))).unwrap();
    let mut ctx = um.begin_submit();
    ctx.acquire_gpu_write(0, PAGE, WriteKind::FullOverwrite, Readback::Eager);
    ctx.record(gpu_write_work(0, vec![1; PAGE as usize]));
    ctx.submit();
    let mut ctx = um.begin_submit();
    ctx.acquire_gpu_write(0, 8, WriteKind::Partial, Readback::Lazy);
    ctx.record(gpu_write_work(0, vec![2; 8]));
    ctx.submit();
    while um.device().step() {}
    um.poll();
    assert!(um.needs_acquire(0, 1), "page still owned by write #2");
    let mut out = vec![0u8; 16];
    um.read(0, &mut out);
    assert_eq!(&out[..8], &[2; 8]);
    assert_eq!(&out[8..], &[1; 8]);
}

#[test]
fn readback_ignores_unrelated_open_context_in_same_cluster() {
    // Page 0 written by a submitted batch; page 1 (same cluster) acquired by a still-open
    // context on this thread. Reading page 0 must not wait for the open context.
    let um = UnifiedMemory::new(Config::new(GUEST), MockDevice::new(MockConfig::manual(GUEST))).unwrap();
    let mut ctx = um.begin_submit();
    ctx.acquire_gpu_write(0, 8, WriteKind::Partial, Readback::Lazy);
    ctx.record(gpu_write_work(0, vec![5; 8]));
    ctx.submit();
    let mut open = um.begin_submit();
    open.acquire_gpu_write(PAGE, 8, WriteKind::Partial, Readback::Lazy);
    open.record(gpu_write_work(PAGE, vec![6; 8]));
    let mut out = [0u8; 8];
    um.read(0, &mut out);
    assert_eq!(out, [5; 8]);
    open.submit();
    um.read(PAGE, &mut out);
    assert_eq!(out, [6; 8]);
}

#[test]
#[should_panic(expected = "would deadlock")]
fn cpu_access_to_own_unsubmitted_gpu_write_panics() {
    let um = UnifiedMemory::new(Config::new(GUEST), MockDevice::new(MockConfig::manual(GUEST))).unwrap();
    let mut open = um.begin_submit();
    open.acquire_gpu_write(0, 8, WriteKind::Partial, Readback::Lazy);
    let mut out = [0u8; 8];
    um.read(0, &mut out);
}

#[test]
fn abandoned_full_overwrite_keeps_cpu_data() {
    // The emulator acquires a full overwrite, then skips the draw (drops the context without
    // recording work). The CPU's dirty bytes must survive, on the CPU and the GPU side.
    let um = UnifiedMemory::new(Config::new(GUEST), MockDevice::new(MockConfig::manual(GUEST))).unwrap();
    um.write(0, &vec![7; 2 * PAGE as usize]);
    {
        let mut ctx = um.begin_submit();
        ctx.acquire_gpu_write(0, 2 * PAGE, WriteKind::FullOverwrite, Readback::Lazy);
        ctx.acquire_gpu_write(4 * PAGE, PAGE, WriteKind::FullOverwrite, Readback::Eager);
    }
    assert!(!um.needs_acquire(0, 5 * PAGE), "rolled back to CPU ownership");
    let mut out = vec![0u8; 2 * PAGE as usize];
    um.read(0, &mut out);
    assert!(out.iter().all(|&b| b == 7));
    let cap: Capture = Default::default();
    let mut ctx = um.begin_submit();
    ctx.acquire_gpu_read(0, 2 * PAGE);
    ctx.record(gpu_read_work(0, 2 * PAGE, cap.clone()));
    let v = ctx.submit();
    um.device().wait(v);
    assert!(cap.lock().as_ref().unwrap().iter().all(|&b| b == 7), "GPU must see the CPU data");
}

#[test]
fn oracle_minimum_staging_ring() {
    // staging == 2 * max_copy_bytes: constant wraparound and early flushes.
    let mut runner = proptest::test_runner::TestRunner::new(ProptestConfig { cases: 200, ..ProptestConfig::default() });
    runner
        .run(&prop::collection::vec(op(), 1..50), |ops| {
            run(ops, |c, m| {
                c.max_copy_bytes = 8 * 1024;
                m.staging_size = 16 * 1024;
            })
        })
        .unwrap();
}
