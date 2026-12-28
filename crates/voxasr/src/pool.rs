//! A persistent thread pool on atomic counters, implementing the core's
//! [`Parallel`].
//!
//! Spawning scoped threads for every product costs tens of microseconds a
//! round, and fresh threads start behind whatever else is running. These
//! workers live as long as the pool:
//!
//! - A job is published by storing the closure, resetting the claim counter
//!   and opening a gate: one atomic word holding the job's id, an open bit
//!   and the number of workers inside. Workers spinning on the id see it at
//!   once and join with a compare-and-swap, which fails once the gate shuts.
//! - Items are claimed with `fetch_add` on one counter, so uneven items
//!   balance themselves; the caller claims items too.
//! - When no items are left the caller shuts the gate and waits only for
//!   the workers inside. A worker that was descheduled never joins and is
//!   never waited for, so a busy machine slows a job down to the caller's
//!   own pace at worst. The borrowed closure outlives every use: that is the
//!   one unsafe step, its lifetime erased while the gate is open.
//! - Idle workers spin for `VOXASR_SPIN_US` (default 1000 us) after a job,
//!   then park on a condition variable, so an idle daemon costs no CPU.
//! - A panic in a job is caught where it happens and re-raised in the caller
//!   after every worker has left the job.
//! - A job that calls `run` (nesting) runs the inner loop on its own thread.

use std::cell::{Cell, UnsafeCell};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use voxasr_core::par::Parallel;

type JobFn = dyn Fn(usize) + Sync;

thread_local! {
    static IN_JOB: Cell<bool> = const { Cell::new(false) };
}

const OPEN: u64 = 1 << 31;
const INSIDE: u64 = OPEN - 1;

/// Cache-line padded wrapper (128 bytes to prevent spatial-prefetch false
/// sharing across CCDs on modern x86 CPUs).
#[repr(align(128))]
struct Padded<T>(T);

struct Shared {
    /// The current job's id; workers spin on this until a new job arrives.
    epoch: Padded<AtomicU64>,
    /// id << 32 | OPEN while workers may join | workers inside.
    gate: Padded<AtomicU64>,
    /// Claim counter for dynamic work stealing.
    next: Padded<AtomicUsize>,
    /// Read-mostly job metadata written by caller before opening the gate.
    job: UnsafeCell<Option<&'static JobFn>>,
    items: AtomicUsize,
    panicked: AtomicBool,
    stop: AtomicBool,
    spin: Duration,
    /// Sleeping worker count + park mutex/condvar on their own cache line.
    sleepers: Padded<AtomicUsize>,
    park: Mutex<()>,
    wake: Condvar,
}

// `job` is written only by the caller holding `Pool::running`, while the
// gate is shut and nobody is inside.
unsafe impl Sync for Shared {}

pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    threads: usize,
    /// One job at a time; a second caller waits.
    running: Mutex<()>,
    #[cfg(target_os = "linux")]
    restore_affinity: Option<(std::thread::ThreadId, affinity::CpuSet)>,
}

/// Claim and run items of the current job until none are left.
fn drain(s: &Shared, f: &JobFn) {
    let n = s.items.load(Ordering::Acquire);
    loop {
        if s.next.0.load(Ordering::Relaxed) >= n {
            break;
        }
        let i = s.next.0.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            break;
        }
        if catch_unwind(AssertUnwindSafe(|| f(i))).is_err() {
            s.panicked.store(true, Ordering::Release);
        }
    }
}

/// Join job `id` if its gate is still open.
fn join(s: &Shared, id: u64) -> bool {
    let mut g = s.gate.0.load(Ordering::Acquire);
    loop {
        if g >> 32 != id || g & OPEN == 0 {
            return false;
        }
        match s.gate.0.compare_exchange_weak(g, g + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return true,
            Err(now) => g = now,
        }
    }
}

fn worker(s: Arc<Shared>, #[cfg(target_os = "linux")] mask: Option<affinity::CpuSet>) {
    #[cfg(target_os = "linux")]
    if let Some(m) = mask {
        affinity::set_current(&m);
    }
    IN_JOB.with(|c| c.set(true));
    let mut seen = s.epoch.0.load(Ordering::Acquire);
    loop {
        // Spin, then park, until a new job (or stop). Defer Instant::now()
        // until the worker has actually spun idle for 1024 iterations so active
        // inference pays no clock read between back-to-back jobs.
        let mut start: Option<Instant> = None;
        let mut spins = 0u32;
        while s.epoch.0.load(Ordering::Acquire) == seen && !s.stop.load(Ordering::Acquire) {
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(1024) {
                let t0 = *start.get_or_insert_with(Instant::now);
                if t0.elapsed() >= s.spin {
                    let mut g = match s.park.lock() {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                    s.sleepers.0.fetch_add(1, Ordering::SeqCst);
                    while s.epoch.0.load(Ordering::SeqCst) == seen && !s.stop.load(Ordering::SeqCst) {
                        g = match s.wake.wait(g) {
                            Ok(g) => g,
                            Err(p) => p.into_inner(),
                        };
                    }
                    s.sleepers.0.fetch_sub(1, Ordering::SeqCst);
                }
            }
        }
        if s.stop.load(Ordering::Acquire) {
            return;
        }
        seen = s.epoch.0.load(Ordering::Acquire);
        if join(&s, seen & 0xffff_ffff) {
            // Inside the gate: the caller keeps the job published until we leave.
            let job = unsafe { *s.job.get() };
            if let Some(f) = job {
                drain(&s, f);
            }
            s.gate.0.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Pool {
    /// A pool for `threads` threads in all: the caller's and `threads - 1` workers.
    pub fn new(threads: usize) -> Pool {
        let spin_us = std::env::var("VOXASR_SPIN_US").ok().and_then(|v| v.parse().ok()).unwrap_or(1000u64);
        Pool::with_spin(threads, Duration::from_micros(spin_us))
    }

    /// As `new`, with how long idle workers spin before they park.
    pub fn with_spin(threads: usize, spin: Duration) -> Pool {
        let threads = threads.max(1);
        let shared = Arc::new(Shared {
            epoch: Padded(AtomicU64::new(0)),
            gate: Padded(AtomicU64::new(0)),
            next: Padded(AtomicUsize::new(0)),
            job: UnsafeCell::new(None),
            items: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            spin,
            sleepers: Padded(AtomicUsize::new(0)),
            park: Mutex::new(()),
            wake: Condvar::new(),
        });
        #[cfg(target_os = "linux")]
        let (worker_mask, restore_affinity) = affinity::select_l3_domain(threads);
        let mut workers = Vec::new();
        for i in 1..threads {
            let s = shared.clone();
            #[cfg(target_os = "linux")]
            let m = worker_mask;
            match std::thread::Builder::new().name(format!("voxasr-{}", i)).spawn(move || {
                #[cfg(target_os = "linux")]
                worker(s, m);
                #[cfg(not(target_os = "linux"))]
                worker(s);
            }) {
                Ok(h) => workers.push(h),
                Err(_) => break,
            }
        }
        let threads = workers.len() + 1;
        Pool {
            shared,
            workers,
            threads,
            running: Mutex::new(()),
            #[cfg(target_os = "linux")]
            restore_affinity,
        }
    }
}

impl Parallel for Pool {
    fn threads(&self) -> usize {
        self.threads
    }

    fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if n == 0 {
            return;
        }
        if n == 1 || self.workers.is_empty() || IN_JOB.with(|c| c.get()) {
            for i in 0..n {
                f(i);
            }
            return;
        }
        let _g = match self.running.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let s = &*self.shared;
        // Erase the closure's lifetime while it is published; see the module comment.
        let erased: &'static JobFn = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync + '_), &'static JobFn>(f) };
        unsafe { *s.job.get() = Some(erased) };
        s.items.store(n, Ordering::Release);
        s.next.0.store(0, Ordering::Release);
        s.panicked.store(false, Ordering::Release);
        let id = (s.epoch.0.load(Ordering::Acquire) + 1) & 0xffff_ffff;
        s.gate.0.store((id << 32) | OPEN, Ordering::Release);
        s.epoch.0.store(id, Ordering::SeqCst);
        if s.sleepers.0.load(Ordering::SeqCst) > 0 {
            let _p = match s.park.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            s.wake.notify_all();
        }
        IN_JOB.with(|c| c.set(true));
        drain(s, erased);
        IN_JOB.with(|c| c.set(false));
        // Shut the gate, then wait for those inside.
        s.gate.0.fetch_and(!OPEN, Ordering::AcqRel);
        let mut spins = 0u32;
        while s.gate.0.load(Ordering::Acquire) & INSIDE != 0 {
            spins = spins.wrapping_add(1);
            if spins < 1 << 14 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        unsafe { *s.job.get() = None };
        if s.panicked.load(Ordering::Acquire) {
            resume_unwind(Box::new("a voxasr pool job panicked"));
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        let s = &*self.shared;
        s.stop.store(true, Ordering::SeqCst);
        {
            let _p = match s.park.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            s.wake.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
        #[cfg(target_os = "linux")]
        if let Some((tid, orig)) = self.restore_affinity {
            if std::thread::current().id() == tid {
                affinity::set_current(&orig);
            }
        }
        // Joining workers destroys their thread-local CPU scratch buffers
        // (`voxasr_core::cpu::SCRATCH`) after any `Model::drop` trim has
        // already run; trim again so glibc releases those pages too.
        crate::source::release_free_memory();
    }
}

#[cfg(target_os = "linux")]
mod affinity {
    use std::collections::BTreeMap;
    use std::fs;
    use std::thread::ThreadId;

    const WORDS: usize = 128 / std::mem::size_of::<usize>();
    const MAX_CPUS: usize = WORDS * usize::BITS as usize;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct CpuSet([usize; WORDS]);

    impl CpuSet {
        fn empty() -> Self {
            CpuSet([0; WORDS])
        }
        fn set(&mut self, cpu: usize) {
            if cpu < MAX_CPUS {
                let bits = usize::BITS as usize;
                self.0[cpu / bits] |= 1usize << (cpu % bits);
            }
        }
        fn contains(&self, cpu: usize) -> bool {
            if cpu >= MAX_CPUS {
                return false;
            }
            let bits = usize::BITS as usize;
            (self.0[cpu / bits] & (1usize << (cpu % bits))) != 0
        }
    }

    extern "C" {
        fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut CpuSet) -> i32;
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const CpuSet) -> i32;
    }

    pub fn get_current() -> Option<CpuSet> {
        let mut mask = CpuSet::empty();
        let rc = unsafe { sched_getaffinity(0, std::mem::size_of::<CpuSet>(), &mut mask) };
        if rc == 0 {
            Some(mask)
        } else {
            None
        }
    }

    pub fn set_current(mask: &CpuSet) {
        unsafe {
            let _ = sched_setaffinity(0, std::mem::size_of::<CpuSet>(), mask);
        }
    }

    fn parse_size_kb(s: &str) -> u64 {
        let s = s.trim();
        if let Some(n) = s.strip_suffix('K') {
            n.parse().unwrap_or(0)
        } else if let Some(n) = s.strip_suffix('M') {
            n.parse::<u64>().unwrap_or(0) * 1024
        } else if let Some(n) = s.strip_suffix('G') {
            n.parse::<u64>().unwrap_or(0) * 1024 * 1024
        } else {
            s.parse().unwrap_or(0)
        }
    }

    /// On multi-L3-domain CPUs (e.g. dual-CCD Ryzen / X3D or multi-socket),
    /// keep a pool whose threads fit inside a single L3 cache domain on the
    /// physical cores of the largest allowed L3 domain. Avoids cross-CCD
    /// atomic bounce latency on short decode dispatches, SMT sibling
    /// collisions, and spilling weights onto a smaller non-V-Cache CCD.
    /// Always respects the thread's existing affinity mask and `VOXASR_NO_AFFINITY=1`.
    pub fn select_l3_domain(threads: usize) -> (Option<CpuSet>, Option<(ThreadId, CpuSet)>) {
        if threads <= 1 || std::env::var("VOXASR_NO_AFFINITY").map(|v| v == "1").unwrap_or(false) {
            return (None, None);
        }
        let Some(orig) = get_current() else {
            return (None, None);
        };
        // Keyed by shared_cpu_list string -> (l3_kb, map of (pkg, core) -> lowest cpu id).
        let mut domains: BTreeMap<String, (u64, BTreeMap<(u32, u32), usize>)> = BTreeMap::new();
        for cpu in 0..MAX_CPUS {
            if !orig.contains(cpu) {
                continue;
            }
            let base = format!("/sys/devices/system/cpu/cpu{}", cpu);
            let Ok(shared) = fs::read_to_string(format!("{}/cache/index3/shared_cpu_list", base)) else {
                continue;
            };
            let shared = shared.trim().to_string();
            if shared.is_empty() {
                continue;
            }
            let l3_kb = fs::read_to_string(format!("{}/cache/index3/size", base))
                .map(|s| parse_size_kb(&s))
                .unwrap_or(0);
            let pkg: u32 = fs::read_to_string(format!("{}/topology/physical_package_id", base))
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0);
            let core: u32 = fs::read_to_string(format!("{}/topology/core_id", base))
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(cpu as u32);
            let entry = domains.entry(shared).or_insert_with(|| (l3_kb, BTreeMap::new()));
            entry.0 = entry.0.max(l3_kb);
            entry.1.entry((pkg, core)).or_insert(cpu);
        }
        // Only restrict when multiple L3 domains are visible and the best
        // domain has enough physical cores for the whole pool.
        if domains.len() < 2 {
            return (None, None);
        }
        let best = domains
            .into_values()
            .filter(|(_, cores)| cores.len() >= threads)
            .max_by_key(|(l3_kb, cores)| (*l3_kb, cores.len()));
        let Some((_, cores)) = best else {
            return (None, None);
        };
        let mut mask = CpuSet::empty();
        for &cpu in cores.values() {
            mask.set(cpu);
        }
        set_current(&mask);
        (Some(mask), Some((std::thread::current().id(), orig)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_index_once_many_rounds() {
        let p = Pool::new(6);
        for round in 0..2000 {
            let n = round % 37 + 1;
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            p.run(n, &|i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "round {}", round);
        }
    }

    #[test]
    fn nested_runs_inline() {
        let p = Pool::new(4);
        let total = AtomicUsize::new(0);
        p.run(8, &|_| {
            p.run(3, &|_| {
                total.fetch_add(1, Ordering::Relaxed);
            });
        });
        assert_eq!(total.load(Ordering::Relaxed), 24);
    }

    #[test]
    fn wakes_after_parking() {
        let p = Pool::with_spin(4, Duration::from_micros(10));
        for _ in 0..50 {
            std::thread::sleep(Duration::from_millis(1));
            let total = AtomicUsize::new(0);
            p.run(100, &|_| {
                total.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(total.load(Ordering::Relaxed), 100);
        }
    }

    #[test]
    fn panics_reach_the_caller() {
        let p = Pool::new(4);
        let r = catch_unwind(AssertUnwindSafe(|| {
            p.run(16, &|i| {
                if i == 9 {
                    panic!("boom");
                }
            })
        }));
        assert!(r.is_err());
        // The pool still works.
        let total = AtomicUsize::new(0);
        p.run(10, &|_| {
            total.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(total.load(Ordering::Relaxed), 10);
    }

    #[test]
    fn oversubscribed_pool_finishes() {
        // More pools than cores, all busy: jobs finish at the caller's pace.
        let handles: Vec<_> = (0..6)
            .map(|_| {
                std::thread::spawn(|| {
                    let p = Pool::new(8);
                    let total = AtomicUsize::new(0);
                    for _ in 0..200 {
                        p.run(64, &|_| {
                            total.fetch_add(1, Ordering::Relaxed);
                        });
                    }
                    total.load(Ordering::Relaxed)
                })
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), 200 * 64);
        }
    }
}
