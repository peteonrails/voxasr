//! Parallel loops for the CPU backend, in safe code.
//!
//! [`Parallel`] runs `f(0..n)` across threads. The core ships [`Scoped`]
//! (fresh scoped threads per call, for tests and tools); the facade provides a
//! persistent pool that implements the same trait.
//!
//! Disjoint output is handed out through [`Slots`]: the output is split into
//! `&mut` pieces up front, each behind its own (uncontended) mutex, and job
//! `i` takes piece `i`. That keeps the core free of unsafe code without
//! copying results back.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

pub trait Parallel: Send + Sync {
    /// Threads in all, the caller's included.
    fn threads(&self) -> usize;
    /// Calls `f(i)` once for every `i` in `0..n`, spread over the threads,
    /// and returns when every call has returned.
    fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync));
}

/// Fresh scoped threads per `run` (no pool).
pub struct Scoped(pub usize);

impl Parallel for Scoped {
    fn threads(&self) -> usize {
        self.0.max(1)
    }

    fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        let threads = self.threads().min(n);
        if threads <= 1 {
            for i in 0..n {
                f(i);
            }
            return;
        }
        let next = AtomicUsize::new(0);
        let work = || loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            f(i);
        };
        std::thread::scope(|s| {
            for _ in 1..threads {
                s.spawn(work);
            }
            work();
        });
    }
}

/// Runs one thread, the caller's.
pub struct Serial;

impl Parallel for Serial {
    fn threads(&self) -> usize {
        1
    }
    fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        for i in 0..n {
            f(i);
        }
    }
}

/// Pieces of a mutable slice that jobs take by index.
pub struct Slots<'a, T> {
    slots: Vec<Mutex<Option<&'a mut [T]>>>,
    /// Where piece `i` starts, in elements of the original slice.
    pub starts: Vec<usize>,
}

impl<'a, T> Slots<'a, T> {
    /// Split `out` into pieces of `sizes[i]` elements (the rest is dropped).
    pub fn new(out: &'a mut [T], sizes: &[usize]) -> Slots<'a, T> {
        let mut slots = Vec::with_capacity(sizes.len());
        let mut starts = Vec::with_capacity(sizes.len());
        let mut rest = out;
        let mut at = 0;
        for &n in sizes {
            let take = n.min(rest.len());
            let (head, tail) = rest.split_at_mut(take);
            rest = tail;
            slots.push(Mutex::new(Some(head)));
            starts.push(at);
            at += take;
        }
        Slots { slots, starts }
    }

    /// Split `out` into `parts` near-equal runs of whole `unit`-sized rows.
    /// Returns the slots and the row count of each.
    pub fn rows(out: &'a mut [T], unit: usize, rows: usize, parts: usize) -> (Slots<'a, T>, Vec<usize>) {
        let parts = parts.max(1).min(rows.max(1));
        let per = (rows + parts - 1) / parts;
        let mut sizes = Vec::with_capacity(parts);
        let mut counts = Vec::with_capacity(parts);
        let mut r = 0;
        while r < rows {
            let n = per.min(rows - r);
            sizes.push(n * unit);
            counts.push(n);
            r += n;
        }
        (Slots::new(out, &sizes), counts)
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Take piece `i` (each piece can be taken once).
    pub fn take(&self, i: usize) -> Option<&'a mut [T]> {
        match self.slots[i].lock() {
            Ok(mut g) => g.take(),
            Err(p) => p.into_inner().take(),
        }
    }

    /// Lock piece `i` for a while (several jobs writing parts of it in turn).
    pub fn lock(&self, i: usize) -> std::sync::MutexGuard<'_, Option<&'a mut [T]>> {
        match self.slots[i].lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        }
    }
}

/// Run `f(first_row, rows_chunk)` over `rows` rows of `unit` values in
/// `out`, split into about `parts` contiguous runs.
pub fn rows_mut<T: Send>(par: &dyn Parallel, out: &mut [T], unit: usize, rows: usize, parts: usize, f: &(dyn Fn(usize, &mut [T]) + Sync)) {
    if rows == 0 {
        return;
    }
    let parts = parts.max(1);
    if parts == 1 || par.threads() == 1 {
        f(0, &mut out[..rows * unit]);
        return;
    }
    let (slots, counts) = Slots::rows(&mut out[..rows * unit], unit, rows, parts);
    let n = slots.len();
    let per = counts[0];
    par.run(n, &|i| {
        if let Some(chunk) = slots.take(i) {
            f(i * per, chunk);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_cover_everything_once() {
        let mut v = vec![0u32; 103 * 3];
        rows_mut(&Scoped(5), &mut v, 3, 103, 7, &|first, chunk| {
            for (r, row) in chunk.chunks_mut(3).enumerate() {
                for x in row.iter_mut() {
                    *x += (first + r) as u32 + 1;
                }
            }
        });
        for r in 0..103 {
            for c in 0..3 {
                assert_eq!(v[r * 3 + c], r as u32 + 1);
            }
        }
    }

    #[test]
    fn scoped_runs_each_index_once() {
        let hits: Vec<AtomicUsize> = (0..50).map(|_| AtomicUsize::new(0)).collect();
        Scoped(4).run(50, &|i| {
            hits[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
    }
}
