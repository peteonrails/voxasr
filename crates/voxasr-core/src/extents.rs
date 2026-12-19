//! Shape checks for kernel dispatches and file ranges.
//!
//! A Vulkan kernel reads `rows * cols` values from a buffer that it reaches by
//! address, and nothing on the GPU checks the bound. Every dispatch asks these
//! functions first and goes ahead only when they return true, which means the
//! buffer is big enough. The GGUF reader accepts a tensor only through
//! `range_fits`.
//!
//! These were proved under Rattle (`result => rows * cols <= len` and
//! friends); the proofs stay in rattle-src. Here they are plain Rust with
//! the same bodies, covered by the unit tests below.

/// Whether a `rows x cols` matrix fits in a buffer of `len` values.
pub fn fits(len: usize, rows: usize, cols: usize) -> bool {
    if cols == 0 {
        return true;
    }
    rows <= len / cols
}

/// Whether `out[m][n] = x[m][k] . w^T` stays inside `x` and `out`.
pub fn gemm_fits(x_len: usize, out_len: usize, m: usize, k: usize, n: usize) -> bool {
    if !fits(x_len, m, k) {
        return false;
    }
    fits(out_len, m, n)
}

/// Whether the byte range `[start, start + len)` lies inside a file of `file_len` bytes.
pub fn range_fits(file_len: u64, start: u64, len: u64) -> bool {
    if start > file_len {
        return false;
    }
    len <= file_len - start
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits_means_product_fits() {
        for len in 0..40usize {
            for rows in 0..12usize {
                for cols in 0..12usize {
                    if fits(len, rows, cols) {
                        assert!(rows * cols <= len);
                    } else {
                        assert!(rows * cols > len);
                    }
                }
            }
        }
        assert!(!fits(usize::MAX, usize::MAX, 2));
    }

    #[test]
    fn range_fits_no_overflow() {
        assert!(range_fits(10, 0, 10));
        assert!(!range_fits(10, 1, 10));
        assert!(!range_fits(10, 11, 0));
        assert!(!range_fits(u64::MAX, u64::MAX - 1, 2));
        assert!(range_fits(u64::MAX, u64::MAX - 1, 1));
    }
}
