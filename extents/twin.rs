//! Plain-Rust twin of src/lib.rt (same code, no contracts), for the cargo build.

pub fn fits(len: usize, rows: usize, cols: usize) -> bool {
    if cols == 0 {
        return true;
    }
    rows <= len / cols
}

pub fn gemm_fits(x_len: usize, out_len: usize, m: usize, k: usize, n: usize) -> bool {
    if !fits(x_len, m, k) {
        return false;
    }
    fits(out_len, m, n)
}
