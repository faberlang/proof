//! GF(256) finite field arithmetic for Reed-Solomon error correction.
//!
//! Uses the QR code standard polynomial: x^8 + x^4 + x^3 + x^2 + 1 (0x11d).

const POLY: u32 = 0x11d;

/// Precomputed log and exp tables for GF(256).
pub struct Gf256Tables {
    /// Exponent table extended to avoid explicit modulo operations.
    pub exp: [u8; 512],
    /// Logarithm table indexed by field element value.
    pub log: [u8; 256],
}

impl Default for Gf256Tables {
    fn default() -> Self {
        Self::new()
    }
}

impl Gf256Tables {
    /// Build the log/exp lookup tables.
    pub const fn new() -> Self {
        let mut exp = [0u8; 512];
        let mut log = [0u8; 256];
        let mut val: u32 = 1;
        let mut i = 0;
        while i < 255 {
            exp[i] = val as u8;
            exp[i + 255] = val as u8;
            log[val as usize] = i as u8;
            val <<= 1;
            if val >= 256 {
                val ^= POLY;
            }
            i += 1;
        }
        exp[510] = exp[0];
        exp[511] = exp[1];
        Self { exp, log }
    }
}

/// Global lookup tables, computed at compile time.
pub static TABLES: Gf256Tables = Gf256Tables::new();

/// Multiply two elements in GF(256). Returns 0 if either input is 0.
pub fn mul(a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 {
        return 0;
    }
    let log_a = TABLES.log[a as usize] as usize;
    let log_b = TABLES.log[b as usize] as usize;
    TABLES.exp[log_a + log_b]
}

/// Divide a by b in GF(256). Panics if b is 0.
pub fn div(a: u8, b: u8) -> u8 {
    assert_ne!(b, 0, "division by zero in GF(256)");
    if a == 0 {
        return 0;
    }
    let log_a = TABLES.log[a as usize] as usize;
    let log_b = TABLES.log[b as usize] as usize;
    TABLES.exp[log_a + 255 - log_b]
}

/// Raise a to the power n in GF(256).
pub fn pow(a: u8, n: u32) -> u8 {
    if a == 0 {
        return 0;
    }
    let log_a = TABLES.log[a as usize] as usize;
    let e = (log_a * n as usize) % 255;
    TABLES.exp[e]
}

/// Add/subtract in GF(256) — both are XOR.
pub fn add(a: u8, b: u8) -> u8 {
    a ^ b
}

/// Compute the generator polynomial for `n` error correction codewords.
///
/// The generator polynomial is: (x - α^0)(x - α^1)...(x - α^(n-1))
/// returned as coefficients [coeff_0, coeff_1, ..., coeff_n] where
/// coeff_n is the leading coefficient (always 1).
pub fn generator_poly(n: usize) -> Vec<u8> {
    let mut gp = vec![0u8; n + 1];
    gp[0] = 1;
    let mut len = 1;

    for i in 0..n {
        let alpha_i = TABLES.exp[i];
        let new_len = len + 1;
        let mut next = vec![0u8; n + 1];
        for j in 0..len {
            next[j + 1] ^= gp[j]; // x * gp[j]
            next[j] ^= mul(gp[j], alpha_i); // α^i * gp[j]
        }
        gp = next;
        len = new_len;
    }

    gp[..n + 1].to_vec()
}

/// Evaluate a polynomial at x in GF(256).
/// Coefficients are [coeff_0, coeff_1, ...] (constant term first).
pub fn poly_eval(poly: &[u8], x: u8) -> u8 {
    if poly.is_empty() {
        return 0;
    }
    // Horner's method, but with reversed coefficient order
    let mut result = 0u8;
    for &coeff in poly.iter().rev() {
        result = add(mul(result, x), coeff);
    }
    result
}
