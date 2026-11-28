use crate::sha256::sha256;

/// Xoshiro256** pseudorandom number generator.
///
/// Fast, deterministic, non-cryptographic PRNG used for reproducible
/// noise frame generation. Seeded via SHA-256 of a key string.
#[derive(Debug, Clone)]
pub struct Prng {
    s: [u64; 4],
}

impl Prng {
    /// Create a PRNG from a 32-byte seed (e.g. SHA-256 output).
    pub fn from_seed(seed: [u8; 32]) -> Self {
        let s = std::array::from_fn(|index| {
            let start = index * 8;
            let mut bytes = [0u8; 8];
            bytes.copy_from_slice(&seed[start..start + 8]);
            u64::from_le_bytes(bytes)
        });
        Self { s }
    }

    /// Create a PRNG by hashing `"key:index"` with SHA-256.
    ///
    /// This is the standard pattern for per-frame deterministic RNG:
    /// both encoder and decoder can reconstruct the same sequence.
    pub fn from_key(key: &str, index: u64) -> Self {
        let input = format!("{key}:{index}");
        Self::from_seed(sha256(input.as_bytes()))
    }

    /// Create a PRNG by hashing an arbitrary string with SHA-256.
    pub fn from_str_seed(s: &str) -> Self {
        Self::from_seed(sha256(s.as_bytes()))
    }

    /// Next raw 64-bit value (xoshiro256** algorithm).
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Next float in [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Next float in [0, 1) as f64 (higher precision).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Returns `true` with probability `p` (0.0 to 1.0).
    pub fn next_bool(&mut self, p: f32) -> bool {
        self.next_f32() < p
    }

    /// Next float uniformly distributed in [lo, hi).
    pub fn next_range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + self.next_f32() * (hi - lo)
    }

    /// Fill a slice with random bytes.
    pub fn fill_bytes(&mut self, buf: &mut [u8]) {
        let mut i = 0;
        while i < buf.len() {
            let val = self.next_u64();
            let bytes = val.to_le_bytes();
            let remaining = buf.len() - i;
            let to_copy = remaining.min(8);
            buf[i..i + to_copy].copy_from_slice(&bytes[..to_copy]);
            i += to_copy;
        }
    }
}
