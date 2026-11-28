//! Bit packing, unpacking, and majority voting utilities.
//!
//! Every payload-carrying codec uses the same pattern:
//! 1. Unpack payload bytes to individual bits
//! 2. Spread bits across grid cells with repetition
//! 3. On decode: majority vote across all repetitions of each bit
//! 4. Pack voted bits back to bytes

/// Unpack bytes into a vector of individual bits (MSB first within each byte).
pub fn bytes_to_bits(data: &[u8]) -> Vec<u8> {
    let mut bits = Vec::with_capacity(data.len() * 8);
    for &byte in data {
        for shift in (0..8).rev() {
            bits.push((byte >> shift) & 1);
        }
    }
    bits
}

/// Pack individual bits (MSB first) back into bytes.
/// Truncates any trailing bits that don't fill a complete byte.
pub fn bits_to_bytes(bits: &[u8]) -> Vec<u8> {
    let n_bytes = bits.len() / 8;
    let mut bytes = Vec::with_capacity(n_bytes);
    for chunk in bits.chunks_exact(8) {
        let mut byte = 0u8;
        for (i, &bit) in chunk.iter().enumerate() {
            byte |= (bit & 1) << (7 - i);
        }
        bytes.push(byte);
    }
    bytes
}

/// Given a list of float samples for each bit position, vote on whether
/// each bit is 0 or 1 based on the sign/magnitude of the accumulated signal.
///
/// Each entry in `votes` contains all the repeated samples for one bit.
/// A positive sum → bit 1, negative sum → bit 0.
pub fn majority_vote_f32(votes: &[Vec<f32>]) -> Vec<u8> {
    votes
        .iter()
        .map(|samples| {
            let sum: f32 = samples.iter().sum();
            if sum >= 0.0 { 1 } else { 0 }
        })
        .collect()
}

/// Same as `majority_vote_f32` but for integer samples.
pub fn majority_vote_i16(votes: &[Vec<i16>]) -> Vec<u8> {
    votes
        .iter()
        .map(|samples| {
            let sum: i32 = samples.iter().map(|&v| v as i32).sum();
            if sum >= 0 { 1 } else { 0 }
        })
        .collect()
}

/// Map each cell in a grid to a bit index based on `cell_index % n_bits`.
///
/// Returns a vector of `n_bits` entries, each containing the grid cell indices
/// assigned to that bit. This is how payload bits are spread across many cells
/// for redundancy via majority voting.
pub fn spread_bits(n_cells: usize, n_bits: usize) -> Vec<Vec<usize>> {
    let mut mapping = vec![Vec::new(); n_bits];
    for cell in 0..n_cells {
        mapping[cell % n_bits].push(cell);
    }
    mapping
}
