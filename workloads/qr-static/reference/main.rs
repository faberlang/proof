//! CLI adapter around frozen production source. No external crates or host repo reads.
#![allow(dead_code)]
#[path = "vendor/bits.rs"] mod bits;
#[path = "vendor/grid.rs"] mod grid;
#[path = "vendor/error.rs"] mod error;
#[path = "vendor/prng.rs"] mod prng;
#[path = "vendor/sha256.rs"] mod sha256;
#[path = "vendor/qr/mod.rs"] mod qr;
#[path = "vendor/codec/mod.rs"] mod codec;
pub use grid::Grid;
pub use error::{Error, Result};
pub use prng::Prng;
use codec::temporal::{TemporalConfig, TemporalDecoder, TemporalDecodePolicy, TemporalEncoder};
use std::io::{self, Read, Write};

fn run() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 { return Err("usage: oracle generate|decode MESSAGE KEY".into()); }
    let (mode, message, key) = (&args[1], &args[2], &args[3]);
    let qr = qr::encode::encode(message)?;
    let size = qr.width();
    let config = TemporalConfig::new((size, size), 64, 0.42, 0.22)?;
    if mode == "generate" {
        let frames = TemporalEncoder::new(config)?.encode_message(key, message)?;
        let mut out = io::BufWriter::new(io::stdout().lock());
        writeln!(out, "QRSTATIC1\n{size}\n{size}\n{size}\n64")?;
        for byte in sha256::sha256(key.as_bytes()) { writeln!(out, "{byte}")?; }
        let mut rng = Prng::from_str_seed(key);
        for _ in 0..8 { writeln!(out, "{}", rng.next_u64())?; }
        for cell in qr.data() { writeln!(out, "{cell}")?; }
        for frame in &frames {
            for sample in frame.data() { writeln!(out, "{}", sample.to_bits())?; }
        }
    } else if mode == "decode" {
        let mut bytes = Vec::new();
        io::stdin().read_to_end(&mut bytes)?;
        if bytes.len() != 64 * size * size * 4 { return Err("wrong frame byte count".into()); }
        let frames: Vec<Grid<f32>> = bytes.chunks_exact(size * size * 4).map(|frame| {
            let values = frame.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            Grid::from_vec(values, size, size)
        }).collect();
        let result = TemporalDecoder::new(config)?.decode_qr(&frames, key, &TemporalDecodePolicy::fixed_threshold(6.0)?)?;
        if result.message.as_deref() != Some(message) { return Err("recovered message mismatch".into()); }
        println!("{}", result.message.unwrap());
    } else { return Err("unknown mode".into()); }
    Ok(())
}

fn main() {
    if let Err(error) = run() { eprintln!("{error}"); std::process::exit(1); }
}
