//! Frozen donor codec driven at the larger 200x167 tiled probe profile.
//!
//! Test-only oracle for the tiled library probe: one 200x167, QR-v4,
//! 64-frame, D3/P2 stream carrying a full-capacity 476-byte block with
//! session_id 1, block index 2, block count 4. The two-pixel dead-zone
//! borders stay outside every complete tile. This is not a supported
//! production profile and not a QTV1 envelope adapter; the raw output is
//! little-endian f32 samples only, so the comparator checks every byte.
#![allow(dead_code)]
#[path = "vendor/bits.rs"]
mod bits;
#[path = "vendor/codec/mod.rs"]
mod codec;
#[path = "vendor/error.rs"]
mod error;
#[path = "vendor/grid.rs"]
mod grid;
#[path = "vendor/prng.rs"]
mod prng;
#[path = "vendor/qr/mod.rs"]
mod qr;
#[path = "vendor/sha256.rs"]
mod sha256;
use codec::temporal::TemporalDecodePolicy;
use codec::temporal_tiled::{TiledConfig, TiledDecoder, TiledEncoder, TiledStreamBlock};
pub use error::{Error, Result};
pub use grid::Grid;
pub use prng::Prng;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
type Outcome<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const CELLS: usize = 200 * 167;
const WINDOW: usize = CELLS * 64;
const CAPACITY: usize = 476;
const SESSION: u64 = 1;
const BLOCK_INDEX: u32 = 2;
const BLOCK_COUNT: u32 = 4;

fn config() -> Result<TiledConfig> {
    TiledConfig::new((200, 167), 4, 64, 0.42, 0.22, 3, 2)
}

fn expected_payload() -> Vec<u8> {
    (0..CAPACITY)
        .map(|index| ((index * 149 + 37) % 256) as u8)
        .collect()
}

fn encode(key: &str, output: &str) -> Outcome<()> {
    let encoder = TiledEncoder::new(config()?, key)?;
    let layout = encoder.layout();
    if layout.max_payload_bytes != CAPACITY {
        return Err("capacity mismatch".into());
    }
    if layout.tile_size != 33 || layout.total_tiles != 30 || layout.n_groups != 6 {
        return Err("layout mismatch".into());
    }
    if layout.dead_x != 2 || layout.dead_y != 2 {
        return Err("dead-zone mismatch".into());
    }
    let block = TiledStreamBlock::new(SESSION, BLOCK_INDEX, BLOCK_COUNT, expected_payload())?;
    let frames = encoder.encode_stream_block(key, &block)?;
    let mut out = BufWriter::new(File::create(output)?);
    for frame in &frames {
        let bytes: Vec<u8> = frame
            .data()
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        out.write_all(&bytes)?;
    }
    out.flush()?;
    Ok(())
}

fn decode(input: &str, key: &str, output: &str) -> Outcome<()> {
    let mut input = BufReader::new(File::open(input)?);
    let mut bytes = vec![0u8; WINDOW * 4];
    input.read_exact(&mut bytes)?;
    let mut trailing = [0u8; 1];
    if input.read(&mut trailing)? != 0 {
        return Err("trailing sample data".into());
    }
    let frames: Vec<Grid<f32>> = bytes
        .chunks_exact(CELLS * 4)
        .map(|frame| {
            let values = frame
                .chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                .collect();
            Grid::from_vec(values, 200, 167)
        })
        .collect();
    if frames
        .iter()
        .flat_map(|frame| frame.data())
        .any(|value| !value.is_finite())
    {
        return Err("non-finite sample".into());
    }
    let decoder = TiledDecoder::new(config()?, key)?;
    let policy = TemporalDecodePolicy::fixed_threshold(6.0)?;
    let block = decoder
        .decode_payload(&frames, key, &policy)?
        .stream_block
        .ok_or("block recovery failed")?;
    if block.header.session_id != SESSION
        || block.header.block_index != BLOCK_INDEX
        || block.header.block_count != BLOCK_COUNT
    {
        return Err("block metadata mismatch".into());
    }
    if block.payload.len() != CAPACITY || block.payload != expected_payload() {
        return Err("payload mismatch".into());
    }
    fs::write(output, &block.payload)?;
    Ok(())
}

fn run() -> Outcome<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 5 {
        return Err("usage: tiled-larger-donor encode|decode KEY INPUT OUTPUT".into());
    }
    match args[1].as_str() {
        "encode" => encode(&args[2], &args[4]),
        "decode" => decode(&args[3], &args[2], &args[4]),
        _ => Err("unknown mode".into()),
    }
}
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
    println!("tiled_larger_pass");
}
