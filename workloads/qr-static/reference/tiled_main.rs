//! Frozen donor codec with local QTV1/QVF1 file-envelope adapters.
#![allow(dead_code)]
#[path = "vendor/bits.rs"] mod bits;
#[path = "vendor/grid.rs"] mod grid;
#[path = "vendor/error.rs"] mod error;
#[path = "vendor/prng.rs"] mod prng;
#[path = "vendor/sha256.rs"] mod sha256;
#[path = "vendor/qr/mod.rs"] mod qr;
#[path = "vendor/codec/mod.rs"] mod codec;
pub use grid::Grid;
pub use prng::Prng;
pub use error::{Error, Result};
use codec::temporal::TemporalDecodePolicy;
use codec::temporal_tiled::{TiledConfig, TiledEncoder, TiledDecoder, TiledStreamBlock};
use std::fs::{self, File};
use std::io::{Read, Write, BufReader, BufWriter};
type Outcome<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const CELLS: usize = 165 * 132;
const WINDOW: usize = CELLS * 64;
const CAPACITY: usize = 284;

fn config() -> Result<TiledConfig> { TiledConfig::new((165, 132), 4, 64, 0.42, 0.22, 3, 2) }

fn header(blocks: usize) -> Vec<u8> {
    let mut bytes = b"QTV1".to_vec();
    for x in [1u32, 165, 132, 4, 64, 3, 2] { bytes.extend(x.to_le_bytes()); }
    for x in [0.42f32, 0.22, 6.0] { bytes.extend(x.to_le_bytes()); }
    bytes.extend((blocks as u32).to_le_bytes());
    bytes.extend(1u64.to_le_bytes());
    bytes
}

fn encode(input: &str, key: &str, output: &str) -> Outcome<()> {
    let source = fs::read(input)?;
    if source.len() > 18132 { return Err("input exceeds bounded profile capacity".into()); }
    let mut payload = b"QVF1".to_vec();
    payload.extend((source.len() as u64).to_le_bytes());
    payload.extend(sha256::sha256(&source));
    payload.extend(&source);
    let blocks = payload.len().div_ceil(CAPACITY);
    let mut out = BufWriter::new(File::create(output)?);
    out.write_all(&header(blocks))?;
    let encoder = TiledEncoder::new(config()?, key)?;
    if encoder.layout().max_payload_bytes != CAPACITY { return Err("capacity mismatch".into()); }
    for (index, chunk) in payload.chunks(CAPACITY).enumerate() {
        let block = TiledStreamBlock::new(1, index as u32, blocks as u32, chunk.to_vec())?;
        let frames = encoder.encode_stream_block(key, &block)?;
        for frame in &frames {
            let bytes: Vec<u8> = frame.data().iter().flat_map(|value| value.to_le_bytes()).collect();
            out.write_all(&bytes)?;
        }
    }
    out.flush()?;
    Ok(())
}

fn decode(input: &str, key: &str, output: &str) -> Outcome<()> {
    let mut input = BufReader::new(File::open(input)?);
    let mut raw_header = [0u8; 56];
    input.read_exact(&mut raw_header)?;
    let blocks = u32::from_le_bytes(raw_header[44..48].try_into()?) as usize;
    if !(1..=64).contains(&blocks) || raw_header.as_slice() != header(blocks) {
        return Err("invalid QTV1 header".into());
    }
    let decoder = TiledDecoder::new(config()?, key)?;
    let policy = TemporalDecodePolicy::fixed_threshold(6.0)?;
    let mut payload = Vec::new();
    for index in 0..blocks {
        let mut bytes = vec![0u8; WINDOW * 4];
        input.read_exact(&mut bytes)?;
        let frames: Vec<Grid<f32>> = bytes.chunks_exact(CELLS * 4).map(|frame| {
            let values = frame.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
            Grid::from_vec(values, 165, 132)
        }).collect();
        if frames.iter().flat_map(|f| f.data()).any(|v| !v.is_finite()) {
            return Err("non-finite sample".into());
        }
        let block = decoder.decode_payload(&frames, key, &policy)?.stream_block.ok_or("block recovery failed")?;
        if block.header.session_id != 1 || block.header.block_index as usize != index || block.header.block_count as usize != blocks {
            return Err("block metadata mismatch".into());
        }
        payload.extend(block.payload);
    }
    let mut trailing = [0u8; 1];
    if input.read(&mut trailing)? != 0 { return Err("trailing carrier data".into()); }
    if payload.len() < 44 || &payload[..4] != b"QVF1" { return Err("bad file manifest".into()); }
    let len = u64::from_le_bytes(payload[4..12].try_into()?) as usize;
    let recovered = &payload[44..];
    if len != recovered.len() || sha256::sha256(recovered).as_slice() != &payload[12..44] {
        return Err("file length/hash mismatch".into());
    }
    fs::write(output, recovered)?;
    Ok(())
}

fn run() -> Outcome<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 5 { return Err("usage: tiled-oracle encode|decode INPUT KEY OUTPUT".into()); }
    match args[1].as_str() {
        "encode" => encode(&args[2], &args[3], &args[4]),
        "decode" => decode(&args[2], &args[3], &args[4]),
        _ => Err("unknown mode".into()),
    }
}
fn main() {
    if let Err(error) = run() { eprintln!("{error}"); std::process::exit(1); }
}
