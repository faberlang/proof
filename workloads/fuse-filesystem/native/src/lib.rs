//! Directory-backed native/Faber bridge. Backing effects and opaque state
//! storage only; policy lives in handler.fab.
use faber::{
    Cancellation, DispatchError, FrameStatus, HostDispatch, ResponseSender, SermoRequest,
    StaticRoute, Valor,
};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, FileExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

#[rustfmt::skip]
#[path = "../generated/handler.rs"]
mod handler;

static ROUTES: &[StaticRoute] = &[StaticRoute {
    route: "fuse-spike:request",
    takes_opener: true,
    start: handler::__faber_ad_serve_dispatch_request,
}];
static REQUESTS: AtomicU64 = AtomicU64::new(0);
// Per-family synchronization counts [ok, err], taken at the native effect
// after Faber's handle validation. They are Faber-path evidence: a mounted
// receipt can tie successful client fsyncs to these OS calls, and requests
// Faber rejected never move them.
static FILE_SYNC: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static DIR_SYNC: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static INITIALIZED: OnceLock<()> = OnceLock::new();

struct Files {
    handles: HashMap<i64, File>,
    directories: HashMap<i64, File>,
}
struct Backing {
    root: PathBuf,
    files: Mutex<Files>,
    /// The Faber-owned bookkeeping list, stored opaquely between requests.
    state: Mutex<Vec<i64>>,
}
fn numbers(value: Valor) -> Result<Vec<i64>, String> {
    let Valor::Lista(items) = value else {
        return Err("expected integer list".into());
    };
    items
        .into_iter()
        .map(|item| match item {
            Valor::Numerus(n) => Ok(n),
            _ => Err("non-integer in protocol".into()),
        })
        .collect()
}
fn path_of(root: &Path, payload: &[i64]) -> PathBuf {
    // Empty path is the backing root; components are the payload bytes.
    let bytes: Vec<u8> = payload.iter().map(|b| *b as u8).collect();
    if bytes.is_empty() {
        root.to_path_buf()
    } else {
        root.join(std::ffi::OsStr::from_bytes(&bytes))
    }
}
fn stat_fields(metadata: &std::fs::Metadata) -> Vec<i64> {
    // size, uid, gid, mode (with type bits), kind (1 dir, 2 file)
    let kind = if metadata.is_dir() { 1 } else { 2 };
    vec![
        metadata.len() as i64,
        i64::from(metadata.uid()),
        i64::from(metadata.gid()),
        i64::from(metadata.mode()),
        kind,
    ]
}
fn poisoned() -> std::io::Error {
    std::io::Error::other("poisoned handle table")
}
impl Backing {
    fn effect(&self, req: &[i64]) -> std::io::Result<Vec<i64>> {
        let payload = &req[4..];
        match req[0] {
            101 => {
                // open: a=handle id, b=create-new flag, c=mode, payload=path
                let mut options = OpenOptions::new();
                options.read(true).write(true);
                if req[2] == 1 {
                    options.create_new(true).mode(req[3] as u32);
                }
                let file = options.open(path_of(&self.root, payload))?;
                let mut reply = vec![0];
                reply.extend(stat_fields(&file.metadata()?));
                let mut files = self.files.lock().map_err(|_| poisoned())?;
                files.handles.insert(req[1], file);
                Ok(reply)
            }
            102 => {
                // read: a=handle, b=offset, c=size
                let mut bytes = vec![0u8; req[3] as usize];
                let count = {
                    let files = self.files.lock().map_err(|_| poisoned())?;
                    let file = files.handles.get(&req[1]).ok_or_else(bad_fd)?;
                    file.read_at(&mut bytes, req[2] as u64)?
                };
                let mut reply = vec![0, count as i64];
                reply.extend(bytes[..count].iter().map(|b| i64::from(*b)));
                Ok(reply)
            }
            103 => {
                // write: a=handle, b=offset, c=byte count, payload=bytes
                let bytes: Vec<u8> = payload.iter().map(|b| *b as u8).collect();
                let count = {
                    let files = self.files.lock().map_err(|_| poisoned())?;
                    let file = files.handles.get(&req[1]).ok_or_else(bad_fd)?;
                    file.write_at(&bytes, req[2] as u64)?
                };
                Ok(vec![0, count as i64])
            }
            104 => {
                // close: a=handle
                let mut files = self.files.lock().map_err(|_| poisoned())?;
                files.handles.remove(&req[1]).ok_or_else(bad_fd)?;
                Ok(vec![0, 0])
            }
            105 => {
                // stat: payload=path
                let metadata = std::fs::metadata(path_of(&self.root, payload))?;
                let mut reply = vec![0];
                reply.extend(stat_fields(&metadata));
                Ok(reply)
            }
            106 => {
                // fstat: a=handle
                let files = self.files.lock().map_err(|_| poisoned())?;
                let file = files.handles.get(&req[1]).ok_or_else(bad_fd)?;
                let mut reply = vec![0];
                reply.extend(stat_fields(&file.metadata()?));
                Ok(reply)
            }
            107 => {
                // chown: a=uid, b=gid, payload=path
                std::os::unix::fs::chown(
                    path_of(&self.root, payload),
                    Some(req[1] as u32),
                    Some(req[2] as u32),
                )?;
                Ok(vec![0, 0])
            }
            108 => {
                // mkdir: a=mode, payload=path
                let path = path_of(&self.root, payload);
                std::fs::DirBuilder::new()
                    .mode(req[1] as u32)
                    .create(&path)?;
                let metadata = path.metadata()?;
                let mut reply = vec![0];
                reply.extend(stat_fields(&metadata));
                Ok(reply)
            }
            109 => {
                // unlink: payload=path
                std::fs::remove_file(path_of(&self.root, payload))?;
                Ok(vec![0, 0])
            }
            110 => {
                // rename: a=old length, payload=old+new
                let split = req[1] as usize;
                if split > payload.len() {
                    return Err(std::io::Error::from_raw_os_error(22));
                }
                let (old_bytes, new_bytes) = payload.split_at(split);
                std::fs::rename(
                    path_of(&self.root, old_bytes),
                    path_of(&self.root, new_bytes),
                )?;
                Ok(vec![0, 0])
            }
            111 => {
                // rmdir: payload=path
                std::fs::remove_dir(path_of(&self.root, payload))?;
                Ok(vec![0, 0])
            }
            112 => {
                // truncate: b=size, c=target (0: a=handle, 1: payload=path)
                if req[3] == 0 {
                    let files = self.files.lock().map_err(|_| poisoned())?;
                    let file = files.handles.get(&req[1]).ok_or_else(bad_fd)?;
                    file.set_len(req[2] as u64)?;
                } else {
                    let file = OpenOptions::new()
                        .write(true)
                        .open(path_of(&self.root, payload))?;
                    file.set_len(req[2] as u64)?;
                }
                Ok(vec![0, 0])
            }
            113 => {
                // listdir: payload=path; children sorted by name, no dot entries
                let path = path_of(&self.root, payload);
                let mut entries: Vec<(Vec<u8>, i64)> = Vec::new();
                for entry in std::fs::read_dir(&path)? {
                    let entry = entry?;
                    let bytes = entry.file_name().into_encoded_bytes();
                    // The kernel synthesizes "." and ".."; a readdir reply
                    // must not repeat them.
                    if bytes == b"." || bytes == b".." {
                        continue;
                    }
                    let kind = if entry.file_type()?.is_dir() { 1 } else { 2 };
                    entries.push((bytes, kind));
                }
                entries.sort();
                let mut reply = vec![0, entries.len() as i64];
                for (bytes, kind) in entries {
                    reply.push(bytes.len() as i64);
                    reply.extend(bytes.iter().map(|b| i64::from(*b)));
                    reply.push(kind);
                }
                Ok(reply)
            }
            114 => {
                // opendir: a=Faber directory handle, payload=directory path
                // The descriptor pins this directory across rename and unlink.
                let directory = File::open(path_of(&self.root, payload))?;
                let mut files = self.files.lock().map_err(|_| poisoned())?;
                files.directories.insert(req[1], directory);
                Ok(vec![0, 0])
            }
            115 => {
                // releasedir: a=Faber directory handle
                let mut files = self.files.lock().map_err(|_| poisoned())?;
                files.directories.remove(&req[1]).ok_or_else(bad_fd)?;
                Ok(vec![0, 0])
            }
            116 => {
                // fsync: a=file handle, b=datasync flag
                let files = self.files.lock().map_err(|_| poisoned())?;
                let file = files.handles.get(&req[1]).ok_or_else(bad_fd)?;
                let synced = if req[2] == 1 {
                    file.sync_data()
                } else {
                    file.sync_all()
                };
                FILE_SYNC[usize::from(synced.is_err())].fetch_add(1, Ordering::Relaxed);
                synced?;
                Ok(vec![0, 0])
            }
            117 => {
                // fsyncdir: a=directory handle; always sync directory metadata
                let files = self.files.lock().map_err(|_| poisoned())?;
                let directory = files.directories.get(&req[1]).ok_or_else(bad_fd)?;
                let synced = directory.sync_all();
                DIR_SYNC[usize::from(synced.is_err())].fetch_add(1, Ordering::Relaxed);
                synced?;
                Ok(vec![0, 0])
            }
            _ => Err(std::io::Error::from_raw_os_error(38)),
        }
    }
}
fn bad_fd() -> std::io::Error {
    std::io::Error::from_raw_os_error(9)
}
impl HostDispatch for Backing {
    fn start(
        &self,
        request: SermoRequest,
        responses: ResponseSender,
        _cancel: Cancellation,
    ) -> Result<(), DispatchError> {
        if request.route != "fuse-spike:backing" {
            return Err(DispatchError::new(
                "fuse_unknown_effect",
                "unknown native effect",
            ));
        }
        let req =
            numbers(request.opener).map_err(|e| DispatchError::new("fuse_invalid_effect", e))?;
        // The runtime calls start while holding its conversation mutex. Reply on
        // a worker so enqueueing cannot recursively acquire that same mutex.
        let backing = BACKING
            .get()
            .ok_or_else(|| DispatchError::new("fuse_not_initialized", "backing not initialized"))?
            .clone();
        std::thread::spawn(move || {
            let reply = match backing.effect(&req) {
                Ok(reply) => reply,
                Err(error) => vec![i64::from(error.raw_os_error().unwrap_or(5)), 0],
            };
            if responses.item(Valor::from(reply)).is_ok() {
                let _ = responses.done();
            }
        });
        Ok(())
    }
}
static BACKING: OnceLock<Arc<Backing>> = OnceLock::new();

pub fn initialize(root: PathBuf) -> Result<(), String> {
    if INITIALIZED.get().is_some() {
        return Err("bridge already initialized".into());
    }
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    if !root.is_dir() {
        return Err("backing root is not a directory".into());
    }
    let backing = Arc::new(Backing {
        root,
        files: Mutex::new(Files {
            handles: HashMap::new(),
            directories: HashMap::new(),
        }),
        // Id counter 2 and one record: root inode 1 (dir, one kernel
        // lookup reference, linked, empty path).
        state: Mutex::new(vec![2, 1, 1, 1, 1, 1, 0]),
    });
    BACKING
        .set(backing.clone())
        .map_err(|_| "backing already installed")?;
    faber::install_host_dispatch(backing).map_err(|e| e.to_string())?;
    faber::install_static_routes(ROUTES).map_err(|e| e.to_string())?;
    INITIALIZED
        .set(())
        .map_err(|_| "bridge already initialized".to_string())
}

pub fn invoke(req: Vec<i64>) -> Result<Vec<i64>, String> {
    if INITIALIZED.get().is_none() {
        return Err("bridge not initialized".into());
    }
    REQUESTS.fetch_add(1, Ordering::Relaxed);
    let backing = BACKING.get().ok_or("bridge not initialized")?;
    // One request owns the state for its whole conversation: the opener is
    // read and the updated state stored under the same guard, so concurrent
    // requests cannot lose each other's bookkeeping.
    let mut state = backing
        .state
        .lock()
        .map_err(|_| "poisoned state".to_string())?;
    let opener = Valor::from(vec![Valor::from(req), Valor::from(state.clone())]);
    let mut channel = faber::frame::sermo_open("fuse-spike:request");
    faber::frame::sermo_set_opener(&mut channel, opener);
    let mut reply = None;
    while let Some(frame) = faber::frame::sermo_recv(&mut channel) {
        match frame.status {
            FrameStatus::Item => {
                if reply.is_some() {
                    return Err("multiple replies".into());
                }
                let parsed = <Vec<Vec<i64>> as faber::FromValor>::from_valor(&frame.data)
                    .ok_or("reply is not a pair of integer lists")?;
                reply = Some(parsed);
            }
            FrameStatus::Done => break,
            _ => return Err(format!("conversation failed: {:?}", frame.data)),
        }
    }
    if channel.answering_tier() != Some(faber::AnsweringTier::Static) {
        return Err("request bypassed Faber route".into());
    }
    let reply = reply.ok_or("missing reply")?;
    if reply.len() != 2 || reply[0].len() < 2 || reply[1].is_empty() {
        return Err("malformed reply frame".into());
    }
    let answer = reply[0].clone();
    *state = reply[1].clone();
    Ok(answer)
}

pub fn live_handles() -> usize {
    BACKING.get().map_or(0, |b| {
        let files = b.files.lock().unwrap();
        files.handles.len() + files.directories.len()
    })
}
pub fn requests() -> u64 {
    REQUESTS.load(Ordering::Relaxed)
}
/// Synchronization-effect counts: [file ok, file err, directory ok,
/// directory err]. Only requests that reached the native OS call count;
/// Faber-side rejections leave the counters untouched.
pub fn sync_counts() -> [u64; 4] {
    [
        FILE_SYNC[0].load(Ordering::Relaxed),
        FILE_SYNC[1].load(Ordering::Relaxed),
        DIR_SYNC[0].load(Ordering::Relaxed),
        DIR_SYNC[1].load(Ordering::Relaxed),
    ]
}

/// # Safety
/// `root` must point to `length` readable bytes for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fuse_spike_init(root: *const u8, length: usize) -> i32 {
    if root.is_null() || length > 4096 {
        return 22;
    }
    std::panic::catch_unwind(|| {
        let bytes = unsafe { std::slice::from_raw_parts(root, length) };
        use std::os::unix::ffi::OsStrExt;
        initialize(PathBuf::from(std::ffi::OsStr::from_bytes(bytes))).map_or(5, |_| 0)
    })
    .unwrap_or(5)
}

/// Callback ABI shared by the mounted shim and laptop callback smoke.
/// # Safety
/// Nonempty buffers must be valid for their lengths; result and words_written
/// must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fuse_spike_request(
    op: i64,
    handle: i64,
    offset: i64,
    length: i64,
    data: *const u8,
    data_len: usize,
    output: *mut u8,
    output_cap: usize,
    result: *mut i64,
    words: *mut i64,
    words_cap: usize,
    words_written: *mut i64,
) -> i32 {
    if result.is_null() || data_len > 1048576 || (data_len > 0 && data.is_null()) {
        return 22;
    }
    if words_cap > 0 && words.is_null() {
        return 22;
    }
    std::panic::catch_unwind(|| {
        let payload = if data_len == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(data, data_len) }
        };
        let mut req = vec![op, handle, offset, length];
        req.extend(payload.iter().map(|b| i64::from(*b)));
        let reply = match invoke(req) {
            Ok(reply) => reply,
            Err(error) => {
                eprintln!("Faber callback failed: {error}");
                return 5;
            }
        };
        if reply[0] != 0 {
            return i32::try_from(reply[0]).unwrap_or(5);
        }
        let extra = &reply[2..];
        // Word-payload operations answer integer words; read data is bytes.
        match op {
            1 | 5 | 10 | 11 | 17 | 19 => {
                if extra.len() > words_cap {
                    return 22;
                }
                for (index, word) in extra.iter().enumerate() {
                    unsafe { words.add(index).write(*word) };
                }
                if !words_written.is_null() {
                    unsafe { words_written.write(extra.len() as i64) };
                }
            }
            2 => {
                if extra.iter().any(|b| !(0..=255).contains(b)) {
                    return 5;
                }
                if extra.len() > output_cap || (!extra.is_empty() && output.is_null()) {
                    return 22;
                }
                for (index, byte) in extra.iter().enumerate() {
                    unsafe { output.add(index).write(*byte as u8) };
                }
            }
            _ => {
                if !extra.is_empty() {
                    return 5;
                }
            }
        }
        unsafe { result.write(reply[1]) };
        0
    })
    .unwrap_or(5)
}

#[unsafe(no_mangle)]
pub extern "C" fn fuse_spike_request_count() -> u64 {
    requests()
}
#[unsafe(no_mangle)]
pub extern "C" fn fuse_spike_handle_count() -> u64 {
    std::panic::catch_unwind(|| live_handles() as u64).unwrap_or(u64::MAX)
}
#[unsafe(no_mangle)]
pub extern "C" fn fuse_spike_conversation_count() -> u64 {
    faber::frame::live_conversations() as u64
}

/// # Safety
/// `out` must point to four writable `u64` words.
#[unsafe(no_mangle)]
pub extern "C" fn fuse_spike_sync_counts(out: *mut u64) {
    for (index, value) in sync_counts().into_iter().enumerate() {
        unsafe { out.add(index).write(value) };
    }
}
