//! Laptop smoke: the same exported callback ABI the Linux FUSE shim uses,
//! exercised over the whole directory-backed operation set.
use fuse_filesystem_spike as bridge;
use std::collections::HashMap;
use std::time::Instant;

unsafe extern "C" {
    fn fuse_spike_c_request(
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
    ) -> i32;
    fn fuse_spike_c_create(
        parent: i64,
        mode: i64,
        name: *const u8,
        name_len: usize,
        result: *mut i64,
        words: *mut i64,
        words_cap: usize,
        words_written: *mut i64,
    ) -> i32;
}

/// One daemon request through the real C boundary. Returns
/// (errno, result, word payload, byte payload).
fn callback(op: i64, a: i64, b: i64, c: i64, data: &[u8]) -> (i32, i64, Vec<i64>, Vec<u8>) {
    let mut output = vec![0u8; 1048576];
    let mut words = vec![0i64; 65536];
    let mut written = 0i64;
    let mut result = 0i64;
    let error = unsafe {
        fuse_spike_c_request(
            op,
            a,
            b,
            c,
            data.as_ptr(),
            data.len(),
            output.as_mut_ptr(),
            output.len(),
            &mut result,
            words.as_mut_ptr(),
            words.len(),
            &mut written,
        )
    };
    if error == 0 && written > 0 {
        words.truncate(written as usize);
    } else {
        words.clear();
    }
    if op == 2 && error == 0 {
        output.truncate(result as usize);
    } else {
        output.clear();
    }
    (error, result, words, output)
}

fn callback_create(parent: i64, mode: i64, name: &[u8]) -> (i32, i64, Vec<i64>) {
    let mut words = vec![0i64; 5];
    let mut written = 0i64;
    let mut result = 0i64;
    let error = unsafe {
        fuse_spike_c_create(
            parent,
            mode,
            name.as_ptr(),
            name.len(),
            &mut result,
            words.as_mut_ptr(),
            words.len(),
            &mut written,
        )
    };
    if error == 0 {
        words.truncate(written as usize);
    } else {
        words.clear();
    }
    (error, result, words)
}

struct Entry {
    ino: i64,
    name: Vec<u8>,
    kind: i64,
}

/// readdir words: [dir ino, parent ino, per entry: ino, name length, name, kind]
fn parse_entries(words: &[i64]) -> (i64, i64, Vec<Entry>) {
    let mut entries = Vec::new();
    let mut at = 2;
    while at < words.len() {
        let ino = words[at];
        let len = words[at + 1] as usize;
        entries.push(Entry {
            ino,
            name: words[at + 2..at + 2 + len]
                .iter()
                .map(|b| *b as u8)
                .collect(),
            kind: words[at + 2 + len],
        });
        at += 3 + len;
    }
    (words[0], words[1], entries)
}

const ENOENT: i32 = 2;
const EBADF: i32 = 9;
const EEXIST: i32 = 17;
const ENOTDIR: i32 = 20;
const EISDIR: i32 = 21;
const EINVAL: i32 = 22;
const ENOSYS: i32 = 38;
// Directory fsync support varies by backing filesystem. Linux acceptance uses
// a filesystem that supports it; on macOS preserve the host's unsupported
// result instead of treating it as a failed implementation assertion.
fn assert_directory_sync_result(error: i32) {
    #[cfg(target_os = "linux")]
    assert_eq!(error, 0);
    #[cfg(not(target_os = "linux"))]
    assert!(
        error == 0 || error == EINVAL || error == 45,
        "unexpected directory sync errno {error}"
    );
}
// The rmdir errno is the host's: Linux reports ENOTEMPTY as 39, macOS as 66.
#[cfg(target_os = "macos")]
const ENOTEMPTY: i32 = 66;
#[cfg(not(target_os = "macos"))]
const ENOTEMPTY: i32 = 39;
const S_IFMT: u32 = 0o170000;
const S_IFDIR: u32 = 0o040000;
const S_IFREG: u32 = 0o100000;

fn main() {
    let root = std::env::args_os()
        .nth(1)
        .expect("usage: fuse-filesystem-spike TEMP_BACKING_DIR");
    bridge::initialize(root.clone().into()).expect("initialize");
    use std::os::unix::fs::MetadataExt;
    let root_meta = std::fs::metadata(&root).expect("backing root");
    // Faber-side kernel lookup references: every entry reply adds one, and the
    // drain at the end forgets exactly these counts.
    let mut lookups: HashMap<i64, i64> = HashMap::new();
    let mut note = |lookups: &mut HashMap<i64, i64>, ino: i64| {
        *lookups.entry(ino).and_modify(|n| *n += 1).or_insert(1);
    };

    // Malformed and unknown requests never reach an effect.
    assert_eq!(bridge::invoke(vec![]).unwrap(), vec![22, 0]);
    assert_eq!(bridge::invoke(vec![3, 1, 0, 1, 256]).unwrap(), vec![22, 0]);
    assert_eq!(callback(99, 0, 0, 0, b"").0, ENOSYS);

    // Root: getattr and stats before any namespace work.
    let (error, _size, words, _) = callback(5, 1, 0, 0, b"");
    assert_eq!(error, 0);
    assert_eq!(words[0] as u32, root_meta.uid());
    assert_eq!(words[1] as u32, root_meta.gid());
    assert_eq!((words[2] as u32) & S_IFMT, S_IFDIR);
    assert_eq!(callback(10, 1, 0, 3, b"zzz").0, ENOENT);
    let (_, _, stats, _) = callback(19, 0, 0, 0, b"");
    assert_eq!(stats, vec![1, 0, 0]); // the root record only

    // mkdir /d and /d/sub; repeated mkdir collides; lookups reuse the inode.
    let (error, d_ino, words, _) = callback(11, 1, 0o755, 1, b"d");
    assert_eq!(error, 0);
    assert_eq!((words[3] as u32) & S_IFMT, S_IFDIR);
    assert_eq!(callback(11, 1, 0o755, 1, b"d").0, EEXIST);
    note(&mut lookups, d_ino); // the mkdir entry reply carries one reference
    let (error, seen, words, _) = callback(10, 1, 0, 1, b"d");
    assert_eq!((error, seen), (0, d_ino));
    assert_eq!((words[3] as u32) & S_IFMT, S_IFDIR);
    let (error, seen_again, _, _) = callback(10, 1, 0, 1, b"d");
    assert_eq!((error, seen_again), (0, d_ino));
    note(&mut lookups, d_ino);
    note(&mut lookups, d_ino);
    let (error, sub_ino, _, _) = callback(11, d_ino, 0o755, 3, b"sub");
    assert_eq!(error, 0);
    note(&mut lookups, sub_ino);
    assert_eq!(callback(10, 1, 0, 3, b"sub").0, ENOENT); // wrong parent
    let (_, _, stats, _) = callback(19, 0, 0, 0, b"");
    assert_eq!(stats, vec![3, 0, 0]); // root, d, sub

    // FUSE_CREATE supplies S_IFREG|permissions, unlike the permission-only
    // mode used by the daemon policy. Reproduce the raw EINVAL, then cross
    // the same mode translation as fuse.c while creating under a nested inode.
    assert_eq!(
        callback(1, sub_ino, (S_IFREG | 0o644) as i64, 9, b"typed.txt").0,
        EINVAL
    );
    let (error, nested_handle, words) =
        callback_create(sub_ino, (S_IFREG | 0o644) as i64, b"nested.txt");
    assert_eq!(error, 0);
    let nested_ino = words[0];
    note(&mut lookups, nested_ino);
    assert_eq!(callback(3, nested_handle, 0, 6, b"nested").1, 6);
    assert_eq!(callback(2, nested_handle, 0, 16, b"").3, b"nested");
    assert_eq!(callback(4, nested_handle, 0, 0, b"").0, 0);
    assert_eq!(callback(12, sub_ino, 0, 10, b"nested.txt").0, 0);
    assert_eq!(callback(8, nested_ino, 1, 0, b"").0, 0);

    // create /d/f.txt, positional writes and reads, metadata.
    let (error, handle, words, _) = callback(1, d_ino, 0o644, 5, b"f.txt");
    assert_eq!(error, 0);
    let f_ino = words[0];
    assert_eq!(words[1], 0); // size
    assert_eq!((words[4] as u32) & S_IFMT, S_IFREG);
    note(&mut lookups, f_ino);
    assert_eq!(callback(1, d_ino, 0o644, 5, b"f.txt").0, EEXIST);
    assert_eq!(callback(3, handle, 0, 5, b"hello").1, 5);
    assert_eq!(callback(3, handle, 1, 2, b"XY").1, 2);
    assert_eq!(callback(2, handle, 0, 32, b"").3, b"hXYlo");
    assert_eq!(callback(2, handle, 99, 32, b"").3, b"");
    assert_eq!(callback(2, handle, -1, 4, b"").0, EINVAL);
    let (_, reopened, _, _) = callback(6, f_ino, 0, 0, b"");
    assert!(reopened > 0);
    let (error, size, words, _) = callback(5, f_ino, 0, 0, b"");
    assert_eq!((error, size), (0, 5));
    assert_eq!(words[0] as u32, root_meta.uid());
    assert_eq!((words[2] as u32) & S_IFMT, S_IFREG);
    assert_eq!(
        callback(
            9,
            f_ino,
            root_meta.uid() as i64,
            root_meta.gid() as i64,
            b""
        )
        .0,
        0
    );
    assert_eq!(callback(9, f_ino, -1, 0, b"").0, EINVAL);

    // truncate shrinks and extends with zeros (SETATTR size).
    assert_eq!(callback(15, f_ino, 3, 0, b"").0, 0);
    assert_eq!(callback(2, handle, 0, 8, b"").3, b"hXY");
    assert_eq!(callback(15, f_ino, 5, 0, b"").0, 0);
    assert_eq!(callback(2, handle, 0, 8, b"").3, b"hXY\0\0");

    // rename inside one directory keeps the inode and the open handles.
    let mut both = b"f.txt".to_vec();
    both.extend_from_slice(b"g.txt");
    assert_eq!(callback(13, d_ino, d_ino, 5, &both).0, 0);
    assert_eq!(callback(10, d_ino, 0, 5, b"f.txt").0, ENOENT);
    let (error, g_ino, _, _) = callback(10, d_ino, 0, 5, b"g.txt");
    assert_eq!((error, g_ino), (0, f_ino));
    note(&mut lookups, f_ino);
    assert_eq!(callback(2, handle, 0, 8, b"").3, b"hXY\0\0");
    assert_eq!(callback(2, reopened, 0, 8, b"").3, b"hXY\0\0");

    // rename across directories.
    let (error, other_handle, words, _) = callback(1, d_ino, 0o644, 9, b"other.txt");
    assert_eq!(error, 0);
    let other_ino = words[0];
    note(&mut lookups, other_ino); // create entry reference
    let (error, seen, _, _) = callback(10, d_ino, 0, 9, b"other.txt");
    assert_eq!((error, seen), (0, other_ino));
    note(&mut lookups, other_ino);
    assert_eq!(callback(3, other_handle, 0, 6, b"second").1, 6);
    assert_eq!(callback(4, other_handle, 0, 0, b"").0, 0);
    let mut moved = b"other.txt".to_vec();
    moved.extend_from_slice(b"other.txt");
    assert_eq!(callback(13, d_ino, 1, 9, &moved).0, 0);
    let (error, moved_ino, _, _) = callback(10, 1, 0, 9, b"other.txt");
    assert_eq!((error, moved_ino), (0, other_ino));
    note(&mut lookups, other_ino);

    // An open file survives its own unlink, and forget reaps the pinned inode.
    let (error, victim_handle, words, _) = callback(1, d_ino, 0o644, 6, b"victim");
    assert_eq!(error, 0);
    let victim_ino = words[0];
    let (error, seen, _, _) = callback(10, d_ino, 0, 6, b"victim");
    assert_eq!(error, 0);
    assert_eq!(seen, victim_ino);
    assert_eq!(callback(3, victim_handle, 0, 5, b"alive").1, 5);
    assert_eq!(callback(21, victim_handle, 0, 0, b"").0, 0); // fsync while live
    assert_eq!(callback(21, victim_handle, 1, 0, b"").0, 0); // Faber selects fdatasync
    assert_eq!(callback(21, victim_handle, 2, 0, b"").0, EINVAL);
    assert_eq!(callback(21, victim_handle, 0, 1, b"x").0, EINVAL);
    assert_eq!(callback(12, d_ino, 0, 6, b"victim").0, 0);
    assert_eq!(callback(3, victim_handle, 5, 5, b"again").1, 5);
    assert_eq!(callback(21, victim_handle, 0, 0, b"").0, 0); // pinned after unlink
    assert_eq!(callback(2, victim_handle, 0, 16, b"").3, b"aliveagain");
    let (error, size, _, _) = callback(5, victim_ino, 0, 0, b""); // fstat through the handle
    assert_eq!((error, size), (0, 10));
    assert_eq!(callback(10, d_ino, 0, 6, b"victim").0, ENOENT);
    assert_eq!(callback(4, victim_handle, 0, 0, b"").0, 0);
    assert_eq!(callback(21, victim_handle, 0, 0, b"").0, EBADF);
    let (_, _, stats, _) = callback(19, 0, 0, 0, b"");
    assert!(stats[0] > 0); // still pinned by two lookup references
    assert_eq!(callback(8, victim_ino, 1, 0, b"").0, 0);
    assert_eq!(callback(8, victim_ino, 1, 0, b"").0, 0);
    let (_, _, stats, _) = callback(19, 0, 0, 0, b"");
    assert_eq!(stats[1..], [2, 0].to_vec()); // only the two open file handles

    // opendir/readdir with continuation offsets, kinds and releasedir.
    let (error, big_ino, _, _) = callback(11, 1, 0o755, 3, b"big");
    assert_eq!(error, 0);
    note(&mut lookups, big_ino);
    for letter in b'a'..=b'z' {
        let (error, file_handle, words, _) = callback(1, big_ino, 0o644, 1, &[letter]);
        assert_eq!(error, 0);
        note(&mut lookups, words[0]); // create entry reference
        note(&mut lookups, callback(10, big_ino, 0, 1, &[letter]).1);
        assert_eq!(callback(4, file_handle, 0, 0, b"").0, 0);
    }
    let (error, dir_handle, _, _) = callback(16, big_ino, 0, 0, b"");
    assert_eq!(error, 0);
    assert_eq!(callback(16, f_ino, 0, 0, b"").0, ENOTDIR); // opendir on a file
    assert_eq!(callback(6, d_ino, 0, 0, b"").0, EISDIR); // open on a directory
    let (error, count, words, _) = callback(17, dir_handle, 0, 10, b"");
    assert_eq!(error, 0);
    assert_eq!(count, 10);
    let (dir_ino, parent_ino, entries) = parse_entries(&words);
    assert_eq!((dir_ino, parent_ino), (big_ino, 1));
    assert_eq!(
        entries.iter().map(|e| e.name[0]).collect::<Vec<_>>(),
        (b'a'..=b'j').collect::<Vec<_>>()
    );
    assert!(entries.iter().all(|e| e.ino > 0 && e.kind == 2));
    let (error, count, words, _) = callback(17, dir_handle, 10, 10, b"");
    assert_eq!((error, count), (0, 10));
    let (_, _, entries) = parse_entries(&words);
    assert_eq!(
        entries.iter().map(|e| e.name[0]).collect::<Vec<_>>(),
        (b'k'..=b't').collect::<Vec<_>>()
    );
    let (error, count, words, _) = callback(17, dir_handle, 20, 128, b"");
    assert_eq!((error, count), (0, 6));
    let (_, _, entries) = parse_entries(&words);
    assert_eq!(
        entries.iter().map(|e| e.name[0]).collect::<Vec<_>>(),
        (b'u'..=b'z').collect::<Vec<_>>()
    );
    assert_eq!(callback(17, dir_handle, 26, 128, b"").1, 0);
    assert_eq!(callback(4, dir_handle, 0, 0, b"").0, EBADF);
    assert_eq!(callback(18, dir_handle, 0, 0, b"").0, 0);
    assert_eq!(callback(17, dir_handle, 0, 10, b"").0, EBADF);
    assert_eq!(callback(18, dir_handle, 0, 0, b"").0, EBADF);
    assert_eq!(callback(22, dir_handle, 0, 0, b"").0, EBADF);

    // A native directory descriptor remains pinned across rename and rmdir.
    let (error, pinned_dir_ino, _, _) = callback(11, 1, 0o755, 7, b"syncdir");
    assert_eq!(error, 0);
    note(&mut lookups, pinned_dir_ino);
    let (error, pinned_dir, _, _) = callback(16, pinned_dir_ino, 0, 0, b"");
    assert_eq!(error, 0);
    assert_directory_sync_result(callback(22, pinned_dir, 0, 0, b"").0);
    assert_directory_sync_result(callback(22, pinned_dir, 1, 0, b"").0);
    assert_eq!(callback(22, pinned_dir, 2, 0, b"").0, EINVAL);
    assert_eq!(callback(22, pinned_dir, 0, 1, b"x").0, EINVAL);
    let mut moved_dir = b"syncdir".to_vec();
    moved_dir.extend_from_slice(b"syncdir-moved");
    assert_eq!(callback(13, 1, 1, 7, &moved_dir).0, 0);
    assert_directory_sync_result(callback(22, pinned_dir, 0, 0, b"").0);
    assert_eq!(callback(14, 1, 0, 13, b"syncdir-moved").0, 0);
    assert_directory_sync_result(callback(22, pinned_dir, 0, 0, b"").0);
    assert_eq!(callback(18, pinned_dir, 0, 0, b"").0, 0);
    assert_eq!(callback(22, pinned_dir, 0, 0, b"").0, EBADF);
    assert_eq!(callback(8, pinned_dir_ino, 1, 0, b"").0, 0);

    // Directory listings carry kinds; a nested directory shows as one.
    let (error, d_dir, _, _) = callback(16, d_ino, 0, 0, b"");
    assert_eq!(error, 0);
    let (error, count, words, _) = callback(17, d_dir, 0, 128, b"");
    assert_eq!((error, count), (0, 2));
    let (dir_ino, parent_ino, entries) = parse_entries(&words);
    assert_eq!((dir_ino, parent_ino), (d_ino, 1));
    assert_eq!(entries[0].name, b"g.txt");
    assert_eq!(entries[0].kind, 2);
    assert_eq!(entries[1].name, b"sub");
    assert_eq!(entries[1].kind, 1);
    assert_eq!(callback(18, d_dir, 0, 0, b"").0, 0);

    // rmdir: ENOTEMPTY until empty, then gone.
    assert_eq!(callback(14, 1, 0, 1, b"d").0, ENOTEMPTY);
    assert_eq!(callback(14, 1, 0, 3, b"big").0, ENOTEMPTY);
    let (error, empty_ino, _, _) = callback(11, d_ino, 0o755, 5, b"empty");
    assert_eq!(error, 0);
    assert_eq!(callback(14, d_ino, 0, 5, b"empty").0, 0);
    assert_eq!(callback(8, empty_ino, 1, 0, b"").0, 0); // release the mkdir entry
    assert_eq!(callback(14, d_ino, 0, 5, b"empty").0, ENOENT);

    // Names are policy: empty, over-long, NUL or slash components, bad modes.
    assert_eq!(callback(10, 1, 0, 0, b"").0, EINVAL);
    assert_eq!(callback(1, 1, 0o644, 2, b"a/b").0, EINVAL);
    assert_eq!(callback(1, 1, 0o644, 2, &[0, 0]).0, EINVAL);
    assert_eq!(callback(1, 1, 4096, 1, b"x").0, EINVAL);
    assert_eq!(callback(13, 1, 1, 0, b"").0, EINVAL);
    assert_eq!(callback(5, 999, 0, 0, b"").0, ENOENT);
    assert_eq!(callback(4, 12345, 0, 0, b"").0, EBADF);

    // Release the two surorchestratorng file handles from the rename checks.
    assert_eq!(callback(4, handle, 0, 0, b"").0, 0);
    assert_eq!(callback(4, reopened, 0, 0, b"").0, 0);

    // Eight concurrent readers with independent handles, each pinned by its
    // own lookup.
    let idle = faber::frame::live_conversations();
    let g_clone = f_ino;
    let workers: Vec<_> = (0..8)
        .map(|_| {
            std::thread::spawn(move || {
                let (error, seen, _, _) = callback(10, d_ino, 0, 5, b"g.txt");
                assert_eq!(error, 0);
                assert_eq!(seen, g_clone);
                let (error, reader, _, _) = callback(6, g_clone, 0, 0, b"");
                assert_eq!(error, 0);
                for _ in 0..25 {
                    assert_eq!(callback(2, reader, 0, 8, b"").3, b"hXY\0\0");
                }
                assert_eq!(callback(4, reader, 0, 0, b"").0, 0);
            })
        })
        .collect();
    for worker in workers {
        worker.join().expect("concurrent callbacks");
    }
    for _ in 0..8 {
        note(&mut lookups, f_ino);
    }
    assert_eq!(faber::frame::live_conversations(), idle);
    assert_eq!(bridge::live_handles(), 0);

    // Conversation-rate sample on the effect-free root stat op.
    let before = bridge::requests();
    let start = Instant::now();
    for _ in 0..100 {
        assert_eq!(callback(7, 0, 0, 0, b"").0, 0);
    }
    let elapsed = start.elapsed().as_nanos();
    assert_eq!(bridge::requests() - before, 100);
    assert_eq!(faber::frame::live_conversations(), idle);

    // A newly returned directory entry with no subsequent FORGET simulates
    // the Linux unmount case: the destroy path must reap its inode itself.
    let (error, unforgotten_ino, _, _) = callback(11, 1, 0o755, 11, b"unforgotten");
    assert_eq!(error, 0);
    assert!(unforgotten_ino > 1);
    note(&mut lookups, 1); // the kernel's mount-time root reference
    for (ino, count) in &lookups {
        assert_eq!(callback(8, *ino, *count, 0, b"").0, 0);
    }
    let (_, _, stats, _) = callback(19, 0, 0, 0, b"");
    assert_eq!(
        stats,
        vec![1, 0, 0],
        "unforgotten inode should remain before destroy"
    );
    // Operation 20 is the Faber teardown invoked by fuse's destroy callback.
    assert_eq!(callback(20, 0, 0, 0, b"").0, 0);
    let (_, _, stats, _) = callback(19, 0, 0, 0, b"");
    assert_eq!(stats, vec![0, 0, 0], "destroy must release every inode");

    assert_eq!(bridge::live_handles(), 0);
    // Faber-path synchronization counts: exactly the three live/pinned file
    // syncs and the four pinned-directory effect calls above reached the
    // native OS call; malformed and stale requests were rejected by Faber
    // beforehand and never move the counters. Directory sync may fail off
    // Linux (EINVAL/ENOTSUP), so only the family total is asserted there.
    let sync = bridge::sync_counts();
    assert_eq!(
        [sync[0], sync[1], sync[2] + sync[3]],
        [3, 0, 4],
        "unexpected synchronization counts"
    );
    #[cfg(target_os = "linux")]
    assert_eq!(sync[3], 0, "directory sync must succeed on Linux");
    let mut letters: Vec<String> = (b'a'..=b'z').map(|b| (b as char).to_string()).collect();
    letters.sort();
    println!(
        "{{\"status\":\"pass\",\"mode\":\"c-callback-smoke-unmounted\",\"requests\":{},\"live_handles\":{},\"live_conversations\":{},\"live_inodes\":0,\"sync_counts\":{:?},\"callback_samples\":100,\"callback_total_ns\":{},\"callback_mean_ns\":{},\"mounted\":false,\"performance_acceptance\":\"not_run\",\"operations\":[\"getattr\",\"stats\",\"lookup\",\"mkdir\",\"create\",\"create_nested_mode_translation\",\"read\",\"write\",\"chown\",\"truncate\",\"rename_same_dir\",\"rename_across_dirs\",\"unlink_open_file\",\"file_fsync_fdatasync_after_unlink\",\"opendir\",\"fsyncdir_pinned_rename_unlink\",\"readdir_continuation\",\"releasedir\",\"rmdir\",\"forget\",\"concurrent_readers\",\"destroy_inode_drain\"],\"big_dir_entries\":{}}}",
        bridge::requests(),
        bridge::live_handles(),
        faber::frame::live_conversations(),
        sync,
        elapsed,
        elapsed / 100,
        letters.len()
    );
}
