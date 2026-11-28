/* Directory-backed Linux/macFUSE adapter. FUSE ABI translation only: every
 * policy decision (validation, inode table, lookup/forget accounting, handle
 * lifetimes, error choice) is made by the Faber handler behind the bridge. */
#define _GNU_SOURCE
#define FUSE_USE_VERSION 31
#define _FILE_OFFSET_BITS 64
#ifdef __APPLE__
/* This adapter uses libfuse3's portable stat ABI, not Darwin attribute extensions. */
#define FUSE_DARWIN_ENABLE_EXTENSIONS 0
#endif
#include <fuse_lowlevel.h>
#include <errno.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "bridge.h"

/* The daemon protocol caps one readdir reply at this many entries; the word
 * buffer must hold the two leading inodes plus name-limited entries. */
enum { READDIR_CAP = 128, READDIR_NAME_MAX = 255 };
#define READDIR_WORDS ((size_t)(2 * READDIR_CAP * (2 + READDIR_NAME_MAX) + 2))

static int request(int op, int64_t handle, int64_t offset, int64_t length,
    const void *data, size_t size, void *out, size_t capacity, int64_t *result,
    int64_t *words, size_t words_cap) {
    return fuse_spike_request(op, handle, offset, length, data, size, out, capacity,
        result, words, words_cap, NULL);
}
/* One stat reply: size in *result, uid/gid/mode words from the handler. */
static void fill_attributes(struct stat *st, fuse_ino_t ino, int64_t size, const int64_t *owner) {
    memset(st, 0, sizeof(*st));
    st->st_ino = ino;
    st->st_mode = (mode_t)owner[2];
    st->st_nlink = S_ISDIR(st->st_mode) ? 2 : 1;
    st->st_uid = (uid_t)owner[0];
    st->st_gid = (gid_t)owner[1];
    st->st_size = size;
}
static void lookup(fuse_req_t req, fuse_ino_t parent, const char *name) {
    int64_t words[4] = {0}; /* size, uid, gid, mode */
    int64_t ino = 0;
    int error = request(10, (int64_t)parent, 0, (int64_t)strlen(name), name, strlen(name),
        NULL, 0, &ino, words, 4);
    if (error) { fuse_reply_err(req, error); return; }
    struct fuse_entry_param entry = {0};
    entry.ino = (fuse_ino_t)ino;
    fill_attributes(&entry.attr, entry.ino, words[0], words + 1);
    fuse_reply_entry(req, &entry);
}
static void getattr_cb(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi) {
    (void)fi;
    int64_t words[3] = {0}; /* uid, gid, mode */
    int64_t size = 0;
    int error = request(5, (int64_t)ino, 0, 0, NULL, 0, NULL, 0, &size, words, 3);
    if (error) { fuse_reply_err(req, error); return; }
    struct stat st;
    fill_attributes(&st, ino, size, words);
    fuse_reply_attr(req, &st, 0);
}
static void setattr_cb(fuse_req_t req, fuse_ino_t ino, struct stat *attr, int to_set, struct fuse_file_info *fi) {
    (void)fi;
    /* Permission bits, timestamps and the other attribute families stay
       explicitly unsupported until their Faber operations exist. */
    if (to_set & ~(FUSE_SET_ATTR_UID | FUSE_SET_ATTR_GID | FUSE_SET_ATTR_SIZE)) {
        fuse_reply_err(req, ENOSYS);
        return;
    }
    int64_t ignored = 0;
    if (to_set & FUSE_SET_ATTR_SIZE) {
        int error = request(15, (int64_t)ino, (int64_t)attr->st_size, 0, NULL, 0, NULL, 0,
            &ignored, NULL, 0);
        if (error) { fuse_reply_err(req, error); return; }
    }
    if (to_set & (FUSE_SET_ATTR_UID | FUSE_SET_ATTR_GID)) {
        int64_t words[3] = {0};
        int error = request(5, (int64_t)ino, 0, 0, NULL, 0, NULL, 0, &ignored, words, 3);
        if (error) { fuse_reply_err(req, error); return; }
        int64_t uid = to_set & FUSE_SET_ATTR_UID ? (int64_t)attr->st_uid : words[0];
        int64_t gid = to_set & FUSE_SET_ATTR_GID ? (int64_t)attr->st_gid : words[1];
        error = request(9, (int64_t)ino, uid, gid, NULL, 0, NULL, 0, &ignored, NULL, 0);
        if (error) { fuse_reply_err(req, error); return; }
    }
    getattr_cb(req, ino, NULL);
}
static void mkdir_cb(fuse_req_t req, fuse_ino_t parent, const char *name, mode_t mode) {
    int64_t words[4] = {0}; /* size, uid, gid, mode */
    int64_t ino = 0;
    int error = request(11, (int64_t)parent, (int64_t)mode, (int64_t)strlen(name), name,
        strlen(name), NULL, 0, &ino, words, 4);
    if (error) { fuse_reply_err(req, error); return; }
    struct fuse_entry_param entry = {0};
    entry.ino = (fuse_ino_t)ino;
    fill_attributes(&entry.attr, entry.ino, words[0], words + 1);
    fuse_reply_entry(req, &entry);
}
static void unlink_cb(fuse_req_t req, fuse_ino_t parent, const char *name) {
    int64_t ignored = 0;
    fuse_reply_err(req, request(12, (int64_t)parent, 0, (int64_t)strlen(name), name,
        strlen(name), NULL, 0, &ignored, NULL, 0));
}
static void rmdir_cb(fuse_req_t req, fuse_ino_t parent, const char *name) {
    int64_t ignored = 0;
    fuse_reply_err(req, request(14, (int64_t)parent, 0, (int64_t)strlen(name), name,
        strlen(name), NULL, 0, &ignored, NULL, 0));
}
static void rename_cb(fuse_req_t req, fuse_ino_t parent, const char *name,
    fuse_ino_t newparent, const char *newname, unsigned int flags) {
    /* RENAME_EXCHANGE and RENAME_NOREPLACE are not part of this rung. */
    if (flags != 0) { fuse_reply_err(req, EINVAL); return; }
    size_t old_len = strlen(name), new_len = strlen(newname);
    char *both = malloc(old_len + new_len);
    if (!both) { fuse_reply_err(req, ENOMEM); return; }
    memcpy(both, name, old_len);
    memcpy(both + old_len, newname, new_len);
    int64_t ignored = 0;
    int error = request(13, (int64_t)parent, (int64_t)newparent, (int64_t)old_len, both,
        old_len + new_len, NULL, 0, &ignored, NULL, 0);
    free(both);
    fuse_reply_err(req, error);
}
static void opendir_cb(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi) {
    int64_t dir = 0;
    int error = request(16, (int64_t)ino, 0, 0, NULL, 0, NULL, 0, &dir, NULL, 0);
    if (error) { fuse_reply_err(req, error); return; }
    fi->fh = (uint64_t)dir;
    fuse_reply_open(req, fi);
}
/* Continuation offsets are indexes over ".", "..", then the sorted children:
 * the d_off handed back for entry i is i + 1, and the kernel replays from it.
 * The handler's offset counts children only (dots excluded): child g is
 * dot-position g + 2, so a replay at dot-position off resumes from child
 * off - 2, and off 0 or 1 still emits the dots first. */
static void readdir_cb(fuse_req_t req, fuse_ino_t ino, size_t size, off_t off,
    struct fuse_file_info *fi) {
    if (size == 0) { fuse_reply_buf(req, NULL, 0); return; }
    int64_t skip = off >= 2 ? off - 2 : 0;
    int64_t *words = malloc(sizeof(int64_t) * READDIR_WORDS);
    char *buf = malloc(size);
    if (!words || !buf) {
        free(words);
        free(buf);
        fuse_reply_err(req, ENOMEM);
        return;
    }
    int64_t count = 0;
    int error = request(17, (int64_t)fi->fh, skip, READDIR_CAP, NULL, 0, NULL, 0,
        &count, words, READDIR_WORDS);
    if (error) {
        free(words);
        free(buf);
        fuse_reply_err(req, error);
        return;
    }
    char *at = buf;
    size_t left = size;
    int64_t index = off;
    /* words[0] is this directory's inode (for "."), words[1] its parent's
       (for ".."). */
    while (index == 0 || index == 1) {
        struct stat st;
        memset(&st, 0, sizeof(st));
        st.st_ino = index == 0 ? ino : (fuse_ino_t)words[1];
        st.st_mode = S_IFDIR | 0755;
        size_t fit = fuse_add_direntry(req, at, left, index == 0 ? "." : "..", &st, index + 1);
        if (fit > left) { break; }
        at += fit;
        left -= fit;
        index++;
    }
    /* The handler already skipped `skip` children, so every reply entry is
       new; a child never fits when a dot did not, so a broken dot round ends
       with this loop breaking immediately too. Reply entry k is child
       skip + k at dot-position skip + k + 2, so its d_off is skip + k + 3. */
    int64_t at_word = 2; /* past the two leading inodes */
    for (int64_t k = 0; k < count; k++) {
        int64_t name_len = words[at_word + 1];
        if (name_len < 1 || name_len > READDIR_NAME_MAX) { break; }
        char name[READDIR_NAME_MAX + 1];
        for (int64_t j = 0; j < name_len; j++) {
            name[j] = (char)words[at_word + 2 + j];
        }
        name[name_len] = '\0';
        struct stat st;
        memset(&st, 0, sizeof(st));
        st.st_ino = (fuse_ino_t)words[at_word];
        st.st_mode = words[at_word + 2 + name_len] == 1
            ? S_IFDIR | 0755 : S_IFREG | 0644;
        size_t fit = fuse_add_direntry(req, at, left, name, &st, skip + k + 3);
        if (fit > left) { break; }
        at += fit;
        left -= fit;
        at_word += 3 + name_len;
    }
    fuse_reply_buf(req, buf, size - left);
    free(words);
    free(buf);
}
static void releasedir_cb(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi) {
    (void)ino;
    int64_t ignored = 0;
    fuse_reply_err(req, request(18, (int64_t)fi->fh, 0, 0, NULL, 0, NULL, 0, &ignored, NULL, 0));
}
static void fsync_cb(fuse_req_t req, fuse_ino_t ino, int datasync,
    struct fuse_file_info *fi) {
    (void)ino;
    int64_t ignored = 0;
    fuse_reply_err(req, request(21, (int64_t)fi->fh, (int64_t)datasync, 0,
        NULL, 0, NULL, 0, &ignored, NULL, 0));
}
static void fsyncdir_cb(fuse_req_t req, fuse_ino_t ino, int datasync,
    struct fuse_file_info *fi) {
    (void)ino;
    int64_t ignored = 0;
    fuse_reply_err(req, request(22, (int64_t)fi->fh, (int64_t)datasync, 0,
        NULL, 0, NULL, 0, &ignored, NULL, 0));
}
static void create(fuse_req_t req, fuse_ino_t parent, const char *name, mode_t mode,
    struct fuse_file_info *fi) {
    int64_t words[5] = {0}; /* ino, size, uid, gid, mode */
    int64_t handle = 0;
    int error = request(1, (int64_t)parent, fuse_spike_create_mode((int64_t)mode),
        (int64_t)strlen(name), name, strlen(name), NULL, 0, &handle, words, 5);
    if (error) { fuse_reply_err(req, error); return; }
    fi->fh = (uint64_t)handle;
    fi->direct_io = 1;
    struct fuse_entry_param entry = {0};
    entry.ino = (fuse_ino_t)words[0];
    fill_attributes(&entry.attr, entry.ino, words[1], words + 2);
    if (fuse_reply_create(req, &entry, fi) != 0) {
        int64_t ignored;
        (void)request(4, handle, 0, 0, NULL, 0, NULL, 0, &ignored, NULL, 0);
    }
}
static void open_cb(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi) {
    int64_t handle = 0;
    int error = request(6, (int64_t)ino, 0, 0, NULL, 0, NULL, 0, &handle, NULL, 0);
    if (error) { fuse_reply_err(req, error); return; }
    fi->fh = (uint64_t)handle;
    fi->direct_io = 1;
    if (fuse_reply_open(req, fi) != 0) {
        int64_t ignored;
        (void)request(4, handle, 0, 0, NULL, 0, NULL, 0, &ignored, NULL, 0);
    }
}
static void read_cb(fuse_req_t req, fuse_ino_t ino, size_t size, off_t offset,
    struct fuse_file_info *fi) {
    (void)ino;
    if (size > 1048576) { fuse_reply_err(req, EINVAL); return; }
    char *buffer = malloc(size ? size : 1);
    if (!buffer) { fuse_reply_err(req, ENOMEM); return; }
    int64_t count = 0;
    int error = request(2, (int64_t)fi->fh, (int64_t)offset, (int64_t)size, NULL, 0, buffer,
        size, &count, NULL, 0);
    if (error) { fuse_reply_err(req, error); } else { fuse_reply_buf(req, buffer, (size_t)count); }
    free(buffer);
}
static void write_cb(fuse_req_t req, fuse_ino_t ino, const char *buffer, size_t size,
    off_t offset, struct fuse_file_info *fi) {
    (void)ino;
    int64_t count = 0;
    int error = request(3, (int64_t)fi->fh, (int64_t)offset, (int64_t)size, buffer, size,
        NULL, 0, &count, NULL, 0);
    if (error) { fuse_reply_err(req, error); } else { fuse_reply_write(req, (size_t)count); }
}
static void release_cb(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi) {
    (void)ino;
    int64_t ignored = 0;
    fuse_reply_err(req, request(4, (int64_t)fi->fh, 0, 0, NULL, 0, NULL, 0, &ignored, NULL, 0));
}
static void forget(fuse_req_t req, fuse_ino_t ino, uint64_t nlookup) {
    int64_t ignored = 0;
    (void)request(8, (int64_t)ino, (int64_t)nlookup, 0, NULL, 0, NULL, 0, &ignored, NULL, 0);
    fuse_reply_none(req);
}
static void destroy_cb(void *userdata) {
    (void)userdata;
    /* The kernel may retain inode references without sending FORGET at
       unmount. Let Faber tear down its entire inode table before final stats. */
    int64_t drain[3] = {0};
    int64_t ignored = 0;
    (void)request(19, 0, 0, 0, NULL, 0, NULL, 0, &ignored, drain, 3);
    fprintf(stderr, "FUSE_SPIKE_PRESTATS %lld %lld %lld\n",
        (long long)drain[0], (long long)drain[1], (long long)drain[2]);
    (void)request(20, 0, 0, 0, NULL, 0, NULL, 0, &ignored, NULL, 0);
    (void)request(19, 0, 0, 0, NULL, 0, NULL, 0, &ignored, drain, 3);
    fprintf(stderr, "FUSE_SPIKE_STATS %llu %llu %llu %lld\n",
        (unsigned long long)fuse_spike_request_count(),
        (unsigned long long)fuse_spike_handle_count(),
        (unsigned long long)fuse_spike_conversation_count(),
        (long long)drain[0]);
    uint64_t counts[4] = {0};
    fuse_spike_sync_counts(counts);
    fprintf(stderr, "FUSE_SPIKE_SYNC %llu %llu %llu %llu\n",
        (unsigned long long)counts[0], (unsigned long long)counts[1],
        (unsigned long long)counts[2], (unsigned long long)counts[3]);
}
static const struct fuse_lowlevel_ops operations = {
    .destroy = destroy_cb,
    .lookup = lookup, .forget = forget, .getattr = getattr_cb, .setattr = setattr_cb,
    .mkdir = mkdir_cb, .unlink = unlink_cb, .rmdir = rmdir_cb, .rename = rename_cb,
    .opendir = opendir_cb, .readdir = readdir_cb, .releasedir = releasedir_cb,
    .create = create, .open = open_cb, .read = read_cb, .write = write_cb,
    .release = release_cb, .fsync = fsync_cb, .fsyncdir = fsyncdir_cb,
};
int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) { return 2; } /* BACKING_DIR MOUNTPOINT [fskit|kernel] */
    const char *options = "default_permissions";
    if (argc == 4) {
        if (!strcmp(argv[3], "fskit")) {
#ifdef __APPLE__
            options = "default_permissions,backend=fskit,volname=FaberFuseSpike,daemon_timeout=10";
#else
            return 2;
#endif
        } else if (strcmp(argv[3], "kernel")) { return 2; }
    }
    if (fuse_spike_init((const uint8_t *)argv[1], strlen(argv[1]))) { return 1; }
    struct fuse_args args = FUSE_ARGS_INIT(0, NULL);
    if (fuse_opt_add_arg(&args, argv[0]) || fuse_opt_add_arg(&args, "-o") || fuse_opt_add_arg(&args, options)) { fuse_opt_free_args(&args); return 1; }
    if (getenv("FUSE_SPIKE_DEBUG") && fuse_opt_add_arg(&args, "-d")) { fuse_opt_free_args(&args); return 1; }
    struct fuse_session *session = fuse_session_new(&args, &operations, sizeof(operations), NULL);
    if (!session) { fuse_opt_free_args(&args); return 1; }
    int result = 1;
    if (!fuse_set_signal_handlers(session)) {
        if (!fuse_session_mount(session, argv[2])) {
            result = fuse_session_loop(session);
            fuse_session_unmount(session);
        }
        fuse_remove_signal_handlers(session);
    }
    fuse_session_destroy(session);
    fuse_opt_free_args(&args);
    return result != 0;
}
