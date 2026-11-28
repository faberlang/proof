#!/usr/bin/env bash
# Written without executing the build; see README.md before running on Linux.
set -euo pipefail
umask 077

readonly LIBFUSE_VERSION='3.18.3'
readonly LIBFUSE_REVISION="fuse-${LIBFUSE_VERSION}"
readonly LIBFUSE_URL="https://github.com/libfuse/libfuse/archive/refs/tags/${LIBFUSE_REVISION}.tar.gz"
# Authenticated 2026-10-30 on hub against an independent party: these are the exact artifacts
# Arch Linux packages (gitlab.archlinux.org/archlinux/packaging/packages/{fuse3,fio} PKGBUILD).
# libfuse: the tag archive's BLAKE2b matched Arch's b2sums (9247827434834a9f...); its SHA-256 below.
# fio: the tag zip's SHA-256 matched Arch's sha256sums. Literals only: never from the download or env.
readonly LIBFUSE_SHA256='a26f46edc8db4e2cbf1b46d36d3e18ea208871671e56434d9ceb8f7887a690d2'
readonly FIO_VERSION='3.42'
readonly FIO_URL="https://github.com/axboe/fio/archive/fio-${FIO_VERSION}.zip"
readonly FIO_SHA256='d8778af585ec6d10fc546df8fc73c1646c9e5b40fada7f175cb020d2dbb0fcf3'
readonly MESON_VERSION='1.9.1'
readonly NINJA_VERSION='1.13.0'

fail() { printf 'baseline build: %s\n' "$*" >&2; exit 1; }

[[ $# == 1 && $1 == /* && $1 != / ]] || fail 'usage: build.sh /absolute/empty/prefix'
[[ $(uname -s) == Linux ]] || fail 'this build is Linux-only'
for pin in LIBFUSE_SHA256 FIO_SHA256; do
    [[ ${!pin} =~ ^[[:xdigit:]]{64}$ ]] || fail \
        "$pin is an unresolved checksum placeholder. Authenticate the release checksum, pin it in build.sh, review/commit that edit, then rerun. No download or build was attempted."
done
for command in python3 gcc g++ make pkg-config curl tar sha256sum findmnt install; do
    command -v "$command" >/dev/null || fail "missing prerequisite: $command"
done
readonly JOBS="${JOBS:-2}"
[[ $JOBS =~ ^[1-9][0-9]*$ ]] || fail 'JOBS must be a positive integer'
readonly HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
mkdir -p -- "$1"
readonly PREFIX="$(cd -- "$1" && pwd -P)"
[[ $PREFIX != / ]] || fail 'refusing the filesystem root as prefix'
[[ -z $(find "$PREFIX" -mindepth 1 -maxdepth 1 -print -quit) ]] || \
    fail 'prefix must be empty; preserve an old build/receipt and choose a fresh prefix'
mkdir -p "$PREFIX/archives" "$PREFIX/src" "$PREFIX/build" "$PREFIX/bin" "$PREFIX/backing"

fetch_verified() {
    local url=$1 checksum=$2 archive=$3
    curl --fail --location --show-error --proto '=https' --proto-redir '=https' \
        --connect-timeout 30 --max-time 600 --retry 2 --output "$archive.part" "$url"
    printf '%s  %s\n' "$checksum" "$archive.part" | sha256sum --check --strict -
    mv -- "$archive.part" "$archive"
}
# Verify BOTH archives before unpacking either one. A failed check is fatal.
fetch_verified "$LIBFUSE_URL" "$LIBFUSE_SHA256" "$PREFIX/archives/libfuse.tar.gz"
fetch_verified "$FIO_URL" "$FIO_SHA256" "$PREFIX/archives/fio.zip"
mkdir "$PREFIX/src/libfuse" "$PREFIX/src/fio"
tar -xzf "$PREFIX/archives/libfuse.tar.gz" --strip-components=1 -C "$PREFIX/src/libfuse"
# The fio archive is a zip with one top-level directory: extract it without that directory.
python3 - "$PREFIX/archives/fio.zip" "$PREFIX/src/fio" <<'PY'
import sys, zipfile, pathlib
src, dest = sys.argv[1], pathlib.Path(sys.argv[2])
with zipfile.ZipFile(src) as z:
    for info in z.infolist():
        parts = pathlib.PurePosixPath(info.filename).parts[1:]
        if not parts or '..' in parts:
            continue
        target = dest.joinpath(*parts)
        if info.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(z.read(info))
        mode = (info.external_attr >> 16) & 0o777
        if mode:
            target.chmod(mode)
PY

python3 -m venv "$PREFIX/venv"
"$PREFIX/venv/bin/python" -m pip install --disable-pip-version-check --no-deps \
    --only-binary=:all: "meson==$MESON_VERSION" "ninja==$NINJA_VERSION"
export PATH="$PREFIX/venv/bin:$PATH"
# Do not inherit caller-supplied optimization/link flags into a recorded build.
export CC=gcc CXX=g++ CFLAGS='' CXXFLAGS='' CPPFLAGS='' LDFLAGS=''
# utils=false avoids installing a mount helper/udev rules. Use the HOST's
# setuid fusermount3; never try to manufacture a privileged helper here.
meson_options=(
    "--prefix=$PREFIX/libfuse" '--libdir=lib' '--buildtype=release'
    '--wrap-mode=nodownload' '-Ddefault_library=shared'
    '-Dexamples=true' '-Dtests=false' '-Dutils=false' '-Duseroot=false'
)
meson setup "$PREFIX/build/libfuse" "$PREFIX/src/libfuse" "${meson_options[@]}"
meson compile -C "$PREFIX/build/libfuse" --jobs "$JOBS"
# An unexpected install permission error must fail, never auto-escalate.
MESON_ROOT_CMD='' meson install -C "$PREFIX/build/libfuse" --no-rebuild
for arm in passthrough_ll passthrough_hp; do
    [[ -x $PREFIX/build/libfuse/example/$arm ]] || fail "missing built example: $arm"
    install -m 755 "$PREFIX/build/libfuse/example/$arm" "$PREFIX/bin/$arm"
done
fio_options=("--prefix=$PREFIX/fio" '--disable-native')
(
    cd "$PREFIX/src/fio"
    ./configure "${fio_options[@]}"
    make -j "$JOBS"
    install -m 755 fio "$PREFIX/bin/fio"
)

export LD_LIBRARY_PATH="$PREFIX/libfuse/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[[ $(meson --version) == "$MESON_VERSION" ]] || fail 'meson version differs from pin'
# The PyPI Ninja executable may include a downstream suffix in --version;
# check exact distribution versions and record the actual executable versions.
"$PREFIX/venv/bin/python" - "$MESON_VERSION" "$NINJA_VERSION" <<'PY'
from importlib.metadata import version
import sys
for package, expected in zip(('meson', 'ninja'), sys.argv[1:]):
    actual = version(package)
    if actual != expected:
        raise SystemExit(f'{package} distribution version {actual!r} differs from pin {expected!r}')
PY
[[ $("$PREFIX/bin/fio" --version) == "fio-$FIO_VERSION" ]] || fail 'fio version differs from pin'
[[ $(PKG_CONFIG_PATH='' PKG_CONFIG_LIBDIR="$PREFIX/libfuse/lib/pkgconfig" pkg-config --modversion fuse3) == "$LIBFUSE_VERSION" ]] || \
    fail 'installed libfuse version differs from pin'
# Keep the exact argv, rather than a prose approximation of the build options.
printf '%s\n' "${meson_options[@]}" > "$PREFIX/build/libfuse-options.txt"
printf '%s\n' "${fio_options[@]}" > "$PREFIX/build/fio-options.txt"
python3 - "$PREFIX" "$HERE/build.sh" "$LIBFUSE_VERSION" "$LIBFUSE_REVISION" \
    "$LIBFUSE_URL" "$LIBFUSE_SHA256" "$FIO_VERSION" "$FIO_URL" "$FIO_SHA256" <<'PY'
from importlib.metadata import version
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

(prefix, script, fuse_version, fuse_revision, fuse_url, fuse_sha,
 fio_version, fio_url, fio_sha) = sys.argv[1:]
prefix = Path(prefix)

def output(*command):
    return subprocess.check_output(command, text=True, timeout=10).strip()

def digest(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()

kernel = output('uname', '-r')
filesystem = output('findmnt', '-no', 'FSTYPE', '--target', str(prefix / 'backing'))
if not filesystem or len(filesystem.splitlines()) != 1:
    raise SystemExit('expected exactly one backing filesystem type from findmnt')
# These implementations ship with the running kernel. This is NOT a claim
# about on-disk format/features. External filesystems need a separate hub pin.
kernel_filesystems = {'ext2', 'ext3', 'ext4', 'xfs', 'btrfs', 'f2fs', 'tmpfs', 'overlay'}
filesystem_version = f'kernel:{kernel}' if filesystem in kernel_filesystems else 'UNRESOLVED'
flags = {key: os.environ[key] for key in ('CC', 'CXX', 'CFLAGS', 'CXXFLAGS', 'CPPFLAGS', 'LDFLAGS')}
# Empty flags are meaningful, but empty strings count as unresolved checker pins.
recorded_flags = {key: value if value else '(empty)' for key, value in flags.items()}
pins = {
    'schema_version': 1,
    'linux_dependencies': {
        'kernel': {'version': kernel},
        'libfuse': {
            'version': fuse_version,
            'source_revision': fuse_revision,
            'source_checksum': 'sha256:' + fuse_sha,
            'build_flags': {
                'meson_setup': (prefix / 'build/libfuse-options.txt').read_text().splitlines(),
                'environment': recorded_flags,
            },
            'source_url': fuse_url,
        },
        'fio': {
            'version': fio_version,
            'source_revision': 'fio-' + fio_version + ' (github tag zip)',
            'source_checksum': 'sha256:' + fio_sha,
            'source_url': fio_url,
            'build_flags': (prefix / 'build/fio-options.txt').read_text().splitlines(),
        },
        'backing_filesystem': {'name': filesystem, 'version': filesystem_version},
    },
    'backing_directory': str(prefix / 'backing'),
    'backing_filesystem_version_scope': 'implementation version, not on-disk format/features',
    'meson_version': output('meson', '--version'),
    'ninja_version': output('ninja', '--version'),
    'python_package_versions': {name: version(name) for name in ('meson', 'ninja')},
    'compiler_versions': {'gcc': output('gcc', '--version'), 'g++': output('g++', '--version')},
    'build_script_sha256': digest(script),
    'binary_sha256': {name: digest(prefix / 'bin' / name)
                      for name in ('fio', 'passthrough_ll', 'passthrough_hp')},
    'performance_acceptance': 'not_run',
}
# A failed/partial build must never leave a success pins file.
record = prefix / 'bin/pins.json'
temporary = record.with_suffix('.json.tmp')
temporary.write_text(json.dumps(pins, indent=2, sort_keys=True) + '\n')
temporary.replace(record)
PY
printf 'Built native baselines; pins: %s/bin/pins.json\n' "$PREFIX"
printf 'Next (on hub): python3 %q/smoke.py %q --out %q\n' \
    "$HERE" "$PREFIX" "$PREFIX/baseline-smoke.json"
