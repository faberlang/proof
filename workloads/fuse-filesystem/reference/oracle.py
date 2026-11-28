"""Reference semantics for the directory-backed request trace.

This is the independent operation model for the spike's second rung: regular
files and directories in one tree, positional reads and writes like FUSE
callbacks, namespace operations (lookup, create, mkdir, unlink, rmdir, rename,
truncate), directory enumeration with continuation offsets, and the kernel
reference semantics: an entry reply (create, mkdir, lookup) carries one lookup
reference, ``forget`` releases references, and an open handle pins its file
across rename and unlink until ``close``. Paths are absolute; ``readdir`` lists
children only (the kernel synthesizes ``.`` and ``..``).

Requests are dictionaries. Common fields are ``op``, ``path``, ``offset``, and
``data``; individual operations also use ``handle``, ``size``, ``new_path``,
``inode``, ``count``, and ``limit``. Results are dictionaries with ``ok`` and
either operation data or a numeric ``errno``.
"""

from __future__ import annotations

import errno
import posixpath
from dataclasses import dataclass, field
from typing import Any

FILE = 2
DIRECTORY = 1


@dataclass
class _FileNode:
    kind: int = FILE
    data: bytearray = field(default_factory=bytearray)
    nlookup: int = 0
    linked: bool = True
    handles: set[int] = field(default_factory=set)


@dataclass
class _DirNode:
    kind: int = DIRECTORY
    nlookup: int = 0
    linked: bool = True
    handles: set[int] = field(default_factory=set)


_Node = _FileNode | _DirNode


class MemoryFilesystem:
    """Apply the directory-backed request trace deterministically."""

    def __init__(self) -> None:
        self._paths: dict[str, int] = {"/": 1}
        root = _DirNode()
        root.nlookup = 1  # the kernel's mount-time reference on the root
        self._nodes: dict[int, _Node] = {1: root}
        self._handles: dict[int, tuple[int, int]] = {}  # handle -> (inode, kind)
        self._next_inode = 2
        self._next_handle = 1

    @property
    def live_inode_count(self) -> int:
        """File objects still named or pinned by references or handles."""
        return sum(1 for node in self._nodes.values() if node.kind == FILE)

    @property
    def live_directory_count(self) -> int:
        """Directory objects still named or pinned by references or handles."""
        return sum(1 for node in self._nodes.values() if node.kind == DIRECTORY)

    @property
    def open_handle_count(self) -> int:
        return sum(1 for _, kind in self._handles.values() if kind == FILE)

    @property
    def open_dir_handle_count(self) -> int:
        return sum(1 for _, kind in self._handles.values() if kind == DIRECTORY)

    def apply(self, request: dict[str, Any]) -> dict[str, Any]:
        """Apply one request and return a deterministic success/error reply."""
        if not isinstance(request, dict):
            return self._error(errno.EINVAL)
        operation = request.get("op")
        try:
            if operation == "create":
                return self._create(request)
            if operation == "mkdir":
                return self._mkdir(request)
            if operation == "open":
                return self._open(request)
            if operation == "opendir":
                return self._opendir(request)
            if operation == "read":
                return self._read(request)
            if operation == "write":
                return self._write(request)
            if operation == "truncate":
                return self._truncate(request)
            if operation == "lookup":
                return self._lookup(request)
            if operation == "forget":
                return self._forget(request)
            if operation == "readdir":
                return self._readdir(request)
            if operation == "rename":
                return self._rename(request)
            if operation == "unlink":
                return self._unlink(request)
            if operation == "rmdir":
                return self._rmdir(request)
            if operation == "close":
                return self._close(request)
            if operation == "releasedir":
                return self._releasedir(request)
            return self._error(errno.ENOSYS)
        except OSError as error:
            return self._error(error.errno or errno.EIO)

    def _create(self, request: dict[str, Any]) -> dict[str, Any]:
        path = self._file_path(request.get("path"))
        self._require_dir_parent(path)
        if path in self._paths:
            return self._error(errno.EEXIST)
        inode = self._mint(_FileNode())
        self._paths[path] = inode
        return {"ok": True, "inode": inode}

    def _mkdir(self, request: dict[str, Any]) -> dict[str, Any]:
        path = self._dir_path(request.get("path"))
        self._require_dir_parent(path)
        if path in self._paths:
            return self._error(errno.EEXIST)
        inode = self._mint(_DirNode())
        self._paths[path] = inode
        return {"ok": True, "inode": inode}

    def _open(self, request: dict[str, Any]) -> dict[str, Any]:
        path = self._file_path(request.get("path"))
        inode = self._paths.get(path)
        if inode is None:
            return self._error(errno.ENOENT)
        return self._open_handle(inode)

    def _opendir(self, request: dict[str, Any]) -> dict[str, Any]:
        path = self._dir_path(request.get("path"))
        inode = self._paths.get(path)
        if inode is None:
            return self._error(errno.ENOENT)
        return self._open_handle(inode)

    def _open_handle(self, inode: int) -> dict[str, Any]:
        node = self._nodes[inode]
        handle = self._next_handle
        self._next_handle += 1
        self._handles[handle] = (inode, node.kind)
        node.handles.add(handle)
        return {"ok": True, "handle": handle}

    def _read(self, request: dict[str, Any]) -> dict[str, Any]:
        file = self._resolve_file(request)
        offset = self._offset(request)
        size = self._size(request)
        data = bytes(file.data[offset : offset + size])
        return {"ok": True, "data": data, "count": len(data)}

    def _write(self, request: dict[str, Any]) -> dict[str, Any]:
        file = self._resolve_file(request)
        offset = self._offset(request)
        data = request.get("data")
        if not isinstance(data, (bytes, bytearray, memoryview)):
            return self._error(errno.EINVAL)
        data = bytes(data)
        if not data:
            return {"ok": True, "count": 0}
        end = offset + len(data)
        if end > len(file.data):
            file.data.extend(b"\0" * (end - len(file.data)))
        file.data[offset:end] = data
        return {"ok": True, "count": len(data)}

    def _truncate(self, request: dict[str, Any]) -> dict[str, Any]:
        file = self._resolve_file(request)
        size = self._size(request)
        if size < len(file.data):
            del file.data[size:]
        elif size > len(file.data):
            file.data.extend(b"\0" * (size - len(file.data)))
        return {"ok": True}

    def _lookup(self, request: dict[str, Any]) -> dict[str, Any]:
        path = self._path(request.get("path"))
        inode = self._paths.get(path)
        if inode is None:
            self._require_dir_parent(path)
            return self._error(errno.ENOENT)
        node = self._nodes[inode]
        node.nlookup += 1
        size = len(node.data) if node.kind == FILE else 0
        return {"ok": True, "inode": inode, "kind": node.kind, "size": size, "nlookup": node.nlookup}

    def _forget(self, request: dict[str, Any]) -> dict[str, Any]:
        inode = request.get("inode")
        if isinstance(inode, bool) or not isinstance(inode, int):
            raise OSError(errno.EINVAL, "inode must be an integer")
        count = request.get("count", 1)
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise OSError(errno.EINVAL, "count must be a positive integer")
        node = self._nodes.get(inode)
        if node is not None:
            node.nlookup = max(0, node.nlookup - count)
            self._collect(inode)
        return {"ok": True}

    def _readdir(self, request: dict[str, Any]) -> dict[str, Any]:
        path = self._dir_path(request.get("path"))
        inode = self._paths.get(path)
        if inode is None:
            return self._error(errno.ENOENT)
        offset = self._offset(request)
        limit = request.get("limit")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
            raise OSError(errno.EINVAL, "limit must be a nonnegative integer")
        names = self._children(path)
        window = names[offset : offset + limit] if limit is not None else names[offset:]
        entries = []
        for name in window:
            child = self._nodes[self._paths[posixpath.join(path, name)]]
            entries.append({"name": name, "kind": child.kind})
        return {"ok": True, "entries": entries, "count": len(entries)}

    def _rename(self, request: dict[str, Any]) -> dict[str, Any]:
        old_path = self._path(request.get("path"))
        new_path = self._path(request.get("new_path"))
        inode = self._paths.get(old_path)
        if inode is None:
            return self._error(errno.ENOENT)
        node = self._nodes[inode]
        if old_path == new_path:
            return {"ok": True}
        if new_path.startswith(old_path + "/"):
            return self._error(errno.EINVAL)
        self._require_dir_parent(new_path)
        replaced = self._paths.get(new_path)
        if replaced is not None:
            replaced_node = self._nodes[replaced]
            if node.kind == FILE and replaced_node.kind == DIRECTORY:
                return self._error(errno.EISDIR)
            if node.kind == DIRECTORY and replaced_node.kind == FILE:
                return self._error(errno.ENOTDIR)
            self._detach(new_path, replaced)
        del self._paths[old_path]
        self._paths[new_path] = inode
        return {"ok": True}

    def _unlink(self, request: dict[str, Any]) -> dict[str, Any]:
        path = self._file_path(request.get("path"))
        inode = self._paths.get(path)
        if inode is None:
            return self._error(errno.ENOENT)
        self._detach(path, inode)
        return {"ok": True}

    def _rmdir(self, request: dict[str, Any]) -> dict[str, Any]:
        path = self._dir_path(request.get("path"))
        inode = self._paths.get(path)
        if inode is None:
            return self._error(errno.ENOENT)
        if self._children(path):
            return self._error(errno.ENOTEMPTY)
        self._detach(path, inode)
        return {"ok": True}

    def _close(self, request: dict[str, Any]) -> dict[str, Any]:
        handle = self._handle_number(request.get("handle"))
        entry = self._handles.pop(handle, None)
        if entry is None or entry[1] != FILE:
            return self._error(errno.EBADF)
        inode = entry[0]
        self._nodes[inode].handles.discard(handle)
        self._collect(inode)
        return {"ok": True}

    def _releasedir(self, request: dict[str, Any]) -> dict[str, Any]:
        handle = self._handle_number(request.get("handle"))
        entry = self._handles.pop(handle, None)
        if entry is None or entry[1] != DIRECTORY:
            return self._error(errno.EBADF)
        inode = entry[0]
        self._nodes[inode].handles.discard(handle)
        self._collect(inode)
        return {"ok": True}

    def _resolve_file(self, request: dict[str, Any]) -> _FileNode:
        handle_value = request.get("handle")
        if handle_value is not None:
            handle = self._handle_number(handle_value)
            entry = self._handles.get(handle)
            if entry is None or entry[1] != FILE:
                raise OSError(errno.EBADF, "invalid handle")
            node = self._nodes[entry[0]]
        else:
            path = self._file_path(request.get("path"))
            inode = self._paths.get(path)
            if inode is None:
                raise OSError(errno.ENOENT, "no such file")
            node = self._nodes[inode]
        if node.kind != FILE:
            raise OSError(errno.EISDIR, "not a regular file")
        return node

    def _mint(self, node: _Node) -> int:
        inode = self._next_inode
        self._next_inode += 1
        # an entry reply (create, mkdir, lookup) carries one kernel reference
        node.nlookup = 1
        self._nodes[inode] = node
        return inode

    def _detach(self, path: str, inode: int) -> None:
        del self._paths[path]
        node = self._nodes[inode]
        node.linked = False
        self._collect(inode)

    def _collect(self, inode: int) -> None:
        node = self._nodes[inode]
        if not node.linked and node.nlookup <= 0 and not node.handles:
            del self._nodes[inode]

    def _children(self, path: str) -> list[str]:
        prefix = path if path.endswith("/") else path + "/"
        depth = prefix.count("/")
        names = []
        for linked in self._paths:
            if linked.startswith(prefix) and linked.count("/") == depth:
                names.append(linked[len(prefix) :])
        return sorted(names)

    def _require_dir_parent(self, path: str) -> _DirNode:
        parent_path = posixpath.dirname(path)
        parent = self._paths.get(parent_path)
        if parent is None:
            raise OSError(errno.ENOENT, "no such directory")
        node = self._nodes[parent]
        if node.kind != DIRECTORY:
            raise OSError(errno.ENOTDIR, "parent is not a directory")
        return node

    def _path(self, value: Any) -> str:
        if not isinstance(value, str) or not value.startswith("/") or "\0" in value:
            raise OSError(errno.EINVAL, "path must be absolute")
        return posixpath.normpath(value)

    def _file_path(self, value: Any) -> str:
        path = self._path(value)
        if path == "/":
            raise OSError(errno.EISDIR, "root is not a regular file")
        return path

    def _dir_path(self, value: Any) -> str:
        path = self._path(value)
        existing = self._paths.get(path)
        if path != "/" and existing is not None and self._nodes[existing].kind != DIRECTORY:
            raise OSError(errno.ENOTDIR, "not a directory")
        return path

    @staticmethod
    def _offset(request: dict[str, Any]) -> int:
        offset = request.get("offset", 0)
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise OSError(errno.EINVAL, "offset must be a nonnegative integer")
        return offset

    @staticmethod
    def _size(request: dict[str, Any]) -> int:
        size = request.get("size")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise OSError(errno.EINVAL, "size must be a nonnegative integer")
        return size

    @staticmethod
    def _handle_number(value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise OSError(errno.EBADF, "invalid handle")
        return value

    @staticmethod
    def _error(code: int) -> dict[str, Any]:
        return {"ok": False, "errno": code}
