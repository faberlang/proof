"""Small in-memory operation oracle for the FUSE filesystem spike."""

from .oracle import DIRECTORY, FILE, MemoryFilesystem

__all__ = ["DIRECTORY", "FILE", "MemoryFilesystem"]
