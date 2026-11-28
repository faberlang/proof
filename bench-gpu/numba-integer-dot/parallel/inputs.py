"""Shared little-endian int32 transport for the secondary execution pass."""
from array import array
from pathlib import Path
import sys


def prepare(text_fixture, directory):
    values = list(map(int, Path(text_fixture).read_text().splitlines()))
    batch, length = values[:2]
    if len(values) != 2 + length * (batch + 1):
        raise ValueError("fixture shape mismatch")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "shape.txt").write_text(f"{batch}\n{length}\n")
    for name, entries in [("b.i32", values[2:2 + length]), ("a.i32", values[2 + length:])]:
        raw = array("i", entries)
        if raw.itemsize != 4:
            raise ValueError("this host's C int is not int32")
        if sys.byteorder != "little":
            raw.byteswap()
        (directory / name).write_bytes(raw.tobytes())
    return directory
