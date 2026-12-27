"""Safely convert ndarray.dump() pickles (upstream's output/*.npy) into plain NumPy arrays.

numpy's np.load(allow_pickle=False) refuses these files and np.load(allow_pickle=True) would
EXECUTE a pickle. This reader never executes anything: it walks the pickle opcodes with
pickletools.genops, accepts only the four GLOBALs an ndarray needs, and rebuilds the array
from the shape, dtype and raw bytes. Sanity checks make it fail loudly on any other layout.
"""
from __future__ import annotations

import pickletools
import sys

import numpy as np

_ALLOWED = {"numpy.core.multiarray _reconstruct", "numpy ndarray", "_codecs encode", "numpy dtype"}


def read_ndarray_dump(path: str) -> np.ndarray:
    data = open(path, "rb").read()
    ops = list(pickletools.genops(data))
    names = [o.name for o, _, _ in ops]
    globals_ = {a for o, a, _ in ops if o.name in ("GLOBAL", "STACK_GLOBAL") and isinstance(a, str)}
    if "STACK_GLOBAL" in names:
        raise ValueError("unsupported pickle layout (STACK_GLOBAL)")
    if not globals_ <= _ALLOWED:
        raise ValueError(f"refusing pickle with unexpected globals: {sorted(globals_ - _ALLOWED)}")
    mark = names.index("MARK")
    dtype_pos = [k for k, (o, a, _) in enumerate(ops) if o.name == "GLOBAL" and a == "numpy dtype"][0]
    # ndarray state = (version, shape, dtype, is_fortran, raw): version and shape ints sit between
    # the outer MARK and the dtype GLOBAL (the shape tuple is closed by a TUPLE opcode).
    ints = [a for o, a, _ in ops[mark + 1 : dtype_pos] if o.name.startswith("BININT") or o.name == "LONG1"]
    version, shape = ints[0], tuple(ints[1:])
    if version != 1:
        raise ValueError(f"unexpected ndarray pickle version {version}")
    # dtype name is the first string after the dtype GLOBAL (the later NEWTRUE belongs to dtype's args)
    dtype_str = next(a for o, a, _ in ops[dtype_pos:] if o.name == "BINUNICODE")
    build = next(k for k in range(dtype_pos, len(ops)) if ops[k][0].name == "BUILD")  # dtype state
    byteorder = next(a for o, a, _ in ops[dtype_pos:build] if o.name == "BINUNICODE" and a in "<>|=")
    if ops[build + 1][0].name != "NEWFALSE":  # the is_fortran flag right after the dtype BUILD
        raise ValueError("Fortran-ordered dumps are not supported")
    strings = [a for o, a, _ in ops if o.name == "BINUNICODE"]
    raw = max(strings, key=len)  # the data payload (latin1-encoded bytes)
    buf = raw.encode("latin1")
    dt = np.dtype(byteorder + dtype_str if byteorder in "<>" else dtype_str)
    expected = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
    if len(buf) != expected:
        raise ValueError(f"size mismatch: {len(buf)} bytes vs shape {shape} x {dt} = {expected}")
    return np.frombuffer(buf, dtype=dt).reshape(shape).copy()


if __name__ == "__main__":
    for p in sys.argv[1:]:
        a = read_ndarray_dump(p)
        print(p, a.shape, a.dtype)
