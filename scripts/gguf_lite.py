"""read and write gguf metadata and f32/f16 tensors with the standard library only."""

import mmap
import struct
from array import array

MAGIC = b"GGUF"
VERSION = 3  # what ggml writes
DEFAULT_ALIGNMENT = 32
TYPE_F32, TYPE_F16, TYPE_BF16 = 0, 1, 30
TYPE_SIZES = {TYPE_F32: 4, TYPE_F16: 2, TYPE_BF16: 2}
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
KV_U32, KV_F32, KV_BOOL, KV_STRING, KV_ARRAY = 4, 6, 7, 8, 9


class Reader:
    """a gguf's metadata and tensors. with data=False only the header is read, which is
    what a large model needs: the file is mapped, not read whole, and tensor() is unusable."""

    def __init__(self, path, data=True):
        with open(path, "rb") as f:
            self.buf = f.read() if data else mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            self._header(path)
        finally:
            if not data:
                self.buf.close()
                self.buf = None

    def _header(self, path):
        self.pos = 0
        if self.buf[:4] != MAGIC:
            raise ValueError(f"{path} is not a gguf file")
        self.pos = 4
        self.version, n_tensors, n_kv = self._take("<IQQ")
        self.types = {}  # each key's gguf type, KV_ARRAY for an array
        self.array_types = {}  # element gguf type for each KV_ARRAY key
        self.kv = dict(self._kv() for _ in range(n_kv))
        self.tensors = dict(self._tensor_info() for _ in range(n_tensors))
        align = self.kv.get("general.alignment", DEFAULT_ALIGNMENT)
        if not isinstance(align, int) or isinstance(align, bool) or align < 1:
            raise ValueError(f"{path}: invalid general.alignment {align!r}")
        self.data_start = (self.pos + align - 1) // align * align

    def _take(self, fmt):
        vals = struct.unpack_from(fmt, self.buf, self.pos)
        self.pos += struct.calcsize(fmt)
        return vals

    def _str(self):
        (n,) = self._take("<Q")
        s = self.buf[self.pos:self.pos + n].decode()
        self.pos += n
        return s

    def _value(self, t):
        if t == KV_STRING:
            return self._str()
        if t == KV_ARRAY:
            et, n = self._take("<IQ")
            return [self._value(et) for _ in range(n)]
        return self._take("<" + SCALARS[t])[0]

    def _kv(self):
        key = self._str()
        (t,) = self._take("<I")
        self.types[key] = t
        if t == KV_ARRAY:
            et, n = self._take("<IQ")
            self.array_types[key] = et
            return key, [self._value(et) for _ in range(n)]
        return key, self._value(t)

    def _tensor_info(self):
        name = self._str()
        (n_dims,) = self._take("<I")
        ne = list(self._take(f"<{n_dims}Q"))
        t, offset = self._take("<IQ")
        return name, {"ne": ne, "type": t, "offset": offset}

    def raw(self, name):
        """a tensor's data as it is stored, for an f32, f16, or bf16 tensor."""
        info = self.tensors[name]
        if info["type"] not in TYPE_SIZES:
            raise ValueError(f"tensor {name} has unsupported type {info['type']}")
        n = TYPE_SIZES[info["type"]]
        for d in info["ne"]:
            n *= d
        start = self.data_start + info["offset"]
        return self.buf[start:start + n]

    def tensor(self, name):
        """flat list of floats, ne[0] varying fastest."""
        info = self.tensors[name]
        n = 1
        for d in info["ne"]:
            n *= d
        start = self.data_start + info["offset"]
        if info["type"] == TYPE_F32:
            out = array("f")
            out.frombytes(self.buf[start:start + 4 * n])
            return out.tolist()
        if info["type"] == TYPE_F16:
            return list(struct.unpack_from(f"<{n}e", self.buf, start))
        raise ValueError(f"tensor {name} has unsupported type {info['type']}")


def n_dims(ne):
    """the dimensions ggml writes for a shape: up to the last one above 1, at least one."""
    n = len(ne)
    while n > 1 and ne[n - 1] == 1:
        n -= 1
    return n


def _str(s):
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def _val_bytes(kind, value):
    if kind == KV_STRING:
        return _str(value)
    if kind == KV_ARRAY:
        et, items = value
        out = bytearray(struct.pack("<IQ", et, len(items)))
        for item in items:
            out += _val_bytes(et, item)
        return bytes(out)
    return struct.pack("<" + SCALARS[kind], value)


def _kv_bytes(key, kind, value):
    return _str(key) + struct.pack("<I", kind) + _val_bytes(kind, value)


def f32_bytes(values):
    return array("f", values).tobytes()


def write(path, kv, tensors, *, preserve_dims=False):
    """a gguf laid out as ggml's gguf_write_to_file lays it out. kv is (key, type, value)
    in order, with a KV_* scalar, string, or (elem_type, items) array value; tensors are
    (name, ne, type, data) in order, ne[0] varying fastest and data the raw little-endian
    values, each tensor's data padded to the alignment."""
    align = next((v for k, _, v in kv if k == "general.alignment"), DEFAULT_ALIGNMENT)
    if not isinstance(align, int) or isinstance(align, bool) or align < 1:
        raise ValueError(f"invalid general.alignment {align!r}")
    head = bytearray(MAGIC + struct.pack("<IQQ", VERSION, len(tensors), len(kv)))
    for key, kind, value in kv:
        head += _kv_bytes(key, kind, value)
    offset = 0
    for name, ne, kind, data in tensors:
        if kind not in TYPE_SIZES:
            raise ValueError(f"tensor {name} has unsupported type {kind}")
        n = 1
        for d in ne:
            n *= d
        if len(data) != n * TYPE_SIZES[kind]:
            raise ValueError(f"tensor {name} holds {len(data)} bytes, not the {n * TYPE_SIZES[kind]} of {ne}")
        dims = list(ne) if preserve_dims else ne[:n_dims(ne)]
        head += _str(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, kind, offset)
        offset += len(data) + -len(data) % align
    head += bytes(-len(head) % align)
    with open(path, "wb") as f:
        f.write(head)
        for *_, data in tensors:
            f.write(data)
            f.write(bytes(-len(data) % align))
