"""Read the counted arrays and big-endian values written by XGBoost's UBJWriter."""

import struct

_NUMBERS = {b"i": "b", b"U": "B", b"I": "h", b"l": "i", b"L": "q", b"d": "f", b"D": "d"}
_LITERALS = {b"T": True, b"F": False, b"Z": None}


class _Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def read(self, size=1):
        start = self.pos
        self.pos += size
        if self.pos > len(self.data):
            raise ValueError("Truncated UBJSON model")
        return self.data[start : self.pos]

    def length(self):
        if self.read() != b"L":
            raise ValueError("Expected a UBJSON length")
        count = struct.unpack(">q", self.read(8))[0]
        if not 0 <= count <= len(self.data) - self.pos:
            raise ValueError("Invalid UBJSON length")
        return count

    def value(self, depth=0):
        if depth > 64:
            raise ValueError("UBJSON model nested too deeply")
        marker = self.read()
        if marker == b"{":
            result = {}
            while not self.data.startswith(b"}", self.pos):
                key = self.read(self.length()).decode()
                if key in result:
                    raise ValueError("Duplicate UBJSON key")
                result[key] = self.value(depth + 1)
            self.pos += 1
            return result
        if marker == b"[":
            kind = self.read()
            if kind == b"#":
                return [self.value(depth + 1) for _ in range(self.length())]
            if kind == b"$":
                code = _NUMBERS.get(self.read())
                if code is not None and self.read() == b"#":
                    count = self.length()
                    raw = self.read(count * struct.calcsize(">" + code))
                    return list(struct.unpack(f">{count}{code}", raw))
            raise ValueError("Invalid UBJSON array")
        if marker == b"S":
            return self.read(self.length()).decode()
        if marker in _NUMBERS:
            fmt = ">" + _NUMBERS[marker]
            return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]
        if marker in _LITERALS:
            return _LITERALS[marker]
        raise ValueError("Unknown UBJSON marker")


def loads(data: bytes) -> dict:
    reader = _Reader(bytes(data))
    model = reader.value()
    if not isinstance(model, dict) or reader.pos != len(data):
        raise ValueError("Expected one UBJSON model object")
    return model
