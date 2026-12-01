"""Generate independent Lua 5.3/5.4 string.pack oracle cases with Lupa 2.6.

Run with CPython 3.11 and the Lupa 2.6 Windows x64 wheel installed. The
checked-in JSON is consumed by Rust tests; Lupa is not a build dependency.
"""

from __future__ import annotations

import json
import random
import struct
from pathlib import Path

import lupa.lua53
import lupa.lua54


def integer(value: int):
    return ["i", str(value)]


def number(value: float):
    return ["f", struct.pack("<d", value).hex()]


def string(value: bytes):
    return ["s", value.hex()]


def unpack_value(value):
    if isinstance(value, bytes):
        return string(value)
    if isinstance(value, int):
        return integer(value)
    assert isinstance(value, float)
    return number(value)


def input_value(value):
    kind, payload = value
    if kind == "i":
        return int(payload)
    if kind == "s":
        return bytes.fromhex(payload)
    return struct.unpack("<d", bytes.fromhex(payload))[0]


cases = []
signed = ["b", "h", "l", "j", "i1", "i2", "i3", "i4", "i8", "i9", "i16"]
unsigned = ["B", "H", "L", "J", "T", "I1", "I2", "I3", "I4", "I8", "I9", "I16"]
for code in signed:
    for value in [-1, 0, 1, 17, 127]:
        cases.append((code, [integer(value)]))
for code in unsigned:
    for value in [0, 1, 17, 127, 255]:
        cases.append((code, [integer(value)]))
for code in ["f", "n", "d"]:
    for value in [0.0, -0.0, 1.25, -1.25, 1.0 / 3.0, 1e-20, 1e20]:
        cases.append((code, [number(value)]))
for code, values in [
    ("c0", [b""]),
    ("c1", [b"", b"A", b"\0"]),
    ("c3", [b"", b"A", b"\0B", b"\xff\0A"]),
    ("s1", [b"", b"A", b"\0B", b"\xff\0A"]),
    ("s2", [b"", b"A", b"\0B", b"\xff\0A"]),
    ("s4", [b"", b"A", b"\0B", b"\xff\0A"]),
    ("s8", [b"", b"A", b"\0B", b"\xff\0A"]),
    ("s16", [b"", b"A", b"\0B", b"\xff\0A"]),
    ("z", [b"", b"A", b"\xffA"]),
]:
    for value in values:
        cases.append((code, [string(value)]))

rng = random.Random(0x5A71)
atoms = [
    ("b", integer(-7)), ("B", integer(239)), ("h", integer(-1234)),
    ("H", integer(60000)), ("i3", integer(-40000)),
    ("I3", integer(0xE01234)), ("l", integer(-123456789)),
    ("L", integer(3000000000)), ("j", integer(-123456789)),
    ("J", integer(123456789)), ("T", integer(987654321)),
    ("f", number(-1.25)), ("n", number(1.0 / 3.0)),
    ("d", number(1e20)), ("c3", string(b"x\0y")),
    ("s1", string(b"a\0b")), ("z", string(b"xyz")),
]
for _ in range(160):
    prefix = rng.choice(["", "<", ">", "=", "!2", "!4", "!8", "!16", "<!4", ">!8"])
    selected = [rng.choice(atoms) for _ in range(rng.randrange(1, 6))]
    pieces = []
    values = []
    for option, value in selected:
        if rng.randrange(5) == 0:
            pieces.append(rng.choice(["x", "Xh", "XI4", " "]))
        pieces.append(option)
        values.append(value)
    cases.append((prefix + "".join(pieces), values))

oracle = {}
for name, lua_module in [("lua53", lupa.lua53), ("lua54", lupa.lua54)]:
    lua = lua_module.LuaRuntime(encoding=None)
    pack = lua.eval("string.pack")
    unpack = lua.eval("string.unpack")
    packsize = lua.eval("string.packsize")
    records = []
    for format_string, arguments in cases:
        encoded = format_string.encode("ascii")
        try:
            result = pack(encoded, *(input_value(v) for v in arguments))
            decoded = unpack(encoded, result)
            size = packsize(encoded) if "s" not in format_string and "z" not in format_string else None
        except lua_module.LuaError:
            continue
        records.append({
            "format": format_string,
            "arguments": arguments,
            "packed": result.hex(),
            "decoded": [unpack_value(v) for v in decoded],
            "size": size,
        })
    oracle[name] = records

target = Path(__file__).with_name("string-pack-native.json")
target.write_text(json.dumps(oracle, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
print({name: len(records) for name, records in oracle.items()})
