"""Capture binary-safe PUC Lua/LuaJIT string.format cases from native Lupa 2.6.

Regenerate with CPython 3.11 and the Windows x64 Lupa 2.6 wheel. Native
`printf` details are intentionally captured as data, not required by tests.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import lupa.lua51
import lupa.lua52
import lupa.lua53
import lupa.lua54
import lupa.luajit21


rng = random.Random(0xF04A7)
cases = []
for conv in "diuoxX":
    for value in [0, 1, -1, 8, 42, 255, -42, 0x12345678]:
        cases.append(("%" + conv, ["i", str(value)]))
    for _ in range(28):
        flags = "".join(rng.sample("-+ #0", rng.randrange(0, 3)))
        width = rng.choice(["", "1", "2", "5", "8"])
        precision = rng.choice(["", ".", ".0", ".1", ".3", ".5"])
        value = rng.choice([0, 1, -1, 8, 42, 255, -42, 0x12345678])
        cases.append(("%" + flags + width + precision + conv, ["i", str(value)]))
for conv in ["c", "s", "q"]:
    values = [
        ("i", "0"), ("i", "65"),
        ("s", b"".hex()), ("s", b"A".hex()),
        ("s", b"a\0b".hex()), ("s", b"\xff\x7f9".hex()),
    ]
    for value in values:
        cases.append(("%" + conv, value))
    if conv != "q":
        for modifiers in ["5", "-5", "8.2", "-8.3", ".0", ".5"]:
            for value in values:
                cases.append(("%" + modifiers + conv, value))

# Boundary cases that random short-string/integer formats seldom hit.
for value in [0, 1, 7, 8, 64, 255]:
    for precision in [0, 1, 2, 3, 4, 8]:
        for width in ["", "5", "08", "-8"]:
            cases.append((f"%#{width}.{precision}o", ["i", str(value)]))
for data in [
    b"x" * 99,
    b"x" * 100,
    b"x" * 101,
    b"a\0" + b"x" * 97,
    b"a\0" + b"x" * 98,
    bytes(range(1, 128)),
]:
    for spec in ["%s", "%5s", "%-8s", "%.2s", "%8.3s", "%q", "%5q"]:
        cases.append((spec, ["s", data.hex()]))
for data in [b"42", b"-1", b"0x10", b"1.5", b" 7 "]:
    for spec in ["%d", "%#x", "%u", "%c"]:
        cases.append((spec, ["s", data.hex()]))
for number in [0.5, 1.5, -1.5, 8.0, -8.0]:
    for spec in ["%d", "%i", "%u", "%#x", "%c"]:
        cases.append((spec, ["f", repr(number)]))
for value in [["n", ""], ["b", "true"], ["b", "false"]]:
    for spec in ["%s", "%5s", "%q", "%5q"]:
        cases.append((spec, value))

oracles = {}
for name, module in [
    ("lua51", lupa.lua51), ("lua52", lupa.lua52),
    ("lua53", lupa.lua53), ("lua54", lupa.lua54),
    ("luajit21", lupa.luajit21),
]:
    lua = module.LuaRuntime(encoding=None)
    formatter = lua.eval("string.format")
    records = []
    for format_string, arg in cases:
        kind, payload = arg
        value = {
            "i": lambda: int(payload),
            "f": lambda: float(payload),
            "s": lambda: bytes.fromhex(payload),
            "n": lambda: None,
            "b": lambda: payload == "true",
        }[kind]()
        try:
            output = formatter(format_string.encode("ascii"), value)
        except module.LuaError:
            continue
        records.append({
            "format": format_string,
            "argument": arg,
            "result": output.hex(),
        })
    oracles[name] = records

Path(__file__).with_name("string-format-native.json").write_text(
    json.dumps(oracles, separators=(",", ":"), sort_keys=True) + "\n",
    encoding="utf-8",
)
print({name: len(records) for name, records in oracles.items()})
