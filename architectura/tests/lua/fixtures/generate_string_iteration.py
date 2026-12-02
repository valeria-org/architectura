"""Capture native gsub/gmatch results with lupa==2.6 on five Lua VMs.

Run this script and write stdout to `string-iteration-native.json`.
"""

import importlib
import json

import lupa

assert lupa.__version__ == "2.6"

GSUB = [
    (b"a", b"a*", b"X", 10),
    (b"abc", b"", b"X", 10),
    (b"aba", b"a", b"%0", 10),
    (b"a", b"a", b"%1", 10),
    (b"a", b"a", b"%%", 10),
    (b"a", b"a", b"%q", 10),
    (b"a", b"a", b"%", 10),
    (b"a", b"b", b"%q", 10),
    (b"abc", b"a", b"X", -1),
    (b"abc", b"a", b"X", 0),
    (b"abc", b"a", b"X", 1),
    (b"abab", b"(%a)(%a)", b"%2%1", 10),
    (b"a\0b", b"%z", b"!", 10),
    (b"a\0b", b"\0b", b"!", 10),
    (b"abc", b"^", b"X", 10),
    (b"abc", b"$", b"X", 10),
    (b"abc", b"()a", b"%1", 10),
    (b"abc", b"[", b"X", 0),
    (b"abc", b"[", b"X", 1),
    (b"abc", b"a", 42, 10),
    (b"abc", b"%a+", b"%2", 10),
]

for source, pattern, replacement in [
    (b"abc", b"a*", b"X"),
    (b"abc", b"a?", b"X"),
    (b"abc", b"a-", b"X"),
    (b"abc", b"%f[%a]", b"X"),
    (b"abc", b"%f[%z]", b"X"),
    (b"abc", b"()", b"%1"),
    (b"abc", b"(%a+)", b"[%0:%1]"),
    (b"abc", b"(%a+)", b"%9"),
    (b"abc", b"%", b"X"),
    (b"abc", b"[", b"X"),
    (b"abc", b"", b"%"),
    (b"(a(b)c)", b"%b()", b"X"),
    (b"a\0b", b"\0", b"X"),
    (b"a\0b", b"a\0b", b"X"),
]:
    for maximum in (0, 1, 10):
        GSUB.append((source, pattern, replacement, maximum))

GMATCH = [
    (b"a", b"a*", None),
    (b"abc", b"", None),
    (b"abc", b"()", None),
    (b"a b c", b"%a+", None),
    (b"a b c", b"%a+", 4),
    (b"abc12 xyz34", b"(%a+)(%d+)", None),
    (b"a\0b", b"%z", None),
    (b"a\0b", b"\0b", None),
    (b"^a", b"^", None),
    (b"abc", b"a*", 100),
    (b"abc", b"%", None),
]

for source, pattern in [
    (b"abc", b"^"),
    (b"abc", b"$"),
    (b"abc", b"a*"),
    (b"abc", b"a?"),
    (b"abc", b"a-"),
    (b"abc", b"%f[%a]"),
    (b"abc", b"%f[%z]"),
    (b"abc", b"()"),
    (b"abc", b"(%a*)"),
    (b"abc", b"(%a+)%1"),
    (b"abc", b"%"),
    (b"abc", b"["),
    (b"(a(b)c)", b"%b()"),
    (b"a\0b", b"\0"),
]:
    GMATCH.append((source, pattern, None))
    GMATCH.append((source, pattern, 2))


def encode(value):
    if value is None:
        return {"nil": True}
    if isinstance(value, bytes):
        return {"string": value.hex()}
    if isinstance(value, (int, float)):
        assert value == int(value)
        return {"integer": int(value)}
    raise TypeError(type(value))


out = {}
for backend in ("lua51", "lua52", "lua53", "lua54", "luajit21"):
    lua = importlib.import_module("lupa." + backend).LuaRuntime(
        encoding=None, unpack_returned_tuples=True
    )
    gsub = lua.eval("string.gsub")
    gmatch = lua.eval("string.gmatch")
    substitutions = []
    for source, pattern, replacement, maximum in GSUB:
        row = {
            "source": source.hex(),
            "pattern": pattern.hex(),
            "replacement": replacement.hex() if isinstance(replacement, bytes) else replacement,
            "max": maximum,
        }
        try:
            row["values"] = [encode(value) for value in gsub(source, pattern, replacement, maximum)]
        except Exception as error:
            assert type(error).__name__ == "LuaError", type(error)
            row["error"] = True
        substitutions.append(row)
    iterations = []
    for source, pattern, start in GMATCH:
        row = {"source": source.hex(), "pattern": pattern.hex(), "start": start}
        try:
            iterator = gmatch(source, pattern) if start is None else gmatch(source, pattern, start)
            values = []
            for _ in range(16):
                result = iterator()
                if result is None:
                    break
                values.append([encode(value) for value in (result if isinstance(result, tuple) else (result,))])
            else:
                raise AssertionError("iterator did not terminate")
            row["values"] = values
        except Exception as error:
            assert type(error).__name__ == "LuaError", type(error)
            row["error"] = True
        iterations.append(row)
    out[backend] = {"gsub": substitutions, "gmatch": iterations}

print(json.dumps(out, sort_keys=True, indent=2))
