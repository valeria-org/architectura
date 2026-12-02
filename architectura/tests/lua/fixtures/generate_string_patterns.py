"""Capture string.find/match results from lupa==2.6 native Lua VMs.

Run with `python generate_string_patterns.py` and write stdout to
`string-patterns-native.json`. The test consumes the saved fixture only.
"""

import importlib
import json

import lupa

assert lupa.__version__ == "2.6"

CASES = [
    (b"ab\0cd ab", b"\0c", 1, True, False),
    (b"ab\0cd ab", b"\0c", 1, True, True),
    (b"a.c a-c", b"a.c", 1, True, True),
    (b"a.c a-c", b"a.c", 1, True, False),
    (b"abc", b"", 100, True, False),
    (b"abc", b"", 100, False, False),
    (b"abc", b"^b", 2, True, False),
    (b"abc", b"c$", 1, True, False),
    (b"abc12 xyz34", b"(%a+)(%d+)", 1, True, False),
    (b"abc12 xyz34", b"(%a+)(%d+)", 6, False, False),
    (b"go go", b"(%a+)%s+%1", 1, False, False),
    (b"a(x(y)z)", b"%b()", 1, False, False),
    (b"a 12 bc", b"%f[%a]%a+", 3, False, False),
    (b"abcbc", b"a.-c", 1, False, False),
    (b"abc", b"()b()", 1, False, False),
    (b"a1 22", b"%d+", -3, True, False),
    (b"abc\0def", b"%z", 1, False, False),
    (b"a\0b", b"\0b", 1, False, False),
    (b"a\0b", b"\0.", 1, True, False),
    (b"", b"", 1, True, False),
    (b"", b"^$", 1, False, False),
    (b"abc", b"()", 1, False, False),
    (b"abc", b"+", 1, False, False),
    (b"a]b", b"[]]", 1, False, False),
    (b"a]b", b"[%]]", 1, True, False),
    (b"aa", b"%baa", 1, False, False),
    (b"abc", b"%f[%z]$", 1, False, False),
    (b"a-b", b"a%-b", 1, False, False),
    (b"abc", b"[^%d]+", 1, False, False),
    (b"abc", b"[a-c]+", 1, False, False),
    (b"a]b", b"[%]]", 1, False, False),
    (b"abc", b"b?", 1, False, False),
    (b"abc", b"[a-z]-b", 1, False, False),
    (b"a\xc0b", b"%a+", 1, False, False),
    (b"xy", b"%g+", 1, False, False),
    (b"a", b"%", 1, False, False),
    (b"a", b"[ab", 1, False, False),
    (b"a", b"%fabc", 1, False, False),
    (b"a", b"(%a+", 1, False, False),
    (b"a", b"%0", 1, False, False),
    (b"a", b")", 1, False, False),
]

# Boundary and malformed-pattern cases exercise the same matcher through both
# search entry points and all supported VM versions.
for source, pattern in [
    (b"abc", b"^"),
    (b"abc", b"$"),
    (b"abc", b"^$"),
    (b"abc", b"a$"),
    (b"a-b", b"-"),
    (b"a-b", b"a-"),
    (b"a-b", b"[a-]"),
    (b"]-a", b"[]-]"),
    (b"[a]", b"[%[%]]"),
    (b"abc", b"[^]"),
    (b"abc", b"[]"),
    (b"a\0b", b"%Z"),
    (b"a\0b", b"[%z]"),
    (b"abc", b"%f[%a]"),
    (b"abc", b"%f[%z]"),
    (b"abc", b"%f[^%a]"),
    (b"abc", b"%f[%a]$"),
    (b"aabb", b"(%a)%1"),
    (b"aabb", b"((%a)%2)"),
    (b"abc", b"()"),
    (b"abc", b"(%a*)"),
    (b"abc", b"(a?)(b*)"),
    (b"abc", b"(%a+)%1"),
    (b"abc", b"(%a+)"),
    (b"abc", b"(%a+)" + b"?"),
    (b"abc", b"%b()"),
    (b"(a(b)c)", b"%b()"),
    (b"aa", b"%baa"),
    (b"abc", b"%f[]]"),
    (b"abc", b"%f["),
    (b"abc", b"%b"),
    (b"abc", b"%"),
    (b"abc", b"("),
    (b"abc", b")"),
    (b"abc", b"%1"),
    (b"abc", b"[a-%d]"),
    (b"a\0b", b"a\0b"),
]:
    CASES.append((source, pattern, 1, True, False))
    CASES.append((source, pattern, 1, False, False))

for start in (-100, -4, -3, -1, 0, 1, 2, 3, 4, 100):
    for pattern in (b"", b"^", b"$", b"()", b"b", b"%f[%z]"):
        CASES.append((b"abc", pattern, start, True, False))
        CASES.append((b"abc", pattern, start, False, False))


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
    find = lua.eval("function(s,p,i,plain) return string.find(s,p,i,plain) end")
    match = lua.eval("function(s,p,i) return string.match(s,p,i) end")
    rows = []
    for source, pattern, start, do_find, plain in CASES:
        row = {
            "source": source.hex(),
            "pattern": pattern.hex(),
            "start": start,
            "find": do_find,
            "plain": plain,
        }
        try:
            result = (
                find(source, pattern, start, plain)
                if do_find
                else match(source, pattern, start)
            )
            values = result if isinstance(result, tuple) else (result,)
            row["values"] = [encode(value) for value in values]
        except Exception as error:
            assert type(error).__name__ == "LuaError", type(error)
            row["error"] = True
        rows.append(row)
    out[backend] = rows

print(json.dumps(out, sort_keys=True, indent=2))
