"""Native Lua 5.4 string-method oracle. Requires lupa==2.6 (lua54 backend).

Generated on Windows x64 / CPython 3.11 with the PyPI binary wheel. The Rust
suite reads the fixture and does not require Lupa. All numeric inputs are byte
strings, so Python never converts an argument's Lua integer/float tag.
"""
from pathlib import Path
import lupa
from lupa.lua54 import LuaRuntime
assert lupa.__version__ == "2.6"
lua = LuaRuntime(encoding=None, unpack_returned_tuples=True)
assert lua.lua_implementation == b"Lua 5.4"
run = lua.eval(b'''function(name, ...)
    local ok, result = pcall(getmetatable("")[name], ...)
    if not ok then return "error" end
    local kind = math.type(result)
    local data = string.pack(kind == "integer" and "<i8" or "<d", result)
    return kind, data
end''')
names = [b"__add", b"__sub", b"__mul", b"__mod", b"__pow", b"__div", b"__idiv", b"__unm"]
inputs = [b"", b"12", b"3", b"-7", b"12.0", b"1.25", b"-0.0", b"-0", b"0",
          b"1", b"2", b"0xffffffffffffffff", b"9223372036854775807",
          b"9223372036854775808", b"1e9999", b"1e-9999", b"0x1p-1074",
          b"bad", b"12\0tail"]
rows = ["# Lupa 2.6 lua54, Windows x64 CPython 3.11: method_index, argc, arg1_hex, arg2_hex, result"]
for index, name in enumerate(names):
    cases = [(a,b) for a in inputs for b in inputs]
    # These power cases avoid target libm accuracy differences for non-integral
    # exponents, which the runtime's replaceable power binding owns.
    if name == b"__pow":
        cases = [(a,b) for a,b in cases if b in (b"0",b"1",b"2",b"3")]
    else:
        cases += [(), (b"12",), (b"bad",), (b"12\0tail",)]
    for args in cases:
        result = run(name, *args)
        if result == b"error":
            text = "error"
        else:
            kind, bits = result
            text = kind.decode() + ":" + f"{int.from_bytes(bits,'little'):016x}"
        a = args[0].hex() if args else ""
        b = args[1].hex() if len(args) > 1 else ""
        rows.append(f"{index}\t{len(args)}\t{a}\t{b}\t{text}")
Path(__file__).with_name("string-arithmetic54.tsv").write_text("\n".join(rows) + "\n", encoding="ascii")
print(f"{len(rows)-1} native cases")
