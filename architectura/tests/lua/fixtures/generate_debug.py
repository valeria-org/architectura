"""Generate unstripped native compiler debug fixtures with lupa==2.6."""
from pathlib import Path
import importlib

HERE = Path(__file__).resolve().parent
lines = ["local function build(seed, ...)", "  local x = seed"]
for i in range(400):
    if i == 200:
        lines.extend([""] * 160)  # force a Lua 5.4 absolute-line delta
    lines.append(f"  x = x + {i % 7 + 1}")
lines.extend([
    "  do local short = x; x = short end",
    "  local function leaf(...) return x, ... end",
    "  return leaf, x", "end", "local f, n = build(0, 1, 2)", "return f, n", "",
])
source = "\n".join(lines).encode()
(HERE / "debug.lua").write_bytes(source)
for version in ["51", "52", "53", "54"]:
    lua = importlib.import_module("lupa.lua" + version).LuaRuntime(encoding=None, unpack_returned_tuples=True)
    dump = lua.eval(b"function(s,n) local f=assert((loadstring or load)(s,n)); return string.dump(f) end")
    native = lua.execute(source)
    assert native[1] == sum(i % 7 + 1 for i in range(400))
    (HERE / ("debug" + version + ".luac")).write_bytes(dump(source, b"@debug.lua"))

# Constant locals consume no stack slots in Lua 5.4. Their debug metadata must
# remain admissible even when a source has many more constants than registers.
source = "\n".join(["local function constants()"] + [f"local c{i} <const> = {i}" for i in range(190)] + ["return c0+c189", "end", "return constants()", ""]).encode()
(HERE / "debug-const54.lua").write_bytes(source)
assert lua.execute(source) == 189
(HERE / "debug-const54.luac").write_bytes(dump(source, b"@debug-const54.lua"))
