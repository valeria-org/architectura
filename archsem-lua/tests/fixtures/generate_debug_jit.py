"""Generate native LuaJIT debug fixtures with lupa==2.6 (luajit21 backend)."""
from pathlib import Path
from lupa.luajit21 import LuaRuntime

HERE = Path(__file__).resolve().parent
lua = LuaRuntime(encoding=None, unpack_returned_tuples=True)
dump = lua.eval(b"function(s,n) return string.dump(assert(loadstring(s,n))) end")
short = (HERE / "debug-jit.lua").read_bytes()
long = (HERE / "debug.lua").read_bytes()
wide = short.replace(b"  do local short", b"\n" * 70000 + b"  do local short")
for width, source, name, expected in [
    (8, short, b"@debug-jit.lua", 11),
    (16, long, b"@debug.lua", sum(i % 7 + 1 for i in range(400))),
    (32, wide, b"@debug-jit32.lua", 11),
]:
    result = lua.execute(source)
    assert result[1] == expected and result[0]() == expected
    (HERE / f"debug-jit{width}.luac").write_bytes(dump(source, name))
