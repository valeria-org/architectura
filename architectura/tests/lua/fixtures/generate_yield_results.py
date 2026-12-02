"""Compile the native-yield result fixture with lupa 2.6 VM backends."""
from pathlib import Path
import importlib

here = Path(__file__).resolve().parent
source = (here / "yield-results.lua").read_bytes()

for backend, suffix in [
    ("lua51", "51"),
    ("lua52", "52"),
    ("lua53", "53"),
    ("lua54", "54"),
    ("luajit21", "-luajit"),
]:
    lua = importlib.import_module("lupa." + backend).LuaRuntime(encoding=None)
    compile_and_check = lua.eval(b"""function(source)
      local f = assert((loadstring or load)(source, '@yield-results.lua'))
      local head
      for i=1,40 do head={next=head} end
      local function observe(node)
        assert(node == nil)
        return true, nil, false
      end
      local a,b,c = f(observe, head)
      assert(a == true and b == nil and c == false)
      return string.dump(f)
    end""")
    bytecode = compile_and_check(source)
    if backend == "luajit21":
        assert bytecode[4] & 8, "expected the GC64/FR2 LuaJIT dialect"
    (here / ("yield-results" + suffix + ".luac")).write_bytes(bytecode)
