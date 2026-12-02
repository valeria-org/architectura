"""Compile the ordinary recursive-call fixture with lupa 2.6 VM backends."""
from pathlib import Path
import importlib
import os
import subprocess
import tempfile

here = Path(__file__).resolve().parent
source = (here / "iterative-call.lua").read_bytes()
for backend, suffix in [
    ("lua51", "51"),
    ("lua52", "52"),
    ("lua53", "53"),
    ("lua54", "54"),
    ("luajit21", "-luajit"),
]:
    lua = importlib.import_module("lupa." + backend).LuaRuntime(encoding=None)
    compile_and_check = lua.eval(b"""function(source)
      local f = assert((loadstring or load)(source, '@iterative-call.lua'))
      local calls=0
      local head
      for i=1,40 do head={next=head} end
      local function check(node) calls=calls+1 end
      assert(f(check,head)==true and calls==41)
      return string.dump(f)
    end""")
    bytecode = compile_and_check(source)
    if backend == "luajit21":
        assert bytecode[4] & 8, "expected the GC64/FR2 LuaJIT dialect"
    (here / ("iterative-call" + suffix + ".luac")).write_bytes(bytecode)

# The pinned no-GC64 LuaJIT build exposes FR1. Supply its executable path to
# reproduce the additional fixture without depending on a local install.
if executable := os.environ.get("ARCHITECTURA_LUAJIT_FR1"):
    with tempfile.TemporaryDirectory(prefix="architectura-iterative-fr1-") as directory:
        script = Path(directory) / "dump.lua"
        script.write_text(
            "local f=assert(loadfile(arg[1])); "
            "local out=assert(io.open(arg[2], 'wb')); "
            "assert(out:write(string.dump(f))); assert(out:close())\n"
        )
        subprocess.run(
            [executable, str(script), "iterative-call.lua",
             str(here / "iterative-call-luajit-fr1.luac")],
            cwd=here,
            check=True,
        )
        assert not (here / "iterative-call-luajit-fr1.luac").read_bytes()[4] & 8
