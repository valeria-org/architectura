"""Compile error-value fixtures and check native identity/effects with lupa==2.6."""
from pathlib import Path
import importlib

HERE = Path(__file__).resolve().parent
source = (HERE / "raised.lua").read_bytes()
for backend, suffix in [("lua51", "51"), ("lua52", "52"), ("lua53", "53"), ("lua54", "54"), ("luajit21", "-luajit")]:
    lua = importlib.import_module("lupa." + backend).LuaRuntime(encoding=None)
    check = lua.eval(b"""function(source)
      local f = assert((loadstring or load)(source, '@raised.lua'))
      for which = 1, 7 do
        local value
        if which == 2 then value = false
        elseif which == 3 then value = true
        elseif which == 4 then value = 2.5
        elseif which == 5 then value = 'binary\\0error'
        elseif which == 6 then value = {}
        elseif which == 7 then value = function() end end
        local target = {}
        local ok, thrown = pcall(f, target, true, value)
        assert(not ok and rawequal(thrown, value) and target.saved == true)
      end
      return string.dump(f)
    end""")
    (HERE / ("raised" + suffix + ".luac")).write_bytes(check(source))
