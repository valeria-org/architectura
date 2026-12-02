"""Capture native active Lua locations with lupa==2.6 (PUC 5.1-5.4/LuaJIT)."""
from pathlib import Path
import importlib
import json

HERE = Path(__file__).resolve().parent
source = (HERE / "locations.lua").read_bytes()
oracle = {}
for backend, suffix in [("lua51", "51"), ("lua52", "52"), ("lua53", "53"), ("lua54", "54"), ("luajit21", "-luajit")]:
    lua = importlib.import_module("lupa." + backend).LuaRuntime(encoding=None, unpack_returned_tuples=True)
    capture = lua.eval(b"""function(source)
      local f = assert((loadstring or load)(source, '@locations.lua'))
      local rows = {}
      local function probe()
        local level = 2
        while true do
          local info = debug.getinfo(level, 'Sln')
          if not info then break end
          if info.source == '@locations.lua' then
            rows[#rows+1] = {info.currentline, info.source}
          end
          level = level + 1
        end
        return 123
      end
      local left = setmetatable({}, {__add=probe})
      assert(f(left, {}) == 123)
      return string.dump(f), rows
    end""")
    dump, rows = capture(source)
    (HERE / ("locations" + suffix + ".luac")).write_bytes(dump)
    locations = [[int(row[1]), row[2].decode("ascii")] for _, row in rows.items()]
    assert locations == [[2, "@locations.lua"], [6, "@locations.lua"], [9, "@locations.lua"]], locations
    oracle[suffix] = locations
(HERE / "locations-native.json").write_text(json.dumps(oracle, indent=2) + "\n")
