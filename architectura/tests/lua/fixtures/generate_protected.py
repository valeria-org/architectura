"""Native pre-unwind xpcall/capture oracle, with lupa==2.6 PUC 5.1-5.4/JIT."""
from pathlib import Path
import importlib
import json

HERE = Path(__file__).resolve().parent
source = (HERE / "protected.lua").read_bytes()
oracle = {}
for backend, suffix in [("lua51", "51"), ("lua52", "52"), ("lua53", "53"), ("lua54", "54"), ("luajit21", "-luajit")]:
    lua = importlib.import_module("lupa." + backend).LuaRuntime(encoding=None, unpack_returned_tuples=True)
    capture = lua.eval(b"""function(source, retry)
      local f = assert((loadstring or load)(source, '@protected.lua'))
      local traces = {}
      probe = function(state)
        local lines = {}
        local level = 2
        while true do
          local info = debug.getinfo(level, 'Sl')
          if not info then break end
          if info.source == '@protected.lua' then lines[#lines+1] = info.currentline end
          level = level + 1
        end
        traces[#traces+1] = lines
      end
      local state = {initial=true, retry=retry, replacement=false}
      local ok, result = f(state)
      assert(ok == false and state.entered and state.saved() == false)
      return string.dump(f), traces, {result=result, observed=state.observed}
    end""")
    variants = {}
    for retry in [False, True]:
        dump, traces, outcome = capture(source, retry)
        lines = [[int(line) for _, line in rows.items()] for _, rows in traces.items()]
        result = outcome[b"result"]
        if isinstance(result, bytes): result = result.decode("ascii")
        variants["retry" if retry else "once"] = {"lines": lines, "result": result, "observed": outcome[b"observed"]}
        assert len(lines) == (2 if retry and backend != "luajit21" else 1)
        assert all(8 in stack for stack in lines)
        assert result == ("error in error handling" if retry and backend == "luajit21" else False)
    (HERE / ("protected" + suffix + ".luac")).write_bytes(dump)
    oracle[suffix] = variants
(HERE / "protected-native.json").write_text(json.dumps(oracle, indent=2) + "\n")
