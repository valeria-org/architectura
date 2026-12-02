"""Compile strong-GC/closed-capture fixtures with lupa==2.6, all standard VMs."""
from pathlib import Path
import importlib

HERE = Path(__file__).resolve().parent
for backend, suffix in [("lua51", "51"), ("lua52", "52"), ("lua53", "53"), ("lua54", "54"), ("luajit21", "-luajit")]:
    lua = importlib.import_module("lupa." + backend).LuaRuntime(encoding=None)
    finalizers = lua.execute(b"local calls=0; do local t=setmetatable({}, {__gc=function() calls=calls+1 end}) end; collectgarbage('collect'); collectgarbage('collect'); return calls")
    assert finalizers == (0 if backend in ["lua51", "luajit21"] else 1)
    compile_check = lua.eval(b"""function(source, name)
      local f = assert((loadstring or load)(source, '@'..name..'.lua'))
      if name == 'gc-handler' then
        collect = function() collectgarbage('collect') end
        throw_new = function() error({replacement=false}, 0) end
        local ok, value = f()
        assert(ok == false and value == false)
      elseif name == 'gc-capture' then
        local value = {}
        local closure = f(value)
        collectgarbage('collect')
        assert(rawequal(closure(), value))
      else
        collect = function() collectgarbage('collect') end
        produce = function()
          local values = {}
          for i=1,300 do values[i]={} end
          return (unpack or table.unpack)(values)
        end
        local a,b,c = {},{},{}
        local x,y,z = f(a,b,c)
        assert(rawequal(a,x) and rawequal(b,y) and rawequal(c,z))
        local values = {f()}
        assert(#values == 300)
        for i=1,300 do assert(type(values[i])=='table') end
      end
      return string.dump(f)
    end""")
    for name in ["gc", "gc-capture", "gc-handler"]:
        dump = compile_check((HERE / (name + ".lua")).read_bytes(), name.encode("ascii"))
        (HERE / (name + suffix + ".luac")).write_bytes(dump)
