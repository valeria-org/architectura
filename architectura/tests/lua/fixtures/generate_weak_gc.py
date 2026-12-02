"""Native weak/ephemeron oracle with lupa==2.6, PUC 5.1-5.4 and LuaJIT."""
from pathlib import Path
import importlib
import json

HERE = Path(__file__).resolve().parent
MODES = ["", "k", "v", "kv", "vk", "k\0v", "\0k", "xv", "K", "number", "false", "nil"]
KEYS = ["false", "true", "integer", "float", "string", "table", "function"]
VALUES = ["nil"] + KEYS
body = b"""function(mode, kt, vt, mask, cycle)
  collectgarbage('stop')
  local function build()
    local serial=0
    local function make(kind)
      serial=serial+1
      if kind=='nil' then return nil
      elseif kind=='false' then return false
      elseif kind=='true' then return true
      elseif kind=='integer' then return 123
      elseif kind=='float' then return 1.25
      elseif kind=='string' then return string.rep('weak-string-',30)..serial
      elseif kind=='table' then return {}
      else local unique={}; return function() return unique end end
    end
    local key,value=make(kt),make(vt)
    if cycle=='self' then value=key
    elseif cycle=='back' then value.back=key end
    local setting=mode
    if mode=='number' then setting=23 elseif mode=='false' then setting=false elseif mode=='nil' then setting=nil end
    local weak=setmetatable({}, {__mode=setting})
    weak[key]=value
    local watch=setmetatable({key,value}, {__mode='v'})
    local roots={}
    if mask%2==1 then roots.key=key end
    if math.floor(mask/2)%2==1 then roots.value=value end
    return weak,watch,roots
  end
  local weak,watch,roots=build()
  local out={}
  for round=1,2 do
    collectgarbage('collect')
    local count=0; for _ in pairs(weak) do count=count+1 end
    out[#out+1]={count,watch[1]~=nil,watch[2]~=nil}
  end
  assert(roots)
  return out
end"""

oracle = {}
for backend, suffix in [("lua51", "51"), ("lua52", "52"), ("lua53", "53"), ("lua54", "54"), ("luajit21", "-luajit")]:
    lua = importlib.import_module("lupa." + backend).LuaRuntime(encoding=None, unpack_returned_tuples=True)
    run = lua.eval(body)
    rows=[]
    for mode in MODES:
        for kt in KEYS:
            for vt in VALUES:
                for mask in range(4):
                    rounds=run(mode.encode(),kt.encode(),vt.encode(),mask,b"none")
                    rows.append([mode,kt,vt,mask,"none",[[int(row[1]),bool(row[2]),bool(row[3])] for _,row in rounds.items()]])
        for cycle in ["self","back"]:
            for mask in range(4):
                rounds=run(mode.encode(),b"table",b"table",mask,cycle.encode())
                rows.append([mode,"table","table",mask,cycle,[[int(row[1]),bool(row[2]),bool(row[3])] for _,row in rounds.items()]])
    oracle[suffix]=rows
    for name in ["weak-scope","weak-argument","weak-flip"]:
        source=(HERE/(name+".lua")).read_bytes()
        check=lua.eval(b"""function(source,name,modern)
          local weak
          weak_table=function() weak=setmetatable({}, {__mode='k'}); return weak end
          install=function(w) local key={}; w[key]={back=key}; return key end
          flip=function() getmetatable(weak).__mode='v' end
          collect=function()
            collectgarbage('collect')
            local entries=0; for _ in pairs(weak) do entries=entries+1 end
            assert(entries==((modern or getmetatable(weak).__mode=='v') and 0 or 1))
          end
          local f=assert((loadstring or load)(source,'@'..name..'.lua'))
          assert(f()==weak)
          return string.dump(f)
        end""")
        dump=check(source,name.encode(),backend not in ["lua51","luajit21"])
        (HERE/(name+suffix+".luac")).write_bytes(dump)
(HERE / "weak-gc-native.json").write_text(json.dumps(oracle,separators=(",", ":"))+"\n")
