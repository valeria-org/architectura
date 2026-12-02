"""Native Lua 5.4 close-scope oracle and real compiler fixture (lupa==2.6)."""
from pathlib import Path
import json
from lupa.lua54 import LuaRuntime

HERE = Path(__file__).resolve().parent
CASES = ['normal','block','goto','break','nil_false','iterator','body_error','body_error_gc',
         'body_nil','body_false','b_error','a_error','both_errors','block_error',
         'close_nil','close_false','late_replace','return_open','return_closed',
         'handler','handler_errors','handler_chain','callable','replace_next']
SETUP = b"""function(source, which)
  collectgarbage('stop')
  local events={}
  local handler_failed=false
  local function describe(value)
    local kind=type(value)
    if kind=='table' then return 'table:'..value.id..':'..tostring(not not value.closed) end
    return kind..':'..tostring(value)
  end
  attach=setmetatable
  throw=function(value) error(value,0) end
  protect=function(f,h) return xpcall(f,h) end
  observe=function(t,cause,stage)
    collectgarbage('collect')
    events[#events+1]=(stage or 'close')..':'..t.id..':'..describe(cause)
  end
  observe_item=function(value)
    collectgarbage('collect');events[#events+1]='item:'..value
  end
  observe_handler=function(value)
    collectgarbage('collect');events[#events+1]='handler:'..describe(value)
    if which=='handler_chain' and not handler_failed then
      handler_failed=true;error({id='handler_failure'},0)
    end
  end
  observe_finalized=function(t) events[#events+1]='finalize:'..t.id end
  produce=function()
    local values={};for i=1,300 do values[i]={id='R'} end
    return table.unpack(values)
  end
  local f=assert(load(source,'@scopes54.lua'))
  local packed=table.pack(pcall(f,which))
  local values={}
  for i=2,packed.n do values[#values+1]=describe(packed[i]) end
  return string.dump(f),events,packed[1],values
end"""
oracle={}
for case in CASES:
    lua=LuaRuntime(encoding=None,unpack_returned_tuples=True)
    dump,events,ok,values=lua.eval(SETUP)((HERE/'scopes54.lua').read_bytes(),case.encode())
    oracle[case]={'events':[v.decode() for _,v in events.items()], 'ok':ok,
                  'values':[v.decode() for _,v in values.items()]}
    (HERE/'scopes54.luac').write_bytes(dump)
(HERE/'scopes54-native.json').write_text(json.dumps(oracle,indent=2)+'\n')
lua=LuaRuntime(encoding=None,unpack_returned_tuples=True)
dump=lua.eval(b"""function(source)
  attach=setmetatable
  observe_capture=function()
    local name,value=debug.getlocal(3,1)
    assert(name=='x' and value==1)
  end
  local f=assert(load(source,'@scope-capture54.lua'))
  local value,getter=f()
  assert(value==1 and getter()==9)
  return string.dump(f)
end""")((HERE/'scope-capture54.lua').read_bytes())
(HERE/'scope-capture54.luac').write_bytes(dump)
