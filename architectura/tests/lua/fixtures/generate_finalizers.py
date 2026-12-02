"""Native table-finalizer lifecycle oracle, lupa==2.6 PUC 5.1-5.4/LuaJIT."""
from pathlib import Path
import importlib
import json
import subprocess
import sys

HERE=Path(__file__).resolve().parent
CASES=["early","late","reattach","remove","switch","nil_mt","false","number","callable","callable_bad","order","reattach_order","resurrect","rearm","recursive","recursive_error","new","error_string","error_nul","error_nil","error_number","error_table"]
SCRIPT=b"""function(which)
  collectgarbage('stop')
  local log={}
  local held
  local weakv=setmetatable({}, {__mode='v'})
  local weakk=setmetatable({}, {__mode='k'})
  local calls=0
  local function record(s) log[#log+1]=s end
  local mt={}
  local function fin(t)
    calls=calls+1
    record('fin:'..t.id)
    record('weak:'..tostring(weakv[1]~=nil)..':'..tostring(weakk[t]~=nil))
    if which=='resurrect' then held=t
    elseif which=='rearm' and calls==1 then setmetatable(t,mt)
    elseif which=='recursive' then
      local ok,r=pcall(collectgarbage,'collect')
      record('inner:'..tostring(ok)..':'..type(r))
    elseif which=='recursive_error' then
      if t.id=='B' then collectgarbage('collect') else error('nested payload',0) end
    elseif which=='new' and t.id=='B' then
      local added=setmetatable({id='C'},mt)
    elseif which=='error_string' and t.id=='B' then error('gc payload',0)
    elseif which=='error_nul' and t.id=='B' then error('gc\\0payload',0)
    elseif which=='error_nil' and t.id=='B' then error(nil,0)
    elseif which=='error_number' and t.id=='B' then error(23,0)
    elseif which=='error_table' and t.id=='B' then error({},0)
    end
  end
  mt.__gc=fin
  local function make(id,meta)
    local t=setmetatable({id=id},meta)
    weakv[1]=t; weakk[t]='associated'
    return t
  end
  do
    if which=='order' then
      local a,b,c={id='A'},{id='B'},{id='C'}
      setmetatable(c,mt);setmetatable(a,mt);setmetatable(b,mt)
    elseif which=='reattach_order' then
      local a,b=make('A',mt),make('B',mt);setmetatable(a,mt)
    elseif which=='late' or which=='reattach' then
      local meta={};local t=make('A',meta);meta.__gc=fin
      if which=='reattach' then setmetatable(t,meta) end
    elseif which=='remove' then
      local t=make('A',mt);mt.__gc=nil
    elseif which=='switch' then
      local t=make('A',mt);setmetatable(t,{__gc=function(t)record('other:'..t.id)end})
    elseif which=='nil_mt' then
      local t=make('A',mt);setmetatable(t,nil)
    elseif which=='false' or which=='number' or which=='callable' or which=='callable_bad' then
      local method=false
      if which=='number' then method=23 elseif which=='callable' then method=setmetatable({}, {__call=function(_,t)record('called:'..t.id)end}) end
      if which=='callable_bad' then method=setmetatable({}, {__call=false}) end
      make('A',{__gc=method})
    elseif which=='recursive' or which=='recursive_error' or which=='new' or string.sub(which,1,6)=='error_' then
      make('A',mt);make('B',mt)
    else make('A',mt) end
  end
  local outcomes={}
  for round=1,3 do
    local ok,err=pcall(collectgarbage,'collect')
    outcomes[round]={ok=ok, message=(not ok and type(err)=='string') and err or '', errtype=not ok and type(err) or ''}
    record('round:'..round..':'..tostring(weakv[1]~=nil)..':'..tostring(next(weakk)~=nil))
    if round==1 then held=nil end
  end
  return log,outcomes
end"""

if len(sys.argv) >= 2 and sys.argv[-2] == '--warningcase':
    lua=importlib.import_module('lupa.lua54').LuaRuntime(encoding=None,unpack_returned_tuples=True)
    lua.execute(b"warn('@on')")
    lua.eval(SCRIPT)(sys.argv[-1].encode())
    raise SystemExit

oracle={}
for backend,suffix in [("lua51","51"),("lua52","52"),("lua53","53"),("lua54","54"),("luajit21","-luajit")]:
    rows={}
    for case in CASES:
        lua=importlib.import_module("lupa."+backend).LuaRuntime(encoding=None,unpack_returned_tuples=True)
        logs,outcomes=lua.eval(SCRIPT)(case.encode())
        rows[case]={"log":[v.decode() for _,v in logs.items()],"outcomes":[{k.decode():(v.decode() if isinstance(v,bytes) else v) for k,v in row.items()} for _,row in outcomes.items()]}
        if backend == 'lua54':
            import lupa
            package_root=str(Path(lupa.__file__).parent.parent)
            result=subprocess.run([sys.executable,'-c',"import sys;sys.path.insert(0,sys.argv[1]);exec(compile(open(sys.argv[2]).read(),sys.argv[2],'exec'),{'__file__':sys.argv[2]})", package_root,str(Path(__file__).resolve()),'--warningcase',case],capture_output=True,check=True)
            lines=result.stderr.decode().splitlines()
            assert all(line.startswith('Lua warning: ') for line in lines),lines
            rows[case]['warnings']=[line.removeprefix('Lua warning: ') for line in lines]
    oracle[suffix]=rows
    lua=importlib.import_module('lupa.'+backend).LuaRuntime(encoding=None)
    dump=lua.eval(b"""function(source)
      local f=assert((loadstring or load)(source, '@finalizers.lua'))
      attach=setmetatable
      checkpoint=function() collectgarbage('collect') end
      collect=function() collectgarbage('collect') end
      local total=f()
      if _VERSION=='Lua 5.1' then assert(total==false) else assert(total==1) end
      return string.dump(f)
    end""")((HERE/'finalizers.lua').read_bytes())
    (HERE/('finalizers'+suffix+'.luac')).write_bytes(dump)
(HERE/"finalizers-native.json").write_text(json.dumps(oracle,indent=2)+"\n")
