"""Observe actual lua_close via Lupa 2.6 destruction, in isolated processes."""
from pathlib import Path
import gc
import importlib
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CASES = ["reachable", "late", "reattach", "remove", "replace", "false",
         "number", "callable", "rearm", "new", "new_collect", "recursive",
         "error_string", "error_nil", "error_table", "recursive_error", "pending", "compiled"]
SCRIPT = b"""function(which)
  collectgarbage('stop')
  local weakv=setmetatable({}, {__mode='v'})
  local weakk=setmetatable({}, {__mode='k'})
  local mt={}
  local function make(id)
    local t=setmetatable({id=id},mt)
    weakv[1]=t; weakk[t]=true
    return t
  end
  local function fin(t)
    record('fin:'..t.id)
    record('weak:'..tostring(weakv[1]~=nil)..':'..tostring(weakk[t]~=nil))
    if t.id=='B' then
      if which=='rearm' then setmetatable(t,mt)
      elseif which=='new' or which=='new_collect' then
        make('C')
        if which=='new_collect' then collectgarbage('collect') end
      elseif which=='error_string' or which=='pending' then error('close payload',0)
      elseif which=='error_nil' then error(nil,0)
      elseif which=='error_table' then error({},0)
      end
    end
    if which=='recursive' or which=='recursive_error' then
      if which=='recursive_error' and t.id=='A' then error('inner payload',0) end
      local ok,result=pcall(collectgarbage,'collect')
      record('inner:'..tostring(ok)..':'..type(result))
    end
  end
  if which~='late' and which~='reattach' then mt.__gc=fin end
  keep={make('A'),make('B')}
  if which=='late' or which=='reattach' then
    mt.__gc=fin
    if which=='reattach' then
      setmetatable(keep[1],mt);setmetatable(keep[2],mt)
    end
  elseif which=='remove' then mt.__gc=nil
  elseif which=='replace' then mt.__gc=function(t)record('other:'..t.id)end
  elseif which=='false' then mt.__gc=false
  elseif which=='number' then mt.__gc=23
  elseif which=='callable' then mt.__gc=setmetatable({}, {__call=function(_,t)record('called:'..t.id)end})
  elseif which=='pending' then
    keep=nil
    local ok=pcall(collectgarbage,'collect')
    record('prepared:'..tostring(ok))
    keep={make('C')}
  end
end"""

if len(sys.argv) >= 3 and sys.argv[-3] == '--child':
    backend, case = sys.argv[-2:]
    lua = importlib.import_module('lupa.' + backend).LuaRuntime(encoding=None)
    if backend == 'lua54':
        lua.execute(b"warn('@on')")
    # A Python callback becomes finalizable userdata. A nested collection while
    # closing can finalize that recorder before later tables, corrupting the
    # observation. Native print is a light C function and has no such lifetime.
    lua.execute(b"io.stdout:setvbuf('no');function record(s) print('__ARCHSEM_EVENT__'..s) end")
    if case == 'compiled':
        lua.execute(b"collectgarbage('stop');attach=setmetatable;function checkpoint(id,captured) record('compiled:'..id..':'..captured) end")
        lua.execute((HERE/'shutdown.lua').read_bytes())
    else:
        lua.eval(SCRIPT)(case.encode())
    del lua
    gc.collect()
    print(json.dumps({'closed':True}), flush=True)
    raise SystemExit

import lupa
package_root = str(Path(lupa.__file__).parent.parent)
runner = "import sys;sys.path.insert(0,sys.argv[1]);exec(compile(open(sys.argv[2]).read(),sys.argv[2],'exec'),{'__file__':sys.argv[2]})"
oracle = {}
for backend, suffix in [('lua51','51'), ('lua52','52'), ('lua53','53'), ('lua54','54'), ('luajit21','-luajit')]:
    oracle[suffix] = {}
    for case in CASES:
        try:
            result = subprocess.run([sys.executable, '-c', runner, package_root,
                str(Path(__file__).resolve()), '--child', backend, case],
                capture_output=True, check=True, timeout=4)
            output, stderr, status = result.stdout, result.stderr, 'closed'
        except subprocess.TimeoutExpired as error:
            output, stderr, status = error.stdout or b'', error.stderr or b'', 'timeout'
        lines = [({'event':line.decode().removeprefix('__ARCHSEM_EVENT__')}
                  if line.startswith(b'__ARCHSEM_EVENT__') else json.loads(line))
                  for line in output.splitlines()]
        if status == 'closed':
            assert lines[-1] == {'closed':True}
        warnings = stderr.decode().splitlines()
        assert all(line.startswith('Lua warning: ') for line in warnings), warnings
        oracle[suffix][case] = {'status':status,'events':[row['event'] for row in lines if 'event' in row],
            'warnings':[line.removeprefix('Lua warning: ') for line in warnings]}
    lua = importlib.import_module('lupa.'+backend).LuaRuntime(encoding=None)
    dump = lua.eval(b"function(source) return string.dump(assert((loadstring or load)(source,'@shutdown.lua'))) end")((HERE/'shutdown.lua').read_bytes())
    (HERE/('shutdown'+suffix+'.luac')).write_bytes(dump)
(HERE/'shutdown-native.json').write_text(json.dumps(oracle, indent=2)+'\n')
