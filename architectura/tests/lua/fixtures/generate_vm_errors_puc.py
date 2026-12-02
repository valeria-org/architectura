"""Native PUC VM-error oracle, using Lupa 2.6 and official luac 5.1.5/5.2.4/5.3.6.

argv[1] is the directory containing luac-5.1.5.exe, luac-5.2.4.exe,
and luac-5.3.6.exe (or the same names without .exe on Unix). Genuine stripped
5.1/5.2 chunks need luac: their string.dump does not accept a strip option.
"""
from pathlib import Path
import importlib
import json
import subprocess
import sys

HERE=Path(__file__).resolve().parent
CASES=[('call_local','nil','nil'),('call_local','named:Thing','nil'),('call_global','nil','nil'),
       ('call_field','table','nil'),('call_method','table','nil'),('call_index','table','nil'),
       ('call_upvalue','false','nil'),('call_constant','nil','nil'),('call_flow','false','nil'),('call_flow','true','nil'),
       ('index','false','nil'),('newindex','int:2','nil'),('key','table','nil'),('key','table','nan'),
       ('len','false','nil'),('arith','named:Widget','int:2'),('arith','false','int:2'),
       ('arith','int:2','false'),('arith','string:2','false'),('arith','string:bad','int:2'),
       ('arith_const','false','nil'),('arith_flip','false','nil'),('upvalue_arith','false','int:2'),
       ('unm','false','nil'),('unm','string:bad','nil'),('compare','named:X','named:Y'),
       ('compare','named:X','named:X'),('compare','nil','false'),('compare','int:2','string:2'),
       ('concat','false','string:x'),('concat','string:x','false'),
       ('for_initial','false','nil'),('for_limit','false','nil'),('for_step','false','nil'),
       ('for_multi','false','false'),('for_iterator','false','nil'),('meta_call','nil','nil'),
       ('meta_unm','nil','nil'),('index_redirect','nil','nil'),('newindex_redirect','nil','nil'),
       ('index_loop','nil','nil'),('newindex_loop','nil','nil')]
MODERN=b"""elseif which == 'bit' then return left&right
elseif which == 'bit_const' then return left&1
elseif which == 'bnot' then return ~left
elseif which == 'div_zero' then return left//right
elseif which == 'mod_zero' then return left%right
"""
SETUP=b"""function(dump,which,a,b,handled)
  attach=setmetatable
  local loadchunk=loadstring or load
  local f=assert(loadchunk(dump,'=?'))
  local function value(s)
    if s=='nil' then return nil elseif s=='false' then return false elseif s=='true' then return true
    elseif s=='table' then return {} elseif s=='nan' then return 0/0
    elseif s:sub(1,4)=='int:' or s:sub(1,6)=='float:' then return tonumber(s:match(':(.*)'))
    elseif s:sub(1,7)=='string:' then return s:sub(8)
    elseif s:sub(1,6)=='named:' then return setmetatable({}, {__name=s:sub(7)}) end
    error('bad descriptor')
  end
  local handlers={}
  local function execute() return f(which,value(a),value(b)) end
  local ok,message
  if handled then ok,message=xpcall(execute,function(err) handlers[#handlers+1]=err;return 'handled:'..err end)
  else ok,message=pcall(execute) end
  return ok,message,handlers
end"""
oracle=[]
prefix=[]
finalizers=[]
for version,backend in [('5.1.5','lua51'),('5.2.4','lua52'),('5.3.6','lua53')]:
    suffix=version[0]+version[2]
    lua=importlib.import_module('lupa.'+backend).LuaRuntime(encoding=None,unpack_returned_tuples=True)
    source=(HERE/'vm-errors-puc.lua').read_bytes()
    cases=CASES.copy()
    if suffix!='51': cases.append(('meta_len','nil','nil'))
    if suffix=='53':
        source=source.replace(b'-- Lua 5.3-only syntax is inserted here by generate_vm_errors_puc.py.',MODERN)
        cases += [('bit','float:1.5','int:1'),('bit','int:1','float:1.5'),
                  ('bit','string:1','float:1.5'),('bit','string:1.5','int:1'),
                  ('bit','string:x','int:2'),('bit_const','float:1.5','nil'),
                  ('bnot','float:1.5','nil'),('div_zero','int:1','int:0'),('mod_zero','int:1','int:0')]
    normal=lua.eval(b"function(s) return string.dump(assert((loadstring or load)(s,'@vm-errors-puc.lua'))) end")(source)
    (HERE/('vm-errors-puc'+suffix+'.luac')).write_bytes(normal)
    compiler=Path(sys.argv[1])/('luac-'+version+('.exe' if sys.platform=='win32' else ''))
    stripped_path=HERE/('vm-errors-puc'+suffix+'-stripped.luac')
    subprocess.run([str(compiler),'-s','-o',str(stripped_path),'-'],input=source,check=True,capture_output=True,timeout=8)
    stripped=stripped_path.read_bytes()
    run=lua.eval(SETUP)
    for strip,dump in [(False,normal),(True,stripped)]:
        for handled in [False,True]:
            for which,a,b in cases:
                ok,message,handlers=run(dump,which.encode(),a.encode(),b.encode(),handled)
                assert not ok,(version,which,a,b,message)
                oracle.append({'version':suffix,'case':which,'args':[a,b],'stripped':strip,'protected':handled,
                               'message':message.decode(), 'handlers':[v.decode() for _,v in handlers.items()]})
    for name in [b'@short.lua', b'='+b'L'*80, b'@'+b'path/'*25+b'end.lua',
                 b'one line', b'first\nsecond',b'first\rsecond',b'x'*43,b'x'*45,b'x'*80,b'@ab\0cd',b'ab\0cd',b'',b'=']:
        dump,message=lua.eval(b"""function(name)
          local f=assert((loadstring or load)('local value=false;return #value',name))
          local ok,err=pcall(f);assert(not ok);return string.dump(f),err
        end""")(name)
        prefix.append({'version':suffix,'bytes':list(dump),'message':message.decode()})
    if suffix=='51':
        for dump in [stripped,normal]:
            names=[b'@loaded51.lua',b'=literal-loader',b'@'+b'path/'*25+b'end.lua',b'inline\rsecond'] if dump==stripped else [b'@ignored.lua']
            for name in names:
                message=lua.eval(b"""function(dump,name)
                  local f=assert(loadstring(dump,name));local ok,err=pcall(f,'len',false)
                  assert(not ok);return err
                end""")(dump,name)
                prefix.append({'version':suffix,'bytes':list(dump),'message':message.decode(),
                               'loader_name':list(name),'case':'len'})
    dump,runs=lua.eval(b"""function()
      collectgarbage('stop')
      local calls=0
      record=function() calls=calls+1 end
      local f=assert((loadstring or load)('record();local value=false;return #value','@vm-error-finalizer.lua'))
      local mt={__gc=f}
      do local a=setmetatable({},mt);local b=setmetatable({},mt) end
      local runs={}
      for i=1,3 do
        local ok,message=pcall(collectgarbage,'collect')
        runs[i]={ok=ok,message=not ok and message or nil,calls=calls}
      end
      return string.dump(f),runs
    end""")()
    rows=[{'ok':v[b'ok'],'message':v[b'message'].decode() if v[b'message'] is not None else None,
           'calls':v[b'calls']} for _,v in runs.items()]
    assert [r['calls'] for r in rows]==([0,0,0] if suffix=='51' else [1,2,2])
    finalizers.append({'version':suffix,'bytes':list(dump),'runs':rows})
(HERE/'vm-errors-puc-native.json').write_text(json.dumps(oracle,indent=2)+'\n')
(HERE/'vm-errors-puc-prefix.json').write_text(json.dumps(prefix,indent=2)+'\n')
(HERE/'vm-errors-puc-finalizers.json').write_text(json.dumps(finalizers,indent=2)+'\n')
