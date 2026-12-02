"""Lua 5.4 VM error strings from real compiler/native execution (lupa==2.6)."""
from pathlib import Path
import json
from lupa.lua54 import LuaRuntime

HERE=Path(__file__).resolve().parent
CASES=[('call_local','nil','nil'),('call_global','nil','nil'),('call_field','table','nil'),
       ('call_method','table','nil'),('call_index','table','nil'),('call_upvalue','false','nil'),
       ('index','false','nil'),('newindex','int:2','nil'),('key','table','nil'),
       ('key','table','nan'),('len','false','nil'),('arith','named:Widget','int:2'),
       ('arith','false','int:2'),('arith','int:2','false'),('arith_const','false','nil'),
       ('arith_flip','false','nil'),('unm','false','nil'),('bit','float:1.5','int:1'),
       ('bit','int:1','float:1.5'),('bit_const','float:1.5','nil'),('bnot','float:1.5','nil'),
       ('bit','string:x','int:2'),('compare','named:X','named:Y'),('compare','named:X','named:X'),
       ('compare','nil','false'),('concat','false','string:x'),('concat','string:x','false'),
       ('div_zero','int:1','int:0'),('mod_zero','int:1','int:0'),
       ('for_initial','false','nil'),('for_limit','false','nil'),('for_step','false','nil'),
       ('for_step','int:0','nil'),('close_bad','table','nil'),('close_method','nil','nil'),
       ('close_unwind','nil','nil'),('meta_call','nil','nil'),('index_redirect','nil','nil'),
       ('newindex_redirect','nil','nil'),('index_loop','nil','nil'),('newindex_loop','nil','nil'),
       ('scoped_error','false','nil'),('arith','string:bad','int:2'),
       ('arith','int:2','string:bad'),('arith_const','string:bad','nil'),
       ('unm','string:bad','nil'),('div_zero','string:1','string:0'),
       ('mod_zero','string:1','string:0'),('for_close_bad','table','nil'),
       ('for_iterator','false','nil'),('call_constant','nil','nil'),('call_flow','false','nil')]
SETUP=b"""function(source,which,a,b,strip,handled)
  attach=setmetatable
  local seen={}
  local handlers={}
  observe=function(value) seen[#seen+1]=value end
  local function value(s)
    if s=='nil' then return nil elseif s=='false' then return false
    elseif s=='table' then return {} elseif s=='nan' then return 0/0
    elseif s:sub(1,4)=='int:' or s:sub(1,6)=='float:' then return tonumber(s:match(':(.*)'))
    elseif s:sub(1,7)=='string:' then return s:sub(8)
    elseif s:sub(1,6)=='named:' then return setmetatable({}, {__name=s:sub(7)}) end
    error('bad argument descriptor')
  end
  local f=assert(load(source,'@vm-errors54.lua'))
  local dump=string.dump(f,strip)
  if strip then f=assert(load(dump)) end
  local ok,result
  if handled then
    ok,result=xpcall(f,function(err) handlers[#handlers+1]=err;return 'handled:'..err end,which,value(a),value(b))
  else ok,result=pcall(f,which,value(a),value(b)) end
  return dump,ok,result,seen,handlers
end"""
source=(HERE/'vm-errors54.lua').read_bytes()
lua=LuaRuntime(encoding=None,unpack_returned_tuples=True)
run=lua.eval(SETUP)
oracle=[]
for strip in [False,True]:
    for handled in [False,True]:
        for which,a,b in CASES:
            dump,ok,message,seen,handlers=run(source,which.encode(),a.encode(),b.encode(),strip,handled)
            assert not ok, (which,a,b,message)
            oracle.append({'case':which,'args':[a,b],'stripped':strip,'protected':handled,'message':message.decode(),
                           'observed':[v.decode() for _,v in seen.items()], 'handlers':[v.decode() for _,v in handlers.items()]})
            (HERE/('vm-errors54-stripped.luac' if strip else 'vm-errors54.luac')).write_bytes(dump)
(HERE/'vm-errors54-native.json').write_text(json.dumps(oracle,indent=2)+'\n')

# Actual message source rendering, including truncation, NULs and absent lines.
prefix=[]
for name in [b'@short.lua', b'='+b'L'*80, b'@'+b'path/'*25+b'end.lua',
             b'one line', b'first\nsecond', b'x'*45, b'x'*80, b'@ab\0cd',b'ab\0cd',b'',b'=']:
    dump,message=lua.eval(b"""function(name)
      local f=assert(load('local value=false;return #value',name))
      local ok,err=pcall(f);assert(not ok);return string.dump(f),err
    end""")(name)
    prefix.append({'bytes':list(dump),'message':message.decode()})
(HERE/'vm-errors54-prefix.json').write_text(json.dumps(prefix,indent=2)+'\n')
