"""Native LuaJIT errors with lupa==2.6 and a pinned bit-operator interpreter.

argv[1:3] are LuaJIT executables built from upstream commit
2a8e017ef1ece6a95b983ffca073d30609dce7c4, with FFI enabled: default GC64/FR2,
then nogc64/FR1 on x64.
Both native references execute with JIT compilation disabled.
"""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
from lupa.luajit21 import LuaRuntime

HERE = Path(__file__).resolve().parent
lua = LuaRuntime(encoding=None, unpack_returned_tuples=True)
lua.execute(b'jit.off()')
native_executable = Path(sys.argv[1]).resolve()
native_fr1_executable = Path(sys.argv[2]).resolve()
source = (HERE / 'vm-errors-puc.lua').read_bytes()
source = source.replace(b'-- Lua 5.3-only syntax is inserted here by generate_vm_errors_puc.py.', b'''
elseif which == 'call_local_notail' then local target=left;local result=target();return result
elseif which == 'call_global_notail' then local result=absent_global();return result
elseif which == 'call_field_notail' then local result=left.missing();return result
elseif which == 'call_method_notail' then local result=left:missing();return result
elseif which == 'call_upvalue_notail' then local function f() local result=left();return result end;return f()
elseif which == 'call_meta_false' then local target=attach({}, {__call=false});return target()
elseif which == 'call_table_chain' then local method=attach({}, {__call=function() return 1 end});return attach({}, {__call=method})()
elseif which == 'unm_upvalue' then local function f() return -left end;return f()
elseif which == 'arith_bad_right' then return 1-left
elseif which == 'arith_global' then return absent_global+1
elseif which == 'arith_field' then return left.missing+1
elseif which == 'arith_global_copy' then local target=absent_global;return target+1
''')
cases = [
    ('call_local', 'nil', 'nil'), ('call_local', 'named:Thing', 'nil'),
    ('call_global', 'nil', 'nil'), ('call_field', 'table', 'nil'),
    ('call_method', 'table', 'nil'), ('call_index', 'table', 'nil'),
    ('call_upvalue', 'false', 'nil'), ('call_constant', 'nil', 'nil'),
    ('call_flow', 'false', 'nil'), ('call_flow', 'true', 'nil'),
    ('index', 'false', 'nil'), ('newindex', 'int:2', 'nil'),
    ('key', 'table', 'nil'), ('key', 'table', 'nan'), ('len', 'false', 'nil'),
    ('arith', 'named:Widget', 'int:2'), ('arith', 'false', 'int:2'),
    ('arith', 'int:2', 'false'), ('arith', 'string:2', 'false'),
    ('arith', 'string:bad', 'int:2'), ('arith_const', 'false', 'nil'),
    ('arith_flip', 'false', 'nil'), ('upvalue_arith', 'false', 'int:2'),
    ('unm', 'false', 'nil'), ('unm', 'string:bad', 'nil'),
    ('compare', 'named:X', 'named:Y'), ('compare', 'named:X', 'named:X'),
    ('compare', 'nil', 'false'), ('compare', 'int:2', 'string:2'),
    ('concat', 'false', 'string:x'), ('concat', 'string:x', 'false'),
    ('for_initial', 'false', 'nil'), ('for_limit', 'false', 'nil'),
    ('for_step', 'false', 'nil'), ('for_multi', 'false', 'false'),
    ('for_iterator', 'false', 'nil'), ('meta_call', 'nil', 'nil'),
    ('meta_unm', 'nil', 'nil'), ('index_redirect', 'nil', 'nil'),
    ('newindex_redirect', 'nil', 'nil'), ('index_loop', 'nil', 'nil'),
    ('newindex_loop', 'nil', 'nil'),
    ('call_local_notail', 'nil', 'nil'), ('call_global_notail', 'nil', 'nil'),
    ('call_field_notail', 'table', 'nil'), ('call_method_notail', 'table', 'nil'),
    ('call_upvalue_notail', 'false', 'nil'), ('call_meta_false', 'nil', 'nil'),
    ('call_table_chain', 'nil', 'nil'), ('unm_upvalue', 'false', 'nil'),
    ('arith_bad_right', 'false', 'nil'), ('arith_global', 'nil', 'nil'),
    ('arith_field', 'table', 'nil'), ('arith_global_copy', 'nil', 'nil'),
]
RUN_SOURCE = b'''function(dump, which, a, b, handled)
  attach = setmetatable
  local f = assert(loadstring(dump, '=?'))
  local function value(s)
    if s=='nil' then return nil elseif s=='false' then return false elseif s=='true' then return true
    elseif s=='table' then return {} elseif s=='nan' then return 0/0
    elseif s:sub(1,4)=='int:' or s:sub(1,6)=='float:' then return tonumber(s:match(':(.*)'))
    elseif s:sub(1,7)=='string:' then return s:sub(8)
    elseif s:sub(1,6)=='named:' then return setmetatable({}, {__name=s:sub(7)}) end
    error('bad descriptor')
  end
  local handlers = {}
  local function execute() return f(which, value(a), value(b)) end
  local ok, message
  if handled then
    ok, message = xpcall(execute, function(err)
      handlers[#handlers+1]=err
      if handled=='fault' then return f('len',false) end
      return 'handled:'..err
    end)
  else ok, message = pcall(execute) end
  return ok, message, handlers
end'''
run = lua.eval(RUN_SOURCE)
dump = lua.eval(b"function(s,strip) return string.dump(assert(loadstring(s,'@vm-errors-jit.lua')),strip) end")
oracle = []
for stripped in [False, True]:
    chunk = dump(source, stripped)
    (HERE / ('vm-errors-jit' + ('-stripped' if stripped else '') + '.luac')).write_bytes(chunk)
    for handled in [False, True]:
        for which, a, b in cases:
            ok, message, handlers = run(chunk, which.encode(), a.encode(), b.encode(), handled)
            assert not ok, (which, a, b, message)
            oracle.append({'case': which, 'args': [a,b], 'stripped': stripped,
                           'protected': handled, 'message': message.decode(),
                           'handlers': [v.decode() for _,v in handlers.items()]})
    ok, message, handlers = run(chunk, b'arith', b'false', b'int:2', b'fault')
    assert not ok and message == b'error in error handling'
    oracle.append({'case': 'arith', 'args': ['false','int:2'], 'stripped': stripped,
                   'protected': True, 'handler_error': True, 'message': message.decode(),
                   'handlers': [v.decode() for _,v in handlers.items()]})
(HERE / 'vm-errors-jit-native.json').write_text(json.dumps(oracle, indent=2) + '\n')
prefix = []
for name in [b'@short.lua', b'='+b'L'*80, b'@'+b'path/'*25+b'end.lua',
             b'one line', b'first\nsecond', b'first\rsecond', b'first\tsecond',
             b'first\x1fsecond', b'x'*45, b'x'*47, b'x'*48, b'x'*49,
             b'@'+b'x'*59, b'@'+b'x'*60, b'@ab\0cd', b'ab\0cd',
             b'@ab\0'+b'X'*80, b'', b'=', b'\x1bLJloader']:
    for stripped in [False, True]:
        chunk, message, loader = lua.eval(b'''function(name, strip)
          local f=assert(loadstring('local value=false;return #value', name))
          local dump=string.dump(f, strip)
          local loader=strip and name or '@ignored.lua'
          local loaded=assert(loadstring(dump, loader))
          local ok,err=pcall(loaded);assert(not ok);return dump,err,loader
        end''')(name, stripped)
        prefix.append({'bytes': list(chunk), 'loader_name': list(loader),
                       'stripped': stripped, 'message': message.decode()})
(HERE / 'vm-errors-jit-prefix.json').write_text(json.dumps(prefix, indent=2) + '\n')

bit_source = source.replace(b'\nend\n', b'''
elseif which == 'band' then return left & right
elseif which == 'bor' then return left | right
elseif which == 'bxor' then return left ~ right
elseif which == 'bnot' then return ~left
elseif which == 'bshl' then return left << right
elseif which == 'bshr' then return left >> right
elseif which == 'bsar' then return left ~>> right
elseif which == 'bit_meta' then return attach({}, {__band=function() return 'called' end}) & 1
end
''')
bit_cases = cases.copy()
for op in ['band', 'bor', 'bxor', 'bshl', 'bshr', 'bsar']:
    bit_cases += [(op, 'false', 'int:2'), (op, 'int:2', 'false'),
                  (op, 'string:2', 'int:2'), (op, 'int:2', 'string:2'),
                  (op, 'named:Bit', 'false')]
bit_cases += [('bnot', 'false', 'nil'), ('bnot', 'string:2', 'nil')]
bit_cases += [('bit_meta', 'nil', 'nil')]
lua_cases = '{' + ','.join('{' + ','.join(json.dumps(v) for v in row) + '}' for row in bit_cases) + '}'
# The standalone interpreter avoids mixing a different VM's C ABI into Lupa.
native_script = b'jit.off(); local run = ' + RUN_SOURCE + br'''
local function encode(v)
  if type(v)=='string' then
    return '"'..v:gsub('[%z\1-\31\\"]',function(c)
      return string.format('\\u%04x',string.byte(c))
    end)..'"'
  elseif type(v)=='boolean' or type(v)=='number' then return tostring(v)
  elseif type(v)=='table' then
    local out={};local array=true
    for k in pairs(v) do if type(k)~='number' then array=false;break end end
    if array then for i=1,#v do out[#out+1]=encode(v[i]) end
    else for k,item in pairs(v) do out[#out+1]=encode(k)..':'..encode(item) end end
    return (array and '[' or '{')..table.concat(out,',')..(array and ']' or '}')
  end
  error('unexpected JSON type')
end
local source=assert(io.open(arg[1],'rb')):read('*a')
local cases=CASES
local oracle={}
for _,strip in ipairs{false,true} do
  local dump=string.dump(assert(loadstring(source,'@vm-errors-jit-bit.lua')),strip)
  local path=arg[2]..'/vm-errors-jit-bit'..arg[3]..(strip and '-stripped' or '')..'.luac'
  local file=assert(io.open(path,'wb'));file:write(dump);file:close()
  for _,handled in ipairs{false,true} do
    for _,case in ipairs(cases) do
      local ok,message,handlers=run(dump,case[1],case[2],case[3],handled)
      assert(not ok,case[1]..':'..case[2]..':'..case[3])
      oracle[#oracle+1]={case=case[1],args={case[2],case[3]},stripped=strip,
                        protected=handled,message=message,handlers=handlers}
    end
  end
  local ok,message,handlers=run(dump,'arith','false','int:2','fault')
  assert(not ok and message=='error in error handling')
  oracle[#oracle+1]={case='arith',args={'false','int:2'},stripped=strip,
                    protected=true,handler_error=true,message=message,handlers=handlers}
end
io.write(encode(oracle))
'''.replace(b'CASES', lua_cases.encode())
with tempfile.TemporaryDirectory(prefix='architectura-jit-error-oracle-') as directory:
    script_path = Path(directory) / 'oracle.lua'
    script_path.write_bytes(native_script)
    source_path = Path(directory) / 'cases.lua'
    source_path.write_bytes(bit_source)
    for executable, suffix in [(native_executable, ''), (native_fr1_executable, '-fr1')]:
        native = subprocess.run([str(executable), str(script_path), str(source_path), str(HERE), suffix],
                                capture_output=True, timeout=15)
        assert native.returncode == 0, native.stderr.decode(errors='replace')
        bit_oracle = json.loads(native.stdout)
        flags = (HERE / ('vm-errors-jit-bit' + suffix + '.luac')).read_bytes()[4]
        assert flags & 0x18 == (0x10 if suffix else 0x18), hex(flags)
        (HERE / ('vm-errors-jit-bit' + suffix + '-native.json')).write_text(json.dumps(bit_oracle, indent=2, sort_keys=True) + '\n')
