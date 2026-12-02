"""Observe native LuaJIT debug names with lupa==2.6, with JIT compilation off.

Suspended frames stop at an isolated pause call on each probe line. Tests map
that line to its sole CALL instruction, independently of debug-local decoding.
"""
from pathlib import Path
import json
from lupa.luajit21 import LuaRuntime

HERE = Path(__file__).resolve().parent
lua = LuaRuntime(encoding=None, unpack_returned_tuples=True)
source = (HERE / 'debug-names-jit.lua').read_bytes()
probe = lua.eval(b'''function(source, strip)
  jit.off()
  local util = require('jit.util')
  local f = assert(loadstring(source, '@debug-names-jit.lua'))()
  local dump = string.dump(f, strip)
  local rows = {}
  local co = coroutine.create(f)
  local ok, marker = coroutine.resume(co, coroutine.yield, 91, 92)
  while coroutine.status(co) == 'suspended' do
    assert(ok)
    local info = debug.getinfo(co, 1, 'fl')
    assert(info.func == f)
    local names = {}
    for slot = 1, util.funcinfo(f).stackslots do
      local name = debug.getlocal(co, 1, slot)
      if not name or name == '(*temporary)' then break end
      names[#names+1] = name
    end
    rows[#rows+1] = {line=info.currentline, marker=marker, names=names}
    ok, marker = coroutine.resume(co)
  end
  assert(ok and type(marker) == 'function')
  local child = marker
  local upvalues = {}
  for index=0, util.funcinfo(f).upvalues-1 do
    upvalues[#upvalues+1] = util.funcuvname(f, index)
  end
  local child_upvalues = {}
  for index=0, util.funcinfo(child).upvalues-1 do
    child_upvalues[#child_upvalues+1] = util.funcuvname(child, index)
  end
  return dump, rows, upvalues, child_upvalues
end''')

def strings(table):
    return [value.decode() for _, value in table.items()]

dump, rows, upvalues, child_upvalues = probe(source, False)
(HERE / 'debug-names-jit.luac').write_bytes(dump)
stripped, _, _, _ = probe(source, True)
(HERE / 'debug-names-jit-stripped.luac').write_bytes(stripped)
oracle = {
    'probes': [{'line': row[b'line'], 'marker': row[b'marker'].decode(),
                'names': strings(row[b'names'])} for _, row in rows.items()],
    'upvalues': strings(upvalues),
    'child_upvalues': strings(child_upvalues),
}
assert len(oracle['probes']) == 7
assert oracle['upvalues'] == ['seed']
assert oracle['child_upvalues'] == ['total', 'seed']
(HERE / 'debug-names-jit-native.json').write_text(json.dumps(oracle, indent=2) + '\n')
