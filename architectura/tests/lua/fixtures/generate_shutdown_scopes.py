"""Compile fixture with Lupa 2.6; observe real lua_close with a Lua 5.4.8 C build.

Pass the native harness executable, compiled from shutdown-scopes54-native.c
and official Lua 5.4.8 sources (excluding lua.c and luac.c), as argv[1].
"""
from pathlib import Path
import json
import subprocess
import sys
from lupa.lua54 import LuaRuntime

HERE = Path(__file__).resolve().parent
CASES = ['normal', 'callable', 'replace', 'nested', 'nil_B', 'false_B',
         'error_B', 'both', 'new', 'new_collect', 'new_on_A', 'gc', 'gc_error']
lua = LuaRuntime(encoding=None)
source = HERE / 'shutdown-scopes54.lua'
dump = lua.eval(b"function(s) return string.dump(assert(load(s,'@shutdown-scopes54.lua'))) end")(source.read_bytes())
(HERE / 'shutdown-scopes54.luac').write_bytes(dump)
oracle = {}
for case in CASES:
    result = subprocess.run([sys.argv[1], str(source), case], capture_output=True,
                            check=True, timeout=8)
    lines = result.stdout.decode().splitlines()
    assert lines[-1] == '__CLOSED__'
    assert all(v.startswith('__EVENT__') for v in lines[:-1])
    oracle[case] = {'events': [v.removeprefix('__EVENT__') for v in lines[:-1]],
                    'warnings': [v.removeprefix('Lua warning: ') for v in result.stderr.decode().splitlines()]}
(HERE / 'shutdown-scopes54-native.json').write_text(json.dumps(oracle, indent=2) + '\n')
