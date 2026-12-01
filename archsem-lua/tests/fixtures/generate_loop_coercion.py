"""Native first-iteration numeric-for oracle using Lupa 2.6's five backends.
Windows x64 CPython 3.11 wheel. Ordinary Rust tests need no Lua installation.
"""
from pathlib import Path
import importlib
import itertools
import struct
import lupa
assert lupa.__version__ == "2.6"
code = b'''function(a,b,c)
    local ok,entered,value,kind=pcall(function()
        for i=a,b,c do return true,i,(math.type and math.type(i) or "float") end
        return false
    end)
    if not ok then return "error",entered end
    if not entered then return "skip" end
    return kind,value,(value == 0 and 1/value < 0)
end'''
def string(s): return "s:" + s.hex()
base = [string(b"1"),string(b"4"),string(b"0"),string(b"bad"),"i:1","i:-1","i:0","f:3ff4000000000000","false","nil"]
extra = [string(b"4.5"), string(b"-4.5"),string(b"1e9999"),string(b"-1e9999"),string(b"1e-9999"),
         string(b"0x1p-1074"),string(b"0xffffffffffffffff"),string(b"9223372036854775807"),
         string(b"9223372036854775808"),string(b"12\0tail"),string(b"0b11"),string(b"nan"),"table",
         "f:8000000000000000","f:7ff8000000000000","f:7ff0000000000000","f:fff0000000000000",
         "i:-9223372036854775808","i:9223372036854775807"]
cases = list(itertools.product(base, repeat=3))
for item in extra:
    for position in range(3):
        args=["i:1","i:4","i:1"]
        args[position]=item
        cases.append(tuple(args))
rows=["# Lupa 2.6 Windows x64 CPython 3.11; dialect, init, limit, step, first-body-result"]
for dialect in ["lua51","lua52","lua53","lua54","luajit21"]:
    backend=importlib.import_module("lupa."+dialect)
    lua=backend.LuaRuntime(encoding=None,unpack_returned_tuples=True)
    if dialect.startswith("luajit"): lua.execute(b"jit.off()")
    run=lua.eval(code)
    native_bits = lua.eval(b"function(n) local ffi=require('ffi'); return ffi.string(ffi.new('double[1]',n),8) end") if dialect.startswith("luajit") else None
    def decode(token):
        if token.startswith("s:"):return bytes.fromhex(token[2:])
        if token.startswith("i:"):return int(token[2:])
        if token.startswith("f:"):return struct.unpack(">d",bytes.fromhex(token[2:]))[0]
        if token=="false":return False
        if token=="nil":return None
        if token=="table":return lua.table()
        raise AssertionError(token)
    for args in cases:
        values=[decode(t) for t in args]
        # lua_pushnumber canonicalizes NaNs in LuaJIT. Record the actual
        # numeric input bits, rather than the pre-bridge Python NaN bits.
        recorded=list(args)
        if native_bits is not None:
            for index, token in enumerate(args):
                if token.startswith("f:"):
                    bits=int.from_bytes(native_bits(values[index]),"little")
                    recorded[index]=f"f:{bits:016x}"
        out=run(*values)
        if out==b"skip":result="skip"
        elif out[0]==b"error":
            msg=out[1]
            if b"step is zero" in msg:result="error:zero"
            elif b"initial" in msg:result="error:initial"
            elif b"limit" in msg:result="error:limit"
            elif b"step" in msg:result="error:step"
            else:raise AssertionError(msg)
        elif out[0]==b"integer":result=f"i:{out[1]&((1<<64)-1):016x}"
        else:
            assert out[0]==b"float",out
            # Lupa's Lua 5.1/JIT bridge may return an integral double as
            # a Python int. Export the zero sign separately inside Lua.
            bits=int.from_bytes(struct.pack(">d",out[1]),"big")
            if out[1] == 0 and out[2]: bits |= 1 << 63
            result=f"f:{bits:016x}"
        rows.append("\t".join((dialect,*recorded,result)))
Path(__file__).with_name("loop-coercion.tsv").write_text("\n".join(rows)+"\n",encoding="ascii")
print(f"{len(rows)-1} native cases")
