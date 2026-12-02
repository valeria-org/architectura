"""Native Lua 5.4 exponent-two oracle: Lupa 2.6, Windows x64, CPython 3.11.
Ordinary Rust tests consume the saved fixture and do not require Lupa.
"""
from pathlib import Path
import random
import struct
import lupa
from lupa import lua54
assert lupa.__version__ == "2.6"
rng = random.Random(0x504f573254)
patterns = [0,1 << 63,1,(1 << 63)|1,0x000fffffffffffff,0x800fffffffffffff,
            0x7fefffffffffffff,0xffefffffffffffff,0x7ff0000000000000,
            0xfff0000000000000,0x7ff8000000000001,0xfff8000000000001,
            0x7ff0000000000001,0xfff0000000000001]
for exponent in range(2047):
    value=(exponent << 52)|rng.getrandbits(52)
    patterns.extend([value,value|(1 << 63)])
patterns=list(dict.fromkeys(patterns))
inputs=[f"f:{value:016x}" for value in patterns]
inputs += [f"i:{value}" for value in [-(1 << 63),-(1 << 53)-1,-7,-1,0,1,7,(1 << 53)+1,(1 << 63)-1]]
lua=lua54.LuaRuntime(encoding=None,unpack_returned_tuples=True)
run=lua.eval(b'''function(a,b)
    local r=a^b
    assert(math.type(r)=='float')
    return string.pack('>d',a),string.pack('>d',r)
end''')
rows=["# Lupa 2.6 Windows x64 CPython 3.11; left token, exponent token, result IEEE bits"]
for value in inputs:
    a=int(value[2:]) if value.startswith("i:") else struct.unpack(">d",bytes.fromhex(value[2:]))[0]
    for exponent in ["i:2","f:4000000000000000"]:
        aa,result=run(a,2 if exponent.startswith("i:") else 2.0)
        actual=value if value.startswith("i:") else "f:"+aa.hex()
        rows.append("\t".join([actual,exponent,result.hex()]))
path=Path(__file__).with_name("power-square54.tsv")
path.write_text("\n".join(rows)+"\n",encoding="ascii")
print(f"{len(rows)-1} native square cases -> {path}")
