"""Native Lua 5.3/5.4 modulo oracle (Lupa 2.6 Windows x64 / CPython 3.11).
Run with Lupa on sys.path; ordinary Rust tests consume only the saved fixture.
"""
from pathlib import Path
import importlib
import random
import struct
import lupa
assert lupa.__version__ == "2.6"
rng = random.Random(0x5354_4D4F44)
patterns = [0, 1 << 63, 1, (1 << 63) | 1, 0x000fffffffffffff,
            0x0010000000000000, 0x3ff0000000000000, 0xbff0000000000000,
            0x4000000000000000, 0xc000000000000000, 0x400c000000000000,
            0xc00c000000000000, 0x7fefffffffffffff, 0xffefffffffffffff,
            0x7ff0000000000000, 0xfff0000000000000, 0x7ff8000000000001,
            0xfff8000000000001, 0x7ff0000000000001, 0xfff0000000000001]
patterns += [int.from_bytes(struct.pack(">d", n), "big") for n in [1e-200, -1e-200, 1e200, -1e200]]
def f(n): return f"f:{n:016x}"
cases = [(f(a), f(b)) for a in patterns for b in patterns]
for exponent in range(2047):
    a = (exponent << 52) | rng.getrandbits(52)
    b = (((exponent * 613 + 19) % 2047) << 52) | rng.getrandbits(52)
    cases.extend([(f(a), f(b | (1 << 63))), (f(a | (1 << 63)), f(b))])
cases += [(f(rng.getrandbits(64)), f(rng.getrandbits(64))) for _ in range(512)]
for integer in [-(1 << 63), -(1 << 53)-1, -7, -1, 0, 1, 7, (1 << 53)+1, (1 << 63)-1]:
    for number in patterns:
        cases.extend([(f"i:{integer}", f(number)), (f(number), f"i:{integer}")])
cases = list(dict.fromkeys(cases))
rows = ["# Lupa 2.6 Windows x64 CPython 3.11; dialect, left, right, result IEEE bits"]
for dialect in ["lua53", "lua54"]:
    backend = importlib.import_module("lupa." + dialect)
    lua = backend.LuaRuntime(encoding=None, unpack_returned_tuples=True)
    run = lua.eval(b'''function(a,b)
        local r=a%b
        assert(math.type(r)=='float')
        return string.pack('>d',a),string.pack('>d',b),string.pack('>d',r)
    end''')
    for left,right in cases:
        def decode(token):
            return int(token[2:]) if token.startswith("i:") else struct.unpack(">d",bytes.fromhex(token[2:]))[0]
        a,b,r = run(decode(left),decode(right))
        # Record actual input payloads after lua_pushnumber (NaN policies may differ).
        if left.startswith("f:"): left="f:"+a.hex()
        if right.startswith("f:"): right="f:"+b.hex()
        rows.append("\t".join([dialect,left,right,r.hex()]))
path = Path(__file__).with_name("modulo-native.tsv")
path.write_text("\n".join(rows)+"\n", encoding="ascii")
print(f"{len(rows)-1} native modulo cases -> {path}")
