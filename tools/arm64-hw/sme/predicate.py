"""Verify the complete streaming Z and predicate files, X14, NZCV and FPSR."""
import argparse
import json
from pathlib import Path
import re
import struct
import subprocess

import check
import group

CASES = ((11,"all"), (29,"empty"), (37,"first"), (73,"last"),
         (41,"alternating"), (97,"boundaries"), (101,"random"))


def forms():
    text = Path(__file__).with_name("predicate.def").read_text()
    for fields in re.findall(r"^FORM\(([^)]+)\)", text, re.M):
        id_, name, word, kind, *args = (s.strip() for s in fields.split(","))
        yield int(id_), name, int(word, 16), (kind, *(int(a) if a.isdigit() else a for a in args))


def frame(n, seed, mode):
    za, a, b, pa, pb = check.frame(n, seed, "random")
    za, a, b = bytearray(za), bytearray(a), bytearray(b)
    m = (1<<n)-1
    bounds = sum(1<<p for p in (0,7,8,15,16,31,32,47,48,55,56,63) if p<n)
    p0, p1, p2, x, y = {
        "all": (m, m//3, 0, 0, n//3),
        "empty": (0, m, m, 0, 0),
        "first": (1, 1, 0, -1, 5),
        "last": (255<<(n-8), m, 1<<(n-8), (1<<63)-2, (1<<63)-1),
        "alternating": (m//3, (m//5*3), 1, 0xfffffffe, 2),
        "boundaries": (bounds, bounds ^ m, 1<<8, (1<<64)-4, (1<<64)-1),
        "random": (int.from_bytes(pa,"little"),int.from_bytes(pb,"little"),
                   int.from_bytes(za[:n//8],"little"),9,14),
    }[mode]
    za[2*(n//8):3*(n//8)] = p2.to_bytes(n//8,"little")
    a[:8] = (x % (1<<64)).to_bytes(8,"little")
    b[:8] = (y % (1<<64)).to_bytes(8,"little")
    return bytes(za), bytes(a), bytes(b), p0.to_bytes(n//8,"little"), p1.to_bytes(n//8,"little")


def pred_test(mask, result, c, n):
    active = [p for p in range(0,n,c) if mask & (1<<p)]
    negative = bool(active and result & (1<<active[0]))
    zero = not any(result & (1<<p) for p in active)
    carry = not (active and result & (1<<active[-1]))
    return (negative<<31) | (zero<<30) | (carry<<29)


def as_signed(x, bits):
    return x-(1<<bits) if x & (1<<(bits-1)) else x


def lanes(data, c, signed=False):
    return [int.from_bytes(data[i:i+c], "little", signed=signed) for i in range(0,len(data),c)]


def place(data, lane, c, value):
    data[lane*c:(lane+1)*c] = (value % (1<<(8*c))).to_bytes(c,"little")


def calculate_predicate(n, op, args, p, z, x, y, flags):
    all_bits = (1<<n)-1
    c = args[0]//8 if args else 1
    a, b, d = p[1], p[3], p[2]
    mask = p[0]
    active = [i for i in range(0,n,c) if mask & (1<<i)]
    logic = {"and":a&b, "ands":a&b, "bic":a&~b, "predicate_eor":a^b, "orrs":a|b,
             "nand":~(a&b), "nors":~(a|b), "orn":a|~b}
    if op in logic:
        p[2] = mask & logic[op]
        if op in ("ands", "orrs", "nors"):
            flags = pred_test(mask,p[2],1,n)
    elif op == "ptest":
        flags = pred_test(mask,a,1,n)
    elif op in ("pfirst","pnext"):
        if op == "pfirst":
            p[2] = d | (1<<active[0] if active else 0)
        else:
            previous = max((i for i in range(0,n,c) if d & (1<<i)), default=-1)
            after = next((i for i in active if i>previous), None)
            p[2] = 0 if after is None else 1<<after
        flags = pred_test(mask,p[2],c,n)
    elif op in ("brka","brkas","brkb","brkbs"):
        first = next((i for i in active if a & (1<<i)), n)
        stop = first + int(op.startswith("brka"))
        p[2] = mask & ((1<<stop)-1)
        if op.endswith("s"):
            flags = pred_test(mask,p[2],1,n)
    elif op == "brkns":
        p[2] = d if active and a & (1<<active[-1]) else 0
        flags = pred_test(all_bits,p[2],1,n)
    elif op in ("punpklo","punpkhi"):
        start = n//2 if op == "punpkhi" else 0
        p[2] = sum(((a>>(start+i)) & 1)<<(2*i) for i in range(n//2))
    elif op in ("cntp","incp"):
        if op == "cntp":
            x = sum(bool(a & (1<<i)) for i in active)
        else:
            x = (x + sum(bool(a & (1<<i)) for i in range(0,n,c))) % (1<<64)
    elif op == "ptrue":
        count = n//c
        if args[1] == "vl7":
            count = 7 if count>=7 else 0
        else:
            count -= count%3
        p[2] = sum(1<<(i*c) for i in range(count))
    elif op.startswith("while"):
        rbits = args[1]
        signed = op in ("whilelt","whilele")
        convert = (lambda v: as_signed(v, rbits)) if signed else (lambda v: v)
        bound = 1<<rbits
        limit = convert(y%bound)
        p[2] = 0
        for i in range(n//c):
            v = convert((x+i)%bound)
            if v > limit or v == limit and op in ("whilelo","whilelt"):
                break
            p[2] |= 1<<(i*c)
        flags = pred_test(all_bits,p[2],c,n)
    elif op in ("cmpeq","cmpgt","cmphi"):
        zl, zr = lanes(z[2],c,op=="cmpgt"), lanes(z[3],c,op=="cmpgt")
        p[2] = 0
        for i in active:
            l, r = zl[i//c], zr[i//c]
            if (l==r if op=="cmpeq" else l>r):
                p[2] |= 1<<i
        flags = pred_test(mask,p[2],c,n)
    else:
        raise ValueError(f"unknown predicate operation {op}")
    return x,flags


def calculate_vector(n, op, args, p, z, x):
    bits = args[0]
    c = bits//8
    active = [bool(p[0] & (1<<pos)) for pos in range(0,n,c)]
    if op in ("lasta","lastb","clasta","clastb"):
        last = max((i for i,yes in enumerate(active) if yes),default=-1)
        if last == -1 and op.startswith("clast"):
            return x
        index = (last+int(op.endswith("a"))) % (n//c)
        scalar = args[1]=="scalar"
        source = z[2] if scalar else z[3]
        element = source[index*c:(index+1)*c]
        if scalar:
            x = int.from_bytes(element,"little")
        else:
            z[2][:] = element*(n//c)
    elif op in ("sel","cpy","add","sub","eor","smax","umin"):
        left, right, dest = lanes(z[2],c),lanes(z[3],c),lanes(z[4],c)
        for i,yes in enumerate(active):
            if op=="sel":
                value = left[i] if yes else right[i]
            elif op=="cpy":
                value = -7 if yes else (dest[i] if args[1]=="m" else 0)
            elif not yes:
                continue
            elif op=="add":
                value = dest[i]+right[i]
            elif op=="sub":
                value = dest[i]-right[i]
            elif op=="eor":
                value = dest[i]^right[i]
            elif op=="smax":
                value = max(as_signed(dest[i],bits),as_signed(right[i],bits))
            else:
                value = min(dest[i],right[i])
            place(z[4],i,c,value)
    elif op in ("saddlb","saddlt","usublb","usublt","saddwb","saddwt"):
        top = int(op.endswith("t"))
        wide = "w" in op
        signed = op.startswith("s")
        left = lanes(z[2],c if wide else c//2,signed)
        right = lanes(z[3],c//2,signed)
        for i in range(n//c):
            j = 2*i+top
            place(z[4],i,c,left[i if wide else j]+(-right[j] if op.startswith("usub") else right[j]))
    elif op in ("sqxtnb","sqxtnt","uqxtnb","uqxtnt","sqxtunb","sqxtunt","rshrnb","rshrnt"):
        top = int(op.endswith("t"))
        for i,v in enumerate(lanes(z[2],c*2,op.startswith("s"))):
            if op.startswith("rshr"):
                result = (v+4)>>3
            else:
                low = -(1<<(bits-1)) if op.startswith("sqxtn") else 0
                high = (1<<(bits-1))-1 if low<0 else (1<<bits)-1
                result = max(low,min(high,v))
            place(z[4],2*i+top,c,result)
            if not top:
                place(z[4],2*i+1,c,0)
    else:
        raise ValueError(f"unknown vector operation {op}")
    return x


def expected(n, config, parts):
    op,*args = config
    za,a,b,pa,pb = parts
    rows = [bytearray(za[i*n:(i+1)*n]) for i in range(16)]
    z = [*rows[:2],bytearray(a),bytearray(b),*rows[2:6],*(rows[i%16][:] for i in range(8,32))]
    p = [int.from_bytes(t,"little") for t in (pa,pb)]
    p.extend(int.from_bytes(za[i*(n//8):(i+1)*(n//8)],"little") for i in range(2,16))
    x,y = int.from_bytes(a[:8],"little"),int.from_bytes(b[:8],"little")
    flags = int.from_bytes(a[8:12],"little") & 0xf0000000
    pred_ops = ("and","ands","bic","predicate_eor","orrs","nand","nors","orn","pfirst","pnext","ptest",
                "brka","brkas","brkb","brkbs","brkns","punpklo","punpkhi","cntp","incp","ptrue",
                "whilelo","whilelt","whilele","whilels","cmpeq","cmpgt","cmphi")
    if op in pred_ops:
        x,flags = calculate_predicate(n,op,args,p,z,x,y,flags)
    else:
        x = calculate_vector(n,op,args,p,z,x)
    return za+b"".join(z)+b"".join(v.to_bytes(n//8,"little") for v in p)+struct.pack("<3Q",x,flags,0)


def checked(native_call, model):
    return check.checked_state(native_call, model, forms, expected, "pred", CASES, frame)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--native",type=Path)
    source.add_argument("--capture",type=Path)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--report",type=Path,required=True)
    args = parser.parse_args()

    def native_call(extra, data):
        return subprocess.run([str(args.native.resolve()), *extra], input=data, capture_output=True,
                              check=True, timeout=30).stdout

    report = checked(group.replay_capture(args.capture,"pred") if args.capture else native_call, args.model)
    args.report.write_text(json.dumps(report,indent=2)+"\n")
    raise SystemExit(int(any(not row.get("pass") for rows in report["forms"].values() for row in rows)))
