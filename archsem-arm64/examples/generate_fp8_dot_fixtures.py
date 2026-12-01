"""Independent exact-rational FP8 dot oracle; regenerate tests/fixtures/fp8_dot.csv.
Rounding selects the nearest adjacent IEEE encoding using a monotone search,
independently of the Rust helper's fixed-magnitude arithmetic.
"""
from fractions import Fraction as F
from random import Random
from pathlib import Path

def pow2(n):
    return F(2**n) if n >= 0 else F(1, 2**-n)

def value(raw, eb, fb):
    sign = -1 if raw >> (eb+fb) else 1
    ex = (raw >> fb) & ((1<<eb)-1)
    fr = raw & ((1<<fb)-1)
    return sign * (fr if ex == 0 else fr+(1<<fb)) * pow2(max(ex,1)-((1<<(eb-1))-1)-fb)

def finite_fp8(raw, fmt):
    return raw & 0x7c != 0x7c if fmt == 0 else raw & 0x7f != 0x7f

def rounded(x, bits, sat):
    eb,fb = (5,10) if bits == 16 else (8,23)
    sign = (1<<(bits-1)) if x < 0 else 0
    x=abs(x); inf=((1<<eb)-1)<<fb; mx=inf-1
    maxval=value(mx,eb,fb)
    if x >= maxval + pow2(((1<<(eb-1))-1)-fb-1):
        return sign | (mx if sat else inf)
    if x >= maxval: return sign | mx
    lo,hi=0,mx
    while lo+1 < hi:
        mid=(lo+hi)//2
        if value(mid,eb,fb) <= x: lo=mid
        else: hi=mid
    dl=x-value(lo,eb,fb); dh=value(hi,eb,fb)-x
    return sign | (lo if dl<dh or dl==dh and lo%2==0 else hi)

def main():
    r=Random(470013); rows=[]
    for bits in (16,32):
        eb,fb=(5,10) if bits==16 else (8,23)
        for e in ((1,2,4) if bits==16 else (1,2,4,8)):
            for _ in range(128):
                fa,fb8=r.randrange(2),r.randrange(2)
                scale=r.randrange(16 if bits==16 else 128); sat=r.randrange(2)
                acc=r.randrange(1<<bits)
                while (acc >> fb)&((1<<eb)-1)==(1<<eb)-1: acc=r.randrange(1<<bits)
                a=b=0; total=value(acc,eb,fb)
                for i in range(e):
                    x,y=r.randrange(256),r.randrange(256)
                    while not finite_fp8(x,fa): x=r.randrange(256)
                    while not finite_fp8(y,fb8): y=r.randrange(256)
                    a |= x<<(8*i); b |= y<<(8*i)
                    total += value(x,5 if fa==0 else 4,2 if fa==0 else 3)*value(y,5 if fb8==0 else 4,2 if fb8==0 else 3)*pow2(-scale)
                fpmr=fa|(fb8<<3)|(sat<<14)|(scale<<16)
                rows.append(f"{bits},{e},00000000,{fpmr:016x},{acc:08x},{a:016x},{b:016x},{rounded(total,bits,sat):08x}")
    output=Path(__file__).parent.parent/'tests'/'fixtures'/'fp8_dot.csv'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text('# Exact Fraction oracle, seed 470013; finite inputs, seven legal shapes.\n'+'\n'.join(rows)+'\n')
if __name__=='__main__': main()
