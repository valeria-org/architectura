"""Independent reciprocal FPSR/stage fixtures from IEEE classification.

Real-valued thresholds use Fraction, independently of the native exponent
comparisons. Values are not computed by the implementation under test.
"""
from pathlib import Path
from fractions import Fraction
from generate_arm64_reciprocal import value

def stages(raw, width, kind, control):
    if control & 2:
        return 0
    f, e, bias = (23,8,127) if width == 32 else (52,11,1023)
    sign = bool(raw >> (width - 1))
    magnitude = raw & ((1 << (width - 1)) - 1)
    inf = ((1 << e) - 1) << f
    subnormal = 0 < magnitude < 1 << f
    fz, fiz = bool(control & (1 << 24)), bool(control & 1)
    input_denormal = 0x80 if subnormal and fz else 0
    flush = subnormal and (fz or fiz)
    primary, inexact, unconditional = 0, 0, 0
    if magnitude > inf:
        primary = 0 if raw & (1 << (f - 1)) else 1
    elif kind == 0:  # FRECPX: no zero/overflow/underflow estimate exceptions.
        pass
    elif not magnitude or flush:
        primary = 2
    elif kind == 2 and sign:
        primary = 1
    elif magnitude == inf:
        pass
    elif kind == 1:
        x = abs(value(raw, width))
        if x < Fraction(2) ** (-bias - 1):
            primary, inexact = 4, 0x10
        elif fz and x >= Fraction(2) ** (bias - 1):
            unconditional = 8
    return input_denormal | primary << 8 | inexact << 16 | unconditional << 24

def generate():
    cases = set()
    for width in (32,64):
        f,e,bias = (23,8,127) if width == 32 else (52,11,1023)
        sign, inf = 1 << (width-1), ((1 << e)-1) << f
        samples = [0,1,(1 << (f-2))-1,1 << (f-2),(1 << (f-2))+1,
                   (1 << (f-1))-1,1 << (f-1),(1 << f)-1,1 << f,
                   bias << f,(bias << f)+12345,((1 << e)-3) << f,
                   (((1 << e)-3) << f)-1,inf-1,inf,inf|7,
                   inf|(1 << (f-1)),inf|(1 << (f-1))|19]
        for kind in range(3):
            for bits in range(16):
                ah,dn,fz,fiz = [(bits >> i)&1 for i in range(4)]
                base = ah << 1 | dn << 25 | fz << 24 | fiz
                for rounding in range(4):
                    ctrl = base | rounding << 22
                    for raw in samples:
                        for s in (0,sign):
                            cases.add((width,kind,raw|s,ctrl))
    out=['// Generated using independent IEEE classification and Fraction thresholds.',
         '// kind: 0 FRECPX, 1 FRECPE, 2 FRSQRTE. Four ordered bytes per scalar lane.',
         'pub const STATUS_CASES: &[(u16,u8,u64,u32,u32)] = &[']
    for width,kind,raw,ctrl in sorted(cases):
        out.append(f'    ({width}, {kind}, 0x{raw:016x}, 0x{ctrl:08x}, 0x{stages(raw,width,kind,ctrl):08x}),')
    out.append('];')
    return '\n'.join(out)+'\n'

if __name__ == '__main__':
    Path(__file__).with_name('arm64_fp_status_cases.rs').write_text(generate())
