"""Independent FRECPE/FRSQRTE oracle: exact rationals and integer square root.

No archsem implementation is imported. Quantize real input intervals, then pack
the exactly representable architectural estimate with the shared IEEE oracle.
"""
from fractions import Fraction
from math import isqrt
from pathlib import Path
from generate_arm64_reciprocal import value, rounded

def estimate(raw, width, sqrt, ctrl, rpres):
    f, e, bias = (23, 8, 127) if width == 32 else (52, 11, 1023)
    sign = raw & (1 << (width - 1))
    mag = raw ^ sign
    inf = ((1 << e) - 1) << f
    ah, dn = bool(ctrl & 2), bool(ctrl & (1 << 25))
    default = inf | (1 << (f - 1)) | (1 << (width - 1) if ah else 0)
    if mag > inf:
        return default if dn else raw | (1 << (f - 1))
    if mag < 1 << f and (ah or ctrl & ((1 << 24) | 1)):
        mag = 0
    if not mag:
        return sign | inf
    if sqrt and sign:
        return default
    if mag == inf:
        return 0 if sqrt else sign
    x = abs(value(mag, width))
    if not sqrt:
        if x < Fraction(2) ** (-bias - 1):
            mode = 0 if ah else (ctrl >> 22) & 3
            infinity = mode == 0 or mode == 1 and not sign or mode == 2 and bool(sign)
            return sign | (inf if infinity else inf - 1)
        if (ah or ctrl & (1 << 24)) and x >= Fraction(2) ** (bias - 1):
            return sign
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    if x < Fraction(2) ** exponent:
        exponent -= 1
    p = 12 if width == 32 and ah and rpres else 8
    scale = 4096 if p == 12 else 512
    q = (exponent + 1 if exponent & 1 else exponent + 2) if sqrt else exponent + 1
    scaled = x / Fraction(2) ** q * scale
    a = scaled.numerator // scaled.denominator
    if sqrt:
        transformed = 2 * a + 1 if a < scale // 2 else 2 * ((a & ~1) + 1)
        b = isqrt(((1 << (39 if p == 12 else 28)) - 1) // transformed)
        r = (b + 1) // 2
        result = Fraction(r, 1 << p) * Fraction(2) ** (-q // 2)
    else:
        midpoint = Fraction(2 * a + 1, 2 * scale)
        scaled_result = (1 / midpoint) * (1 << p) + Fraction(1, 2)
        r = scaled_result.numerator // scaled_result.denominator
        result = Fraction(r, 1 << p) * Fraction(2) ** -q
    return rounded(-result if sign else result, width, 0)

def generate():
    cases = set()
    for width in (32, 64):
        f, e, bias = (23, 8, 127) if width == 32 else (52, 11, 1023)
        sign, inf = 1 << (width - 1), ((1 << e) - 1) << f
        for sqrt in (False, True):
            # Every finite stored exponent, both ends of its fraction interval.
            for exp in range(1, (1 << e) - 1):
                for frac in (0, (1 << f) - 1):
                    raw = exp << f | frac | (sign if exp & 1 else 0)
                    cases.add((width, sqrt, raw, 0, False))
            # Exhaust both baseline and increased-precision quantization tables.
            for ah, rp in ((False, False), (True, False), (True, True)):
                p = 12 if width == 32 and ah and rp else 8
                for stored in ((bias, bias + 1) if sqrt else (bias,)):
                    bucket_bits = p - 1 if p == 12 else 8
                    for bucket in range(1 << bucket_bits):
                        raw = stored << f | bucket << (f - bucket_bits)
                        cases.add((width, sqrt, raw, 2 if ah else 0, rp))
            samples = [0, 1, (1 << (f - 2)) - 1, 1 << (f - 2),
                       (1 << (f - 2)) + 1, (1 << (f - 1)) - 1,
                       1 << (f - 1), (1 << f) - 1, 1 << f,
                       (bias - 1) << f, bias << f, (bias + 1) << f,
                       ((1 << e) - 3) << f, (((1 << e) - 3) << f) - 1,
                       inf - 1, inf, inf | 7, inf | (1 << (f - 1)) | 19]
            for bits in range(16):
                ah, dn, fz, fiz = [(bits >> i) & 1 for i in range(4)]
                ctrl = ah << 1 | dn << 25 | fz << 24 | fiz
                for mode in range(4):
                    for raw in samples:
                        for s in (0, sign):
                            for rp in (False, True):
                                cases.add((width, sqrt, raw | s, ctrl | mode << 22, rp))
    out = ['// Generated with Fraction and math.isqrt; no archsem runtime.',
           'pub const CASES: &[(u16, bool, u64, u32, bool, u64)] = &[']
    for width, sqrt, raw, ctrl, rp in sorted(cases):
        expected = estimate(raw, width, sqrt, ctrl, rp)
        out.append(f'    ({width}, {str(sqrt).lower()}, 0x{raw:016x}, 0x{ctrl:08x}, {str(rp).lower()}, 0x{expected:016x}),')
    out.append('];')
    # Negative roots exercise invalid-operation results. Also cover every odd
    # stored exponent numerically, rather than only testing its negative sign.
    out.append('pub const ROOT_POSITIVE_ODD_EXPONENTS: &[(u16, u64, u64)] = &[')
    for width in (32, 64):
        f, e = (23, 8) if width == 32 else (52, 11)
        for exp in range(1, (1 << e) - 1, 2):
            for frac in (0, (1 << f) - 1):
                raw = exp << f | frac
                expected = estimate(raw, width, True, 0, False)
                out.append(f'    ({width}, 0x{raw:016x}, 0x{expected:016x}),')
    out.append('];')
    return '\n'.join(out) + '\n'

if __name__ == '__main__':
    Path(__file__).with_name('arm64_estimate_cases.rs').write_text(generate())
