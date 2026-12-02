"""Independent Fraction oracle for default-control ARM FP value/status tests.

No host floating-point operations are used. Regenerate with Python 3; this is
fixture generation, not a test invocation.
"""
from fractions import Fraction
from pathlib import Path
import random


def pow2(n):
    return Fraction(1 << n) if n >= 0 else Fraction(1, 1 << -n)


def value(raw, bits, eb, fb):
    exp = (raw >> fb) & ((1 << eb) - 1)
    mant = raw & ((1 << fb) - 1)
    bias = (1 << (eb - 1)) - 1
    if exp:
        mant |= 1 << fb
    v = mant * pow2((exp if exp else 1) - bias - fb)
    return -v if raw >> (bits - 1) else v


def rounded(v, bits, eb, fb, mode):
    sign = v < 0
    signbit = int(sign) << (bits - 1)
    if v == 0:
        return int(mode == 2) << (bits - 1), 0
    v = abs(v)
    bias = (1 << (eb - 1)) - 1
    exponent = v.numerator.bit_length() - v.denominator.bit_length()
    if v < pow2(exponent):
        exponent -= 1
    minimum = 1 - bias
    quantum = max(exponent, minimum) - fb
    scaled = v / pow2(quantum)
    mant, rem = divmod(scaled.numerator, scaled.denominator)
    inexact = rem != 0
    up = (mode == 0 and (2 * rem > scaled.denominator or
                         2 * rem == scaled.denominator and mant & 1))
    up |= mode == 1 and inexact and not sign
    up |= mode == 2 and inexact and sign
    mant += int(bool(up))
    raw = mant + ((max(exponent, minimum) + bias - 1) << fb)
    status = 16 if inexact else 0
    if exponent < minimum and inexact:
        status |= 8
    infinity = ((1 << eb) - 1) << fb
    if raw >= infinity or exponent > bias:
        use_inf = mode == 0 or mode == 1 and not sign or mode == 2 and sign
        return signbit | (infinity if use_inf else infinity - 1), status | 20
    return signbit | raw, status


rng = random.Random(47)
rows = ["# bits,operation,round,a,b,acc,result,ARM_status"]
for bits, eb, fb in [(16, 5, 10), (32, 8, 23), (64, 11, 52)]:
    bias = (1 << (eb - 1)) - 1
    one = bias << fb
    maxfinite = (((1 << eb) - 1) << fb) - 1
    pairs = [(one, one + 1), (one + 1, one - 2), (1, one + 1),
             (maxfinite, one + 1), (1 << fb, one + 1),
             (one | (1 << (bits - 1)), one), (maxfinite, 1)]
    for _ in range(17):
        def sample():
            raw = rng.getrandbits(bits)
            raw &= ~(((1 << eb) - 1) << fb)
            raw |= rng.randrange(1, (1 << eb) - 1) << fb
            return raw
        pairs.append((sample(), sample()))
    for a, b in pairs:
        acc = one | (1 << (bits - 1))
        x, y, z = [value(v, bits, eb, fb) for v in (a, b, acc)]
        for mode in range(4):
            for op, exact in [("add", x + y), ("sub", x - y),
                              ("mul", x * y), ("div", x / y),
                              ("fma", x * y + z)]:
                out, status = rounded(exact, bits, eb, fb, mode)
                rows.append(f"{bits},{op},{mode},{a:x},{b:x},{acc:x},{out:x},{status:x}")
Path(__file__).with_name("ieee_values.csv").write_text("\n".join(rows) + "\n")
