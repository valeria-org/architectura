"""Independent CPython %.14g oracle over every finite binary64 exponent."""
import math
from pathlib import Path
import struct

cases = {0, 1, (1 << 63), 0x7FEFFFFFFFFFFFFF}
for exponent in range(2047):
    mantissa = (exponent * 0x9E3779B97F4A7C15 + 0x123456789ABCD) & ((1 << 52) - 1)
    bits = (exponent << 52) | mantissa
    cases.update([bits, bits | (1 << 63)])
for n in [1e-5, 1e-4, 1e13, 1e14, 9.99999999999995, 100.0, 1.25]:
    bits = struct.unpack('<Q', struct.pack('<d', n))[0]
    for delta in range(-2, 3):
        cases.update([bits + delta, (bits + delta) | (1 << 63)])
rows = ['# binary64 bits\tCPython format(value, ".14g"); nearest/even, C locale']
for bits in sorted(cases):
    value = struct.unpack('<d', struct.pack('<Q', bits))[0]
    assert math.isfinite(value)
    rows.append(f'{bits:016x}\t{value:.14g}')
Path(__file__).with_name('concat-g14.tsv').write_text('\n'.join(rows) + '\n', encoding='ascii')
print(f'{len(cases)} independent cases')
