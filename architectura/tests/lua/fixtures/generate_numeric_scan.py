"""CPython binary64 repr/hex oracle: all finite exponent fields and edge cases."""
import struct
import math
from pathlib import Path
patterns = {0, 1, (1 << 52) - 1, 1 << 52, (1 << 63), (1 << 63) | 1}
for exponent in range(2047):
    for sign in range(2):
        fraction = (0, 1, (1 << 51), (1 << 52) - 1)[exponent % 4]
        patterns.add((sign << 63) | (exponent << 52) | fraction)
rows = ["# bits\tCPython repr\tCPython float.hex"]
for bits in sorted(patterns):
    number = struct.unpack(">d", bits.to_bytes(8, "big"))[0]
    rows.append(f"{bits:016x}\t{number!r}\t{number.hex()}")
# Long mantissas exercise guard/sticky rounding, including subnormal results.
state = 0x123456789abcdef
for i in range(1024):
    digits = ""
    for _ in range(40):
        state = (state * 6364136223846793005 + 1) & ((1 << 64) - 1)
        digits += "0123456789abcdef"[state >> 60]
    text = ("-" if i % 2 else "") + "0x" + digits[:1] + "." + digits[1:] + "p" + str((i * 73 % 2220) - 1100)
    try:
        number = float.fromhex(text)
    except OverflowError:
        continue
    assert math.isfinite(number)
    bits = int.from_bytes(struct.pack(">d", number), "big")
    rows.append(f"{bits:016x}\t{number!r}\t{text}")
Path(__file__).with_name("numeric-scan.tsv").write_text("\n".join(rows) + "\n", encoding="ascii")
