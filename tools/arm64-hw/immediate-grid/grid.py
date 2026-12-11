"""Generate fixed, allocated A64 immediate encodings and their integer oracle."""
from dataclasses import dataclass
from itertools import chain
import struct


@dataclass(frozen=True)
class Form:
    word: int
    op: str
    width: int
    rn: int
    rd: int = 0
    rm: int = 0
    r: int = 0
    s: int = 0
    mask: int = 0
    extra: bool = False


def forms():
    for width in (32, 64):
        x = int(width == 64)
        edge = {0, 1, 7, 15, width // 2, width - 2, width - 1}
        for opc, op in enumerate(("sbfm", "bfm", "ubfm")):
            base = (x << 31) | (opc << 29) | 0x13000000 | (x << 22)
            for r in range(width):
                for s in range(width):
                    for rn in ([1, 0, 31] if r in edge and s in edge else [1]):
                        word = base | (r << 16) | (s << 10) | (rn << 5)
                        yield Form(word, op, width, rn, r=r, s=s, extra=rn != 1)
        for r in range(width):
            regs = [(1, 2), (1, 1)]
            if r in edge:
                regs.extend([(0, 1), (1, 0), (0, 0), (1, 31), (31, 1)])
            for rn, rm in regs:
                word = (x << 31) | 0x13800000 | (x << 22) | (rm << 16) | (r << 10) | (rn << 5)
                yield Form(word, "extr", width, rn, rm=rm, r=r, extra=(rn, rm) != (1, 2))
        for opc, op in enumerate(("and", "orr", "eor", "ands")):
            for element in (2, 4, 8, 16, 32, 64):
                if element > width:
                    continue
                n = int(element == 64)
                for length in range(1, element):
                    s = ((-2 * element) & 63) | (length - 1)
                    for r in range(64):
                        # Every run of 1..element-1 ones and every encoded rotation,
                        # including immr bits that have no effect for small elements.
                        single = sum(1 << ((i - r) % element) for i in range(length))
                        mask = sum(single << i for i in range(0, width, element))
                        regs = [(1, 0)]
                        if length in (1, element - 1) and r in (0, 1, element - 1, 63):
                            regs.append((0, 0))
                            if op == "orr":
                                regs.append((31, 0))  # MOV (bitmask immediate)
                            if op == "ands":
                                regs.append((1, 31))  # TST; no SP destinations
                        for rn, rd in regs:
                            word = ((x << 31) | (opc << 29) | 0x12000000 | (n << 22)
                                    | (r << 16) | (s << 10) | (rn << 5) | rd)
                            yield Form(word, op, width, rn, rd, r=r, s=s, mask=mask, extra=(rn, rd) != (1, 0))


def patterns():
    mask = (1 << 64) - 1
    # Six binary address planes distinguish every source bit from every other bit.
    planes = [sum(1 << i for i in range(64) if i & (1 << b)) for b in range(6)]
    values = chain([0, mask, 1, 1 << 63, 0x800000017ffffffe, 0xd53019c7a6eb482f],
                   planes, [v ^ mask for v in planes])
    states = []
    for i, src in enumerate(values):
        dest = ~((src << 11) | (src >> 53)) & mask
        other = (((src << 7) | (src >> 57)) ^ 0x35b9e63a85d7210f) & mask
        states.append((dest, src, other, (i & 15) << 28))
    return states


def reference(form, initial):
    dest, _, _, flags = initial
    full = (1 << form.width) - 1
    a = 0 if form.rn == 31 else initial[form.rn] & full
    if form.op in ("bfm", "sbfm", "ubfm"):
        if form.s >= form.r:
            length = form.s - form.r + 1
            start = 0
            extracted = a >> form.r
        else:
            length = form.s + 1
            start = form.width - form.r
            extracted = a
        field = (1 << length) - 1
        value = (extracted & field) << start
        if form.op == "bfm":
            value |= dest & ~(field << start)
        if form.op == "sbfm" and a & (1 << form.s):
            value |= -1 << (start + length)
    elif form.op == "extr":
        b = 0 if form.rm == 31 else initial[form.rm] & full
        value = ((a << form.width) | b) >> form.r
    elif form.op == "orr":
        value = a | form.mask
    elif form.op == "eor":
        value = a ^ form.mask
    else:
        value = a & form.mask
        if form.op == "ands":
            flags = (int(bool(value & (1 << (form.width - 1)))) << 31) | ((value == 0) << 30)
    return struct.pack("<QI", dest if form.rd == 31 else value & full, flags)
