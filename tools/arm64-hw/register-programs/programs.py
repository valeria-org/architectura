"""Reproduce the register-only programs, inputs, and the static native dispatch."""
from pathlib import Path
import random
import struct

HERE = Path(__file__).resolve().parent
SEED = 0xA6405EC0
COUNT = 64
STAGES = 6
WIDTH = 8
STATE = struct.Struct("<8Q128s")

# Each line is a dependency chain of eight instructions. Only X4–X7 and Q0–Q7
# are guest operands. The host writes checkpoints between the lines.
CHAINS = """
adds x4,x4,x5 | adcs x5,x5,x6 | ins v0.d[1],x5 | sqadd v1.16b,v1.16b,v0.16b | umov w6,v1.s[2] | subs w7,w6,w7 | fcsel s4,s6,s7,lt | fmov w4,s4
subs w6,w6,w4 | sbc x7,x7,x5 | ins v2.s[3],w7 | uqsub v3.8h,v3.8h,v2.8h | umov w5,v3.h[7] | ands x4,x5,x6 | fcsel d5,d6,d7,ne | fmov x6,d5
eor x5,x5,x7 | ror x4,x5,x6 | ins v1.d[0],x4 | sqshl v0.4s,v0.4s,v1.4s | smov x7,v0.s[0] | adds w6,w7,w4 | csel x5,x5,x7,vs | ins v3.d[1],x5
subs x7,x5,x7 | csinv x4,x4,x6,hi | ins v3.h[4],w4 | uqadd v2.4h,v3.4h,v2.4h | umov w5,v2.s[1] | cmp w5,w6 | fcsel s4,s7,s6,ge | fmov w7,s4
adds w4,w4,w6 | cneg x7,x5,mi | ins v1.b[15],w7 | sqsub b2,b1,b2 | umov w6,v2.b[0] | eor x5,x5,x6 | scvtf d5,x5 | fmov x4,d5
fcmp s6,s7 | fcsel s4,s6,s7,le | fneg s4,s4 | fmov w5,s4 | adds x7,x7,x5 | cset w6,cs | ins v0.s[2],w6 | uqadd v3.4s,v0.4s,v3.4s
fcmp d7,d6 | fcsel d5,d7,d6,gt | fabs d5,d5 | fmov x6,d5 | subs x4,x4,x6 | sbcs x5,x5,x7 | ins v2.d[0],x5 | sqadd v0.2d,v0.2d,v2.2d
umov x4,v0.d[1] | extr x6,x4,x5,#13 | adds w7,w7,w6 | adc w5,w5,w4 | ins v3.s[0],w5 | uqshl v1.8b,v3.8b,v1.8b | smov w4,v1.b[3] | cmp w4,w7
rev64 v3.16b,v1.16b | ext v2.16b,v3.16b,v2.16b,#7 | eor v0.16b,v0.16b,v2.16b | umov x7,v0.d[0] | subs x5,x5,x7 | csneg x6,x4,x6,vc | ins v1.d[1],x6 | sqsub v3.8h,v1.8h,v3.8h
fmov s4,s6 | fadd s4,s4,s7 | fcvtzs w4,s4 | adds w5,w5,w4 | csel x6,x6,x7,pl | dup v2.4s,w6 | sqadd v1.4s,v2.4s,v1.4s | umov w7,v1.s[2]
fmov d5,d7 | fsub d5,d5,d6 | fcvtzs x6,d5 | eor x5,x5,x6 | tst x5,x4 | fcsel d5,d6,d7,eq | fmov x7,d5 | ins v0.d[0],x7
umov w7,v2.h[6] | bfi x4,x7,#17,#16 | adds x6,x5,x4 | cinc x7,x7,cs | ins v0.h[2],w7 | sqadd h1,h0,h1 | umov w4,v1.h[0] | subs w5,w4,w5
ins v2.d[1],x5 | xtn v1.4h,v2.4s | xtn2 v1.8h,v3.4s | umov w6,v1.s[3] | adds w4,w4,w6 | csetm w5,lt | ins v0.s[3],w5 | uqsub v2.16b,v0.16b,v2.16b
umov x6,v3.d[0] | clz x4,x6 | lsl x7,x5,x4 | adds x5,x7,x6 | fcsel s4,s6,s7,hi | fmov w4,s4 | ins v0.s[1],w4 | sqshl v3.2s,v0.2s,v1.2s
""".strip()
CHAINS = [[op.strip() for op in line.split("|")] for line in CHAINS.splitlines()]


def word_map():
    return {asm: int(word, 16) for word, asm in (
        row.split("\t") for row in (HERE / "words.tsv").read_text().splitlines())}


def programs():
    words = word_map()
    result = []
    for pid in range(COUNT):
        rng = random.Random(SEED + pid)
        stages = [pid % len(CHAINS)] + [rng.randrange(len(CHAINS)) for _ in range(STAGES - 1)]
        result.append([words[op] for stage in stages for op in CHAINS[stage]])
    assert len({tuple(p) for p in result}) == COUNT and all(len(p) == STAGES * WIDTH for p in result)
    return result


def initial(pid, case):
    rng = random.Random((SEED << 32) + pid * 65536 + case)
    regs = [rng.getrandbits(64) for _ in range(4)]
    if case % 4 == 0:
        regs = [0x7fffffffffffffff, 1, 0xffffffffffffffff, 0x8000000000000000]
    q = bytearray(rng.randbytes(128))
    # S6/S7 and D6/D7 are simultaneously finite and stay read-only.
    finite = [(0x3fc00000, 0x40000000), (0xc0100000, 0xbff00000),
              (0x00000000, 0x3fe00000), (0x40800000, 0x40080000)]
    for reg in (6, 7):
        struct.pack_into("<II", q, reg * 16, *finite[(case + reg + pid) % 4])
    return STATE.pack(*regs, ((case * 5 + pid) % 16) << 28, (case % 4) << 22,
                      (1 << 27) if case % 4 == 3 else 0, 0, q)


def emit():
    print(f"#define REGISTER_PROGRAM_COUNT {COUNT}")
    print(f"#define REGISTER_PROGRAM_STAGES {STAGES}")
    for pid, program in enumerate(programs()):
        print(f"PROGRAM({pid})")
        for i, word in enumerate(program, 1):
            print(f"WORD(0x{word:08x})")
            if i % WIDTH == 0:
                print("CHECKPOINT")
        print("END_PROGRAM")


if __name__ == "__main__":
    emit()
