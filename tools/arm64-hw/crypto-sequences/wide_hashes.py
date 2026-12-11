"""FIPS 180-4 SHA-512 and FIPS 202 Keccak-f[1600] scalar references."""
import hashlib
import math
import random
import struct


MASK = (1 << 64) - 1
PAIR = struct.Struct("<2Q")


def rol(x, n):
    n %= 64
    return ((x << n) | (x >> ((64-n) % 64))) & MASK


def register_pairs(start, values):
    return {start+i//2: PAIR.pack(*values[i:i+2]) for i in range(0, len(values), 2)}


def sha512_cases(case, rng, cube_root):
    primes = [p for p in range(2, 410) if all(p % i for i in range(2, math.isqrt(p)+1))]
    assert len(primes) == 80
    iv = tuple(math.isqrt(p << 128) & MASK for p in primes[:8])
    constants = [cube_root(p << 192) & MASK for p in primes]
    long_example = b"".join(bytes(range(start, start+8)) for start in range(97, 111))
    for label, message in (("empty", b""), ("abc", b"abc"), ("NIST-112", long_example),
                           ("bytes-111", bytes(range(111))), ("bytes-129", bytes(range(129)))):
        padded = message + b"\x80" + bytes((111-len(message)) % 128) + (8*len(message)).to_bytes(16, "big")
        chain = iv
        for offset in range(0, len(padded), 128):
            block = padded[offset:offset+128]
            w = list(struct.unpack(">16Q", block))
            for i in range(16, 80):
                a, b = w[i-15], w[i-2]
                sigma0 = rol(a, -1) ^ rol(a, -8) ^ (a >> 7)
                sigma1 = rol(b, -19) ^ rol(b, -61) ^ (b >> 6)
                w.append((w[i-16] + sigma0 + w[i-7] + sigma1) & MASK)
            registers = [rng.randbytes(16) for _ in range(32)]
            block_label = f"{label}/block-{offset//128}"
            initial = {**register_pairs(0,chain), **register_pairs(4,w[:16])}
            for i, value in initial.items():
                registers[i] = value
            yield case("sha512_begin", block_label+"/begin", registers.copy(),
                       {**initial, **register_pairs(12,chain)}, carry=4 if offset else 0)
            a,b,c,d,e,f,g,h = chain
            for group in range(5):
                j = group * 16
                for i, value in register_pairs(16, constants[j:j+16]).items():
                    registers[i] = value
                for i in range(j, j+16):
                    choose = (e & f) ^ (~e & g)
                    majority = (a & b) ^ (a & c) ^ (b & c)
                    t1 = h + (rol(e,-14) ^ rol(e,-18) ^ rol(e,-41)) + choose + constants[i] + w[i]
                    t2 = (rol(a,-28) ^ rol(a,-34) ^ rol(a,-39)) + majority
                    a,b,c,d,e,f,g,h = (t1+t2)&MASK,a,b,c,(d+t1)&MASK,e,f,g
                working = (a,b,c,d,e,f,g,h)
                final = group == 4
                if final:
                    working = tuple((x+y)&MASK for x,y in zip(chain,working))
                next_w = 64 if final else j+16
                expected = {**register_pairs(0,working), **register_pairs(4,w[next_w:next_w+16]),
                            **register_pairs(12,chain)}
                yield case("sha512_end" if final else "sha512_continue", f"{block_label}/t{j+15}",
                           registers.copy(), expected, carry=16)
            chain = working
        digest = struct.pack(">8Q", *chain)
        assert digest == hashlib.sha512(message).digest()
        if label == "abc":
            assert digest.hex() == ("ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a"
                                    "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f")


def keccak_constants():
    lfsr = 1
    for _ in range(24):
        rc = 0
        for j in range(7):
            if lfsr & 1:
                rc ^= 1 << ((1 << j)-1)
            lfsr = ((lfsr << 1) ^ (0x71 if lfsr & 128 else 0)) & 255
        yield rc


def keccak_round(a, rc):
    parity = [a[x] ^ a[x+5] ^ a[x+10] ^ a[x+15] ^ a[x+20] for x in range(5)]
    theta = [v ^ parity[(i-1)%5] ^ rol(parity[(i+1)%5],1) for i,v in enumerate(a)]
    # FIPS 202 rho walk and pi mapping, independent of the register allocation.
    b = [0]*25
    b[0] = theta[0]
    x,y = 1,0
    for t in range(24):
        new_x,new_y = y,(2*x+3*y)%5
        b[new_x+5*new_y] = rol(theta[x+5*y],(t+1)*(t+2)//2)
        x,y = new_x,new_y
    out = [b[5*y+x] ^ (~b[5*y+(x+1)%5] & b[5*y+(x+2)%5]) for y in range(5) for x in range(5)]
    out[0] ^= rc
    return out


def sha3_padding(message):
    padded = bytearray(message) + bytearray(136 - len(message)%136)
    padded[len(message)] = 6
    padded[-1] |= 128
    return padded


def sha3_cases(case, rng):
    # The low/high D lanes carry separate messages through the same instruction stream.
    for label, pair in [("empty+abc", (b"", b"abc")),
                        ("bytes-134+135", (bytes(range(134)), bytes(range(135)))),
                        ("bytes-136+137", (bytes(range(136)), bytes(range(137))))]:
        padded = [sha3_padding(message) for message in pair]
        assert len(padded[0]) == len(padded[1])
        a = [[0]*25, [0]*25]
        for offset in range(0, len(padded[0]), 136):
            block = [struct.unpack("<17Q", data[offset:offset+136]) + (0,)*8 for data in padded]
            for lane in range(2):
                a[lane] = [x^y for x,y in zip(a[lane],block[lane])]
            for i,rc in enumerate(keccak_constants()):
                registers = [rng.randbytes(16) for _ in range(32)]
                if i == 0:
                    registers[:25] = [PAIR.pack(*v) for v in zip(*block)]
                registers[30] = PAIR.pack(rc,rc)
                a = [keccak_round(lane,rc) for lane in a]
                expected = {n:PAIR.pack(*v) for n,v in enumerate(zip(*a))}
                yield case("keccak_round", f"{label}/block-{offset//136}/round-{i}", registers, expected,
                           carry=25 if i or offset else 0, xor_carry=bool(offset and not i))
        digests = [struct.pack("<4Q", *lane[:4]) for lane in a]
        assert digests == [hashlib.sha3_256(message).digest() for message in pair]
        if label == "empty+abc":
            assert digests[0].hex() == "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a"


def wide_cases(case, cube_root):
    rng = random.Random(0x465053313830323032)
    yield from sha512_cases(case, rng, cube_root)
    yield from sha3_cases(case, rng)


def published_traces(rows, native):
    """Compare native checkpoints directly with NIST's published intermediate states.

    The Keccak digest covers the 200 'After Iota' bytes of each of the 24 rounds
    in SHA3-256_Msg0.pdf. The SHA512.pdf digest covers A..H in little-endian
    u64 order at t=15,31,47,63,79 for abc and both blocks of the 112-byte sample.
    """
    keccak = []
    sha512 = []
    for i, row in enumerate(rows):
        state = native[512*i:512*(i+1)]
        if row.label.startswith("empty+abc/"):
            keccak.append(b"".join(state[16*j:16*j+8] for j in range(25)))
        if row.kernel in ("sha512_continue", "sha512_end") and row.label.split("/")[0] in ("abc", "NIST-112"):
            working = state[:64]
            if row.kernel == "sha512_end":
                # The last group also performs feed-forward; NIST lists A..H before it.
                prior = struct.unpack_from("<8Q", state, 12*16)
                working = struct.pack("<8Q", *((v-old) & MASK for v,old in zip(struct.unpack("<8Q",working),prior)))
            sha512.append(working)
    result = {}
    for name, states, expected_count, expected_digest in [
        ("SHA3-256_Msg0.pdf", keccak, 24, "f9a160fd43bef0214d2bcd8d8a354d3c455a85d1fd4ef51e20aa32e290a66852"),
        ("SHA512.pdf", sha512, 15, "ac22c07f3453cc41e21e382d1b65f6a8e878fd881294f619014b86dcc044fe70"),
    ]:
        got = hashlib.sha256(b"".join(states)).hexdigest()
        result[name] = dict(states=len(states), sha256=got, matches=(got == expected_digest and len(states) == expected_count))
    return result
