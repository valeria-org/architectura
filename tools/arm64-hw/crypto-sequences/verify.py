"""Known-answer AES-128 and SHA-256 sequences shared by hardware and the public lifter."""
import argparse
import base64
from dataclasses import dataclass
import gzip
import hashlib
import math
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import json

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from capi_machine import Machine

U32 = (1 << 32) - 1
QUAD = struct.Struct("<4I")
LIMBS = struct.Struct("<2Q")
PC = 0x1000


def gf_mul(a, b):
    value = 0
    while b:
        if b & 1:
            value ^= a
        a = (a << 1) ^ (0x11b if a & 0x80 else 0)
        b >>= 1
    return value


def aes_sbox(x):
    y = 0 if x == 0 else 1
    for _ in range(254):
        y = gf_mul(y, x)
    return 0x63 ^ y ^ ((y << 1 | y >> 7) & 255) ^ ((y << 2 | y >> 6) & 255) ^ (
        (y << 3 | y >> 5) & 255) ^ ((y << 4 | y >> 4) & 255)


SBOX = tuple(map(aes_sbox, range(256)))


def xor(a, b):
    return bytes(x ^ y for x, y in zip(a, b))


def mix(state, inverse=False):
    coeff = (14, 11, 13, 9) if inverse else (2, 3, 1, 1)
    result = bytearray()
    for col in range(4):
        for row in range(4):
            x = 0
            for j in range(4):
                x ^= gf_mul(coeff[(j-row) % 4], state[4*col+j])
            result.append(x)
    return bytes(result)


def aes_keys(key):
    keys = [key]
    rcon = 1
    for _ in range(10):
        old = keys[-1]
        tmp = bytes((SBOX[old[13]] ^ rcon, SBOX[old[14]], SBOX[old[15]], SBOX[old[12]]))
        next_key = bytearray()
        for i in range(4):
            tmp = xor(tmp, old[4*i:4*i+4])
            next_key.extend(tmp)
        keys.append(bytes(next_key))
        rcon = gf_mul(rcon, 2)
    return keys


def aes_encrypt(plaintext, keys):
    state = xor(plaintext, keys[0])
    for i in range(1, 11):
        state = bytes(SBOX[state[4*((col+row) % 4)+row]] for col in range(4) for row in range(4))
        if i != 10:
            state = mix(state)
        state = xor(state, keys[i])
    return state


# FIPS 180-4 specifies the fractional square and cube roots of the primes.
PRIMES = tuple(p for p in range(2, 312) if all(p % i for i in range(2, math.isqrt(p)+1)))
IV = tuple(math.isqrt(p << 64) & U32 for p in PRIMES[:8])


def cube_root(n):
    lo, hi = 0, 1 << ((n.bit_length()+2)//3)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid**3 <= n:
            lo = mid
        else:
            hi = mid-1
    return lo


K = tuple(cube_root(p << 96) & U32 for p in PRIMES)
assert len(K) == 64 and K[0] == 0x428a2f98 and K[-1] == 0xc67178f2


def rotr(x, n):
    return ((x >> n) | (x << (32-n))) & U32


def compress(chain, block):
    w = list(struct.unpack(">16I", block))
    for j in range(16, 64):
        x, y = w[j-15], w[j-2]
        s0 = rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)
        s1 = rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10)
        w.append((s0 + w[j-16] + w[j-7] + s1) & U32)
    a, b, c, d, e, f, g, h = chain
    for k, x in zip(K, w):
        t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k + x
        t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))
        a, b, c, d, e, f, g, h = (t1+t2)&U32, a, b, c, (d+t1)&U32, e, f, g
    return tuple((x+y)&U32 for x,y in zip(chain, (a,b,c,d,e,f,g,h))), w


@dataclass
class Case:
    kernel: str
    label: str
    registers: list
    expected: dict
    carry: int = 0
    xor_carry: bool = False


def cases(random_keys):
    rng = random.Random(0x41524d3634)
    def registers():
        return [rng.randbytes(16) for _ in range(32)]
    key1 = "2b7e151628aed2a6abf7158809cf4f3c"
    vectors = [
        ("FIPS197-C1", "000102030405060708090a0b0c0d0e0f", "00112233445566778899aabbccddeeff",
         "69c4e0d86a7b0430d8cdb78070b4c55a"),
        ("zero", "00"*16, "00"*16, "66e94bd4ef8a2c3b884cfa59ca342b2e"),
        ("SP800-38A-1", key1, "6bc1bee22e409f96e93d7e117393172a", "3ad77bb40d7a3660a89ecaf32466ef97"),
        ("SP800-38A-2", key1, "ae2d8a571e03ac9c9eb76fac45af8e51", "f5d3d58503b9699de785895a96fdbaaf"),
        ("SP800-38A-3", key1, "30c81c46a35ce411e5fbc1191a0a52ef", "43b1cd7f598ece23881b00e3ed030688"),
        ("SP800-38A-4", key1, "f69f2445df4f9b17ad2b417be66c3710", "7b0c785e27e8ad3f8223207104725dd4"),
    ]
    for n in range(random_keys):
        vectors.append((f"random-{n}", rng.randbytes(16).hex(), rng.randbytes(16).hex(), None))
    for label, key_hex, plain_hex, known in vectors:
        plain = bytes.fromhex(plain_hex)
        keys = aes_keys(bytes.fromhex(key_hex))
        cipher = aes_encrypt(plain, keys)
        if known is not None:
            assert cipher.hex() == known
        for direction, data, schedule, want in (
            ("encrypt", plain, keys, cipher),
            ("decrypt", cipher, [keys[-1], *(mix(k, True) for k in keys[-2:0:-1]), keys[0]], plain)):
            q = registers()
            q[0], q[16:27] = data, schedule
            yield Case("aes128_"+direction, label, q, {0:want})
    messages = [("empty", b""), ("abc", b"abc"),
                ("FIPS-long", b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")]
    for n in (1, 55, 56, 63, 64, 65, 119, 120, 128, 257):
        messages.append((f"bytes-{n}", rng.randbytes(n)))
    for label, message in messages:
        padded = message + b"\x80" + bytes((55-len(message)) % 64) + (8*len(message)).to_bytes(8, "big")
        chain = IV
        for pos in range(0, len(padded), 64):
            block = padded[pos:pos+64]
            words = struct.unpack(">16I", block)
            q = registers()
            q[0:2] = [QUAD.pack(*chain[:4]), QUAD.pack(*chain[4:])]
            q[4:8] = [QUAD.pack(*words[j:j+4]) for j in range(0,16,4)]
            q[16:32] = [QUAD.pack(*K[j:j+4]) for j in range(0,64,4)]
            chain, w = compress(chain, block)
            expected = {0:QUAD.pack(*chain[:4]), 1:QUAD.pack(*chain[4:])}
            expected.update({4+j:QUAD.pack(*w[48+4*j:52+4*j]) for j in range(4)})
            yield Case("sha256_compress", f"{label}/block-{pos//64}", q, expected)
        assert struct.pack(">8I", *chain) == hashlib.sha256(message).digest()


def kernels():
    text = "\n".join((HERE / name).read_text() for name in ("kernels.def", "wide.def"))
    result = {}
    for name, tag, body in re.findall(r"KERNEL\((\w+), (\d+)\)\n(.*?)END_KERNEL", text, re.S):
        words = re.findall(r"^WORD\((0x[0-9a-f]{8})\)", body, re.M)
        result[name] = (int(tag), b"".join(struct.pack("<I",int(w,16)) for w in words))
    assert len({tag for tag, _ in result.values()}) == len(result)
    return result


def inputs(rows):
    programs = kernels()
    return b"".join(struct.pack("<Q", programs[r.kernel][0] | (r.carry << 8) | (r.xor_carry << 16))
                    + b"".join(r.registers) for r in rows)


def observation_manifest(rows):
    return {"format": "arm64-hw-crypto-observations-v1", "cases": len(rows),
            "input_sha256": hashlib.sha256(inputs(rows)).hexdigest(),
            "kernel_sha256": {name: hashlib.sha256(code).hexdigest()
                              for name, (_, code) in kernels().items() if any(r.kernel == name for r in rows)}}


def pack_observations(rows, data, source):
    if len(data) != 512 * len(rows):
        raise ValueError("unexpected native register-file length")
    packed = dict(observation_manifest(rows), source=source,
                  hardware_sha256=hashlib.sha256(data).hexdigest(),
                  registers=base64.b64encode(data).decode("ascii"))
    return gzip.compress(json.dumps(packed, separators=(",", ":")).encode(), mtime=0)


def load_observations(path, rows):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        packed = json.load(stream)
    if any(packed[key] != value for key, value in observation_manifest(rows).items()):
        raise ValueError("saved observations belong to different inputs or instruction sequences")
    data = base64.b64decode(packed["registers"], validate=True)
    if len(data) != 512 * len(rows) or hashlib.sha256(data).hexdigest() != packed["hardware_sha256"]:
        raise ValueError("invalid saved hardware register file")
    return data


def test_model(library, rows, observed, optimize):
    programs = kernels()
    machine = Machine(library, optimize=optimize)
    result = {n: dict(cases=0, compared_q_registers=0, mismatches=0, errors=0)
              for n in programs if any(row.kernel == n for row in rows)}
    try:
        machine.enable_fixed_simd()
        for i in range(32):
            machine.set_limbs(f"z{i}".encode(), *([0]*32))
        for i, row in enumerate(rows):
            _, code = programs[row.kernel]
            summary = result[row.kernel]
            summary["cases"] += 1
            try:
                machine.load_code(PC, code)
                for j, q in enumerate(row.registers):
                    if j < row.carry:
                        if not row.xor_carry:
                            continue
                        q = xor(q, LIMBS.pack(*machine.read_limbs(f"q{j}".encode(), 2)))
                    machine.set_limbs(f"q{j}".encode(), *LIMBS.unpack(q))
                machine.set_pc(machine.machine, PC)
                for step in range(len(code)//4):
                    machine.step_one()
                    if machine.pc(machine.machine) != PC + 4*(1+step):
                        raise RuntimeError(f"unexpected PC at step {step}")
                output = b"".join(LIMBS.pack(*machine.read_limbs(f"q{j}".encode(), 2)) for j in range(32))
                actual = observed[i*512:(i+1)*512]
                summary["compared_q_registers"] += 32
                if output != actual:
                    summary["mismatches"] += 1
                    summary.setdefault("first", dict(label=row.label,
                        differences={f"q{j}":[actual[16*j:16*j+16].hex(),output[16*j:16*j+16].hex()]
                        for j in range(32) if output[16*j:16*j+16] != actual[16*j:16*j+16]}))
            except (ValueError,RuntimeError) as err:
                summary["errors"] += 1
                summary.setdefault("first", dict(label=row.label,error=str(err)))
    finally:
        machine.close()
    return result


def verify(library, rows, observation):
    assert len(observation) == 512*len(rows)
    golden = {row.kernel:dict(cases=0, mismatches=0) for row in rows}
    for i, row in enumerate(rows):
        result = golden[row.kernel]
        result["cases"] += 1
        for reg, expected in row.expected.items():
            got = observation[512*i+16*reg:512*i+16*(reg+1)]
            if got != expected:
                result["mismatches"] += 1
                result.setdefault("first",dict(label=row.label,register=reg,actual=got.hex(),expected=expected.hex()))
    with library.open("rb") as stream:
        library_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(cases=len(rows), native_known_answers=golden,
                input_sha256=hashlib.sha256(inputs(rows)).hexdigest(),
                hardware_sha256=hashlib.sha256(observation).hexdigest(),
                library_sha256=library_hash,
                plain=test_model(library,rows,observation,False),
                optimized=test_model(library,rows,observation,True))
    if "keccak_round" in golden:
        from wide_hashes import published_traces
        report["published_traces"] = published_traces(rows, observation)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--native",type=Path)
    source.add_argument("--observations",type=Path)
    parser.add_argument("--save-observations",type=Path)
    parser.add_argument("--library",type=Path,required=True)
    parser.add_argument("--random-keys",type=int,default=8)
    parser.add_argument("--suite",choices=("classic","wide"),default="classic")
    args=parser.parse_args()
    if not 0 <= args.random_keys <= 128:
        parser.error("use 0–128 random AES keys")
    if args.save_observations and not args.native:
        parser.error("--save-observations requires --native")
    if args.suite == "wide":
        from wide_hashes import wide_cases
        rows = list(wide_cases(Case, cube_root))
    else:
        rows = list(cases(args.random_keys))
    if args.native:
        data=subprocess.run([args.native.resolve()],input=inputs(rows),capture_output=True,check=True).stdout
        if args.save_observations:
            with args.native.open("rb") as stream:
                native_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            packed = pack_observations(rows, data, {"native_sha256": native_hash})
            with args.save_observations.open("xb") as stream:
                stream.write(packed)
    else:
        data = load_observations(args.observations, rows)
    report=verify(args.library.resolve(),rows,data)
    print(json.dumps(report,indent=2))
    if any(v["mismatches"] or v.get("errors",0) for k in ("native_known_answers","plain","optimized")
           for v in report[k].values()) or any(not v["matches"] for v in report.get("published_traces", {}).values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
