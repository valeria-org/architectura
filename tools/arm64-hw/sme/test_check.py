import re
import shutil
import struct
import subprocess
import unittest
from pathlib import Path

import check
import convert
import fp
import group
import predicate
import slice


class MatrixOracleTest(unittest.TestCase):
    def test_outer_predicate_and_physical_tile(self):
        n = 16
        za = bytes(n*n)
        a = bytes([0xFE]) + bytes(n-1)
        b = bytes(4) + bytes([3]) + bytes(n-5)
        parts = (za, a, b, b"\x01\x00", b"\x10\x00")
        # Row 0, column 1 of tile 1. Only the first signed byte product contributes.
        want = bytearray(za)
        want[n+4:n+8] = (-6).to_bytes(4, "little", signed=True)
        self.assertEqual(check.scalar(n, (1, 32, 8, 1, 1, 0, 0), parts), want)

    def test_dot_index_and_wrapped_group(self):
        n = 16
        za = bytes([2])*n + bytes([3])*n + bytes(n*(n-2))
        rhs = bytes(12) + bytes([7])*4
        parts = (za, bytes(n), rhs, bytes(2), bytes(2))
        # W8=61 plus offset 5 wraps to row 2 of each 8-row half.
        want = bytearray(za)
        for row, val in ((2, 56), (10, 84)):
            want[row*n:(row+1)*n] = val.to_bytes(4, "little")*4
        self.assertEqual(check.dot(n, (5, 2, 32, 8, 0, 0, 0, 3, 0, 3), parts), want)

    def test_float_widening_exact_and_masked(self):
        data, expected = fp.frame(16, (2, 32, 16, 0, 0), "exact")
        # Two products of (+2) * (+3) added to +4 give 16 in tile 2.
        self.assertEqual(data[32:36], bytes.fromhex("00008040"))
        self.assertEqual(expected[32:36], bytes.fromhex("00008041"))
        data, expected = fp.frame(16, (1, 16, 16, 1, 0), "inactive")
        self.assertEqual(data[:256], expected)
        self.assertEqual(int.from_bytes(data[16:18], "little"), 0x7fc9)

    def test_float_indexed_widening_uses_each_segments_rhs(self):
        for bfloat in (False, True):
            _, want = fp.indexed_frame(64, (1,32,16,bfloat,0,0,7), 11)
            # Z3 lane 7 is +11, lane 15 is +25. Both adjacent ZA rows use the
            # same multiplier in each segment and distinct consecutive Z2 lanes.
            self.assertEqual(struct.unpack_from("<f", want, 60*64)[0], 4096 + 3*11)
            self.assertEqual(struct.unpack_from("<f", want, 61*64)[0], 4096 + 20*11)
            self.assertEqual(struct.unpack_from("<f", want, 60*64+16)[0], 4096 + 17*25)

    def test_float_group_convert_neighbors_and_flags(self):
        # 1+2^-11 and 1+3*2^-11 are midpoints above even/odd FP16 words.
        self.assertEqual(convert.narrow(0x3f801000, False, 0), (0x3c00, 0x10))
        self.assertEqual(convert.narrow(0x3f803000, False, 0), (0x3c02, 0x10))
        # Rounding binary32 maximum to BF16 only overflows in outward modes.
        self.assertEqual(convert.narrow(0x7f7fffff, True, 0), (0x7f80, 0x14))
        self.assertEqual(convert.narrow(0x7f7fffff, True, 3), (0x7f7f, 0x10))
        # A negative half-way tie at zero rounds away under round-minus.
        self.assertEqual(convert.narrow(0xb3000000, False, 2), (0x8001, 0x18))

    def test_vertical_slice_zeroes_inactive_load_and_preserves_inactive_store(self):
        n = 16
        za = bytes(range(256))
        mem = bytes(range(240,256))
        # W12=59 plus 0 wraps to word column 3. Only word lane 1 is active.
        parts = (za, mem, b"", b"\x10\x00", b"")
        loaded = slice.expected(n, (2, 0, 32, 1, 0), parts)
        want = bytearray(za)
        for i in range(4):
            pos = (4*i+2)*16+12
            want[pos:pos+4] = mem[4:8] if i == 1 else bytes(4)
        self.assertEqual(loaded, want+mem)
        stored = slice.expected(n, (2, 0, 32, 1, 1), parts)
        self.assertEqual(stored, za + mem[:4] + za[108:112] + mem[8:])

    def test_group_lookup_uses_word_spaced_table_and_packed_indices(self):
        z = [bytearray(16) for _ in range(8)]
        z[2][:] = bytes([0xe4])*16  # 2-bit indices 0,1,2,3 in little-endian order.
        group.lookup(16, (2, 8, 2, 1), z, bytes(range(64)))
        self.assertEqual(z[4], bytes([0,4,8,12])*4)
        self.assertEqual(z[5], z[4])

    def test_long_multiply_broadcasts_one_byte_per_segment_to_four_rows(self):
        n = 32
        za = bytearray([255]) * (n*n)
        z = [bytearray(n) for _ in range(8)]
        z[2][:] = bytes([255]) * n
        z[3][15], z[3][31] = 0xff, 0x80
        want = bytearray(za)
        # W8=61 plus offset 12 selects four rows starting at row 8.
        # (-1)*(-1) and (-1)*(-128) wrap the all-ones accumulator to 0 and 127.
        for row in range(8,12):
            want[row*n:(row+1)*n] = bytes(16) + (127).to_bytes(4,"little")*4
        group.long_multiply(n, (32,8,1,12,1,1,0,0,15), za, z)
        self.assertEqual(za, want)

    def test_predicate_flags_use_first_and_last_governing_elements(self):
        self.assertEqual(predicate.pred_test(0,0xff,1,16), 0x60000000)
        self.assertEqual(predicate.pred_test(0x50,0x10,1,16), 0xa0000000)
        self.assertEqual(predicate.pred_test(0x50,0x40,1,16), 0)

    def test_narrow_top_preserves_low_bytes_and_saturates_signed(self):
        z = [bytearray(16) for _ in range(8)]
        z[2][:] = bytes.fromhex("0080ff7f")*4
        z[4][:] = bytes([0x42])*16
        predicate.calculate_vector(16,"sqxtnt",(8,),[0xffff],z,0)
        self.assertEqual(z[4], bytes.fromhex("4280427f")*4)

    def test_group_permute_preserves_overlapping_sources(self):
        z = [bytearray([i]*16) for i in range(8)]
        group.permute(16, "zip", (32,4,4,4), z)
        interleaved = bytes([4])*4+bytes([5])*4+bytes([6])*4+bytes([7])*4
        self.assertEqual(z[4:], [interleaved]*4)
        group.permute(16, "uzp", (32,4,4,4), z)
        self.assertEqual(z, [bytearray([i]*16) for i in range(8)])

    @unittest.skipUnless(shutil.which("llvm-mc"), "requires llvm-mc")
    def test_fixed_words_match_assembler(self):
        lines = []
        for filename in ("outer.def", "dot.def", "fp.def", "slice.def", "group.def", "predicate.def", "multiply.def", "fp_multiply.def", "convert.def"):
            lines.extend(line for line in Path(__file__).with_name(filename).read_text().splitlines()
                         if line.startswith("FORM("))
        source = "\n".join(line.split("//", 1)[1] for line in lines)
        features = "-mattr=+sme2p1,+sme-i16i64,+sme-f64f64,+sme-f16f16,+sme-b16b16"
        proc = subprocess.run(["llvm-mc", "-triple=aarch64", features,
                               "-show-encoding"], input=source, text=True, capture_output=True, check=True)
        enc = re.findall(r"encoding: \[([^\]]+)\]", proc.stdout)
        assembled = [int.from_bytes(bytes(int(b, 16) for b in e.split(",")), "little") for e in enc]
        catalog = (*check.forms(), *fp.forms(), *slice.forms(), *group.forms(), *predicate.forms(),
                   *group.forms("multiply.def"), *fp.forms("fp_multiply.def"), *group.forms("convert.def"))
        self.assertEqual(assembled, [word for _, _, word, *_ in catalog])
        self.assertEqual(len({id_ for id_, *_ in catalog}), len(catalog))


if __name__ == "__main__":
    unittest.main()
