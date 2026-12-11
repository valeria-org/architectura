import re
import shutil
import subprocess
import unittest
from pathlib import Path

import check
import fp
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

    @unittest.skipUnless(shutil.which("llvm-mc"), "requires llvm-mc")
    def test_fixed_words_match_assembler(self):
        lines = []
        for filename in ("outer.def", "dot.def", "fp.def", "slice.def"):
            lines.extend(line for line in Path(__file__).with_name(filename).read_text().splitlines()
                         if line.startswith("FORM("))
        source = "\n".join(line.split("//", 1)[1] for line in lines)
        features = "-mattr=+sme2p1,+sme-i16i64,+sme-f64f64,+sme-f16f16,+sme-b16b16"
        proc = subprocess.run(["llvm-mc", "-triple=aarch64", features,
                               "-show-encoding"], input=source, text=True, capture_output=True, check=True)
        enc = re.findall(r"encoding: \[([^\]]+)\]", proc.stdout)
        assembled = [int.from_bytes(bytes(int(b, 16) for b in e.split(",")), "little") for e in enc]
        self.assertEqual(assembled, [word for _, _, word, *_ in (*check.forms(), *fp.forms(), *slice.forms())])


if __name__ == "__main__":
    unittest.main()
