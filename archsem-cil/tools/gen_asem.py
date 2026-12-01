#!/usr/bin/env python3
"""Emit semantics/cil/scalar.asem and semantics/cil/core.asem.

The route vocabulary is archsem-cil/src/route.rs; every `program` line here
must spell a route exactly as `Route`'s Display does. The generator exists
because the route matrix (widths x extensions x operations, call arities) is
mechanical; the templates are the semantics and are written by hand below.
"""
import struct
import sys

OUT_SCALAR, OUT_CORE, OUT_OBJECT = sys.argv[1], sys.argv[2], sys.argv[3]

HEADER = """language asem 1.0;
module cil.{name};

// ECMA-335 (.NET CIL) {what}.
//
// Generated from the route vocabulary in archsem-cil/src/route.rs by the
// generator recorded in that crate's README; the templates are the semantic
// source of truth, the program lines are the mechanical route matrix.
// Operand conventions (route.rs): operand 0 is the result when the route
// produces one, stack inputs follow deepest first, immediates come last.
// Widths are concrete: `native int`, object references and managed pointers
// are 32 or 64 bits by mode, and the normalizer has already picked which.
"""

def f64bits(x):
    """A `const` meta-expression for the float64 bit pattern of x at 64 bits.

    Literals must fit i64; a pattern with the sign bit set is written as a
    subtraction from zero, which the constant micro-op sign-extends back to
    the same 64-bit pattern.
    """
    bits = struct.unpack("<Q", struct.pack("<d", x))[0]
    return str(bits) if bits < (1 << 63) else f"sub(0, {(1 << 64) - bits})"

# ---------------------------------------------------------------------------
# scalar.asem
# ---------------------------------------------------------------------------
S = [HEADER.format(name="scalar", what="scalar, stack-slot, and conversion semantics")]
w = S.append

w("""
fault CIL_DIVIDE_BY_ZERO = "System.DivideByZeroException" trigger div_by_zero class trap;
fault CIL_ARITHMETIC = "System.ArithmeticException" trigger overflow class trap;
fault CIL_OVERFLOW = "System.OverflowException" trigger overflow class trap;

// ── argument and local slots (III.3.37, III.3.43, III.3.63, III.3.65) ──────
//
// A slot register holds the local's declared width. Loading a narrow integer
// local widens it to `int32` by the declared signedness; storing truncates.
// `F` is modeled at 64 bits, so a `float32` home widens on load and rounds
// to nearest on store (the CLI has no user-visible rounding mode).

template ldslot(w: width) {
    let value = read operand 1 : bits<w>;
    write operand 0 <- value;
    finish fallthrough;
}

template ldslot_sext(home: width, stack: width) {
    let narrow = read operand 1 : bits<home>;
    let value = sext(narrow) : bits<stack>;
    write operand 0 <- value;
    finish fallthrough;
}

template ldslot_zext(home: width, stack: width) {
    let narrow = read operand 1 : bits<home>;
    let value = zext(narrow) : bits<stack>;
    write operand 0 <- value;
    finish fallthrough;
}

template ldslot_f32() {
    let narrow = read operand 1 : bits<32>;
    let value = fp_convert(narrow) from bits<32> to bits<64>;
    write operand 0 <- value;
    finish fallthrough;
}

template stslot(w: width) {
    let value = read operand 1 : bits<w>;
    write operand 0 <- value;
    finish fallthrough;
}

template stslot_trunc(stack: width, home: width) {
    let value = read operand 1 : bits<stack>;
    let narrow = trunc(value) : bits<home>;
    write operand 0 <- narrow;
    finish fallthrough;
}

template stslot_f32() {
    let value = read operand 1 : bits<64>;
    let narrow = fp_convert_ex(value) from bits<64> to bits<32> round(static nearest);
    write operand 0 <- narrow;
    finish fallthrough;
}

// `int32` stored into a `native int` home on a 64-bit runtime sign-extends
// (III.1.6, implicit conversions on store).
template stslot_sx32() {
    let value = read operand 1 : bits<32>;
    let wide = sext(value) : bits<64>;
    write operand 0 <- wide;
    finish fallthrough;
}

program LDSLOT_32 route "LDSLOT_32" = ldslot(32);
program LDSLOT_64 route "LDSLOT_64" = ldslot(64);
program LDSLOT_F route "LDSLOT_F" = ldslot(64);
program LDSLOT_S8 route "LDSLOT_S8" = ldslot_sext(8, 32);
program LDSLOT_U8 route "LDSLOT_U8" = ldslot_zext(8, 32);
program LDSLOT_S16 route "LDSLOT_S16" = ldslot_sext(16, 32);
program LDSLOT_U16 route "LDSLOT_U16" = ldslot_zext(16, 32);
program LDSLOT_F32 route "LDSLOT_F32" = ldslot_f32();
program STSLOT_32 route "STSLOT_32" = stslot(32);
program STSLOT_64 route "STSLOT_64" = stslot(64);
program STSLOT_F route "STSLOT_F" = stslot(64);
program STSLOT_8 route "STSLOT_8" = stslot_trunc(32, 8);
program STSLOT_16 route "STSLOT_16" = stslot_trunc(32, 16);
program STSLOT_F32 route "STSLOT_F32" = stslot_f32();
program STSLOT_64_SX32 route "STSLOT_64_SX32" = stslot_sx32();

// ── constants, dup, pop (III.3.40, III.3.41, III.3.42, III.3.44, III.3.55) ──

template ldc(w: width) {
    let value = const imm_of_operand(1) : bits<w>;
    write operand 0 <- value;
    finish fallthrough;
}

// `ldc.r4` carries a float32; on the stack it is `F`.
template ldc_r4() {
    let narrow = const imm_of_operand(1) : bits<32>;
    let value = fp_convert(narrow) from bits<32> to bits<64>;
    write operand 0 <- value;
    finish fallthrough;
}

template ldnull() {
    let value = const 0 : bits<operand_width(0)>;
    write operand 0 <- value;
    finish fallthrough;
}

template dup(w: width) {
    let value = read operand 1 : bits<w>;
    write operand 0 <- value;
    finish fallthrough;
}

template pop() {
    finish fallthrough;
}

program LDC_I32 route "LDC_I32" = ldc(32);
program LDC_I64 route "LDC_I64" = ldc(64);
program LDC_R4 route "LDC_R4" = ldc_r4();
program LDC_R8 route "LDC_R8" = ldc(64);
program LDNULL route "LDNULL" = ldnull();
program DUP_32 route "DUP_32" = dup(32);
program DUP_64 route "DUP_64" = dup(64);
program DUP_F route "DUP_F" = dup(64);
program POP route "POP" = pop();

// ── binary numeric and integer operations (III.1.5, III.3.1–III.3.66) ──────
//
// A route's width parameters are the result width `w` and two flags: `l32`
// and `r32` say that the left or right operand is an `int32` to be
// sign-extended to the 64-bit `native int` width before the operation
// (III.1.5, "int32 op native int"). Exactly one is ever set.

fragment read_binary_operands {
    static if l32 {
        let lhs_narrow = read operand 1 : bits<32>;
        let lhs = sext(lhs_narrow) : bits<w>;
    } else {
        let lhs = read operand 1 : bits<w>;
    }
    static if r32 {
        let rhs_narrow = read operand 2 : bits<32>;
        let rhs = sext(rhs_narrow) : bits<w>;
    } else {
        let rhs = read operand 2 : bits<w>;
    }
}

template ibin<Op: binop>(w: width, l32: width, r32: width) {
    expand read_binary_operands;
    let value = binop Op(lhs, rhs) : bits<w>;
    write operand 0 <- value;
    finish fallthrough;
}

// Division is partial (III.3.31, III.3.32, III.3.56, III.3.57): a zero
// divisor raises DivideByZeroException and the one unrepresentable signed
// quotient, MIN / -1, raises ArithmeticException. Modeling both is also what
// discharges the verifier's non-zero-divisor and representable-quotient
// obligations; a bare `sdiv` would be rejected.
template idiv_u<Op: binop>(w: width, l32: width, r32: width) {
    expand read_binary_operands;
    let zero = const 0 : bits<w>;
    let divide_by_zero = cmp eq(rhs, zero);
    fault CIL_DIVIDE_BY_ZERO when divide_by_zero;
    let one = const 1 : bits<w>;
    let safe = select(divide_by_zero, one, rhs);
    let value = binop Op(lhs, safe) : bits<w>;
    write operand 0 <- value;
    finish fallthrough;
}

template idiv_s(w: width, l32: width, r32: width) {
    expand read_binary_operands;
    let zero = const 0 : bits<w>;
    let divide_by_zero = cmp eq(rhs, zero);
    fault CIL_DIVIDE_BY_ZERO when divide_by_zero;
    let minimum = const shl(1, sub(w, 1)) : bits<w>;
    let minus_one = const mask(w) : bits<w>;
    let lhs_is_min = cmp eq(lhs, minimum);
    let rhs_is_minus_one = cmp eq(rhs, minus_one);
    let overflow = binop and(lhs_is_min, rhs_is_minus_one) : bits<1>;
    fault CIL_ARITHMETIC when overflow;
    let one = const 1 : bits<w>;
    // Sanitize the divisor twice, each time against the comparison itself,
    // so the verifier can chain the two proofs: never zero, never -1. The
    // zero path has faulted and the -1 path is recomputed below as `-x`,
    // whose one wrong input, MIN, has faulted too.
    let nonzero = select(divide_by_zero, one, rhs);
    let divisor = select(rhs_is_minus_one, one, nonzero);
    let quotient = binop sdiv(lhs, divisor) : bits<w>;
    let negated = binop sub(zero, lhs) : bits<w>;
    let value = select(rhs_is_minus_one, negated, quotient);
    write operand 0 <- value;
    finish fallthrough;
}

// `x % -1` is 0 for every representable quotient, exactly like `x % 1`, so
// substituting 1 keeps the remainder exact once MIN % -1 has faulted.
template irem_s(w: width, l32: width, r32: width) {
    expand read_binary_operands;
    let zero = const 0 : bits<w>;
    let divide_by_zero = cmp eq(rhs, zero);
    fault CIL_DIVIDE_BY_ZERO when divide_by_zero;
    let minimum = const shl(1, sub(w, 1)) : bits<w>;
    let minus_one = const mask(w) : bits<w>;
    let lhs_is_min = cmp eq(lhs, minimum);
    let rhs_is_minus_one = cmp eq(rhs, minus_one);
    let overflow = binop and(lhs_is_min, rhs_is_minus_one) : bits<1>;
    fault CIL_ARITHMETIC when overflow;
    let one = const 1 : bits<w>;
    let nonzero = select(divide_by_zero, one, rhs);
    let divisor = select(rhs_is_minus_one, one, nonzero);
    let value = binop srem(lhs, divisor) : bits<w>;
    write operand 0 <- value;
    finish fallthrough;
}

// Overflow-checked arithmetic (III.3.2, III.3.3, III.3.48, III.3.49,
// III.3.59, III.3.60): the result is computed at width and the overflow
// predicate raises OverflowException.
template iadd_ovf(w: width, l32: width, r32: width) {
    expand read_binary_operands;
    let value = binop add(lhs, rhs) : bits<w>;
    let lhs_differs = binop xor(lhs, value) : bits<w>;
    let rhs_differs = binop xor(rhs, value) : bits<w>;
    let both_differ = binop and(lhs_differs, rhs_differs) : bits<w>;
    let zero = const 0 : bits<w>;
    let overflow = cmp slt(both_differ, zero);
    fault CIL_OVERFLOW when overflow;
    write operand 0 <- value;
    finish fallthrough;
}

template iadd_ovf_un(w: width, l32: width, r32: width) {
    expand read_binary_operands;
    let value = binop add(lhs, rhs) : bits<w>;
    let overflow = cmp ult(value, lhs);
    fault CIL_OVERFLOW when overflow;
    write operand 0 <- value;
    finish fallthrough;
}

template isub_ovf(w: width, l32: width, r32: width) {
    expand read_binary_operands;
    let value = binop sub(lhs, rhs) : bits<w>;
    let operands_differ = binop xor(lhs, rhs) : bits<w>;
    let result_differs = binop xor(lhs, value) : bits<w>;
    let both = binop and(operands_differ, result_differs) : bits<w>;
    let zero = const 0 : bits<w>;
    let overflow = cmp slt(both, zero);
    fault CIL_OVERFLOW when overflow;
    write operand 0 <- value;
    finish fallthrough;
}

template isub_ovf_un(w: width, l32: width, r32: width) {
    expand read_binary_operands;
    let overflow = cmp ult(lhs, rhs);
    fault CIL_OVERFLOW when overflow;
    let value = binop sub(lhs, rhs) : bits<w>;
    write operand 0 <- value;
    finish fallthrough;
}

template imul_ovf(w: width, l32: width, r32: width) {
    expand read_binary_operands;
    let wide = binop mul_wide_s(lhs, rhs) : bits<w>;
    let value = trunc(wide) : bits<w>;
    let again = sext(value) : bits<mul(w, 2)>;
    let overflow = cmp ne(wide, again);
    fault CIL_OVERFLOW when overflow;
    write operand 0 <- value;
    finish fallthrough;
}

template imul_ovf_un(w: width, l32: width, r32: width) {
    expand read_binary_operands;
    let wide = binop mul_wide_u(lhs, rhs) : bits<w>;
    let value = trunc(wide) : bits<w>;
    let again = zext(value) : bits<mul(w, 2)>;
    let overflow = cmp ne(wide, again);
    fault CIL_OVERFLOW when overflow;
    write operand 0 <- value;
    finish fallthrough;
}

""")
for op, fop in [("ADD", "add"), ("SUB", "sub"), ("MUL", "mul"), ("DIV", "div")]:
    w(f"""
template fbin_{fop}() {{
    let lhs = read operand 1 : bits<64>;
    let rhs = read operand 2 : bits<64>;
    let value = fp_binop {fop}(lhs, rhs) : bits<64>;
    write operand 0 <- value;
    finish fallthrough;
}}
""")

INT_OPS = {
    "ADD": ("ibin<add>",), "SUB": ("ibin<sub>",), "MUL": ("ibin<mul>",),
    "DIV": ("idiv_s",), "DIV_UN": ("idiv_u<udiv>",),
    "REM": ("irem_s",), "REM_UN": ("idiv_u<urem>",),
    "AND": ("ibin<and>",), "OR": ("ibin<or>",), "XOR": ("ibin<xor>",),
    "ADD_OVF": ("iadd_ovf",), "ADD_OVF_UN": ("iadd_ovf_un",),
    "SUB_OVF": ("isub_ovf",), "SUB_OVF_UN": ("isub_ovf_un",),
    "MUL_OVF": ("imul_ovf",), "MUL_OVF_UN": ("imul_ovf_un",),
}
for op, (tmpl,) in INT_OPS.items():
    for width, ext in [(32, ""), (64, ""), (64, "_L32"), (64, "_R32")]:
        l32 = 1 if ext == "_L32" else 0
        r32 = 1 if ext == "_R32" else 0
        name = f"{op}_{width}{ext}"
        w(f'program {name} route "{name}" = {tmpl}({width}, {l32}, {r32});\n')
for op, fop in [("ADD", "add"), ("SUB", "sub"), ("MUL", "mul"), ("DIV", "div")]:
    w(f'program {op}_F route "{op}_F" = fbin_{fop}();\n')

w("""
// Floating-point remainder (III.3.56) is the truncated remainder, C `fmod`:
// the `rem` floating-point operation.
template fbin_rem() {
    let lhs = read operand 1 : bits<64>;
    let rhs = read operand 2 : bits<64>;
    let value = fp_binop rem(lhs, rhs) : bits<64>;
    write operand 0 <- value;
    finish fallthrough;
}

program REM_F route "REM_F" = fbin_rem();

// ── shifts (III.3.58, III.3.59, III.3.60) ───────────────────────────────────
//
// A shift by a count at or above the width is unspecified, not undefined:
// the result is an unspecified value of the width and nothing traps. The
// count may be `int32` or `native int` (route suffix `C32`/`C64`); a count
// wider than the value is range-tested at its own width before truncation.

template shift<Op: binop>(w: width) {
    let value = read operand 1 : bits<w>;
    let count = read operand 2 : bits<w>;
    let limit = const w : bits<w>;
    let in_range = cmp ult(count, limit);
    let width_mask = const sub(w, 1) : bits<w>;
    let masked = binop and(count, width_mask) : bits<w>;
    let shifted = binop Op(value, masked) : bits<w>;
    let unspecified = choose unspecified : bits<w>;
    let result = select(in_range, shifted, unspecified);
    write operand 0 <- result;
    finish fallthrough;
}

// A 64-bit count on a 32-bit value: range-test at 64 bits, then truncate.
template shift_c64<Op: binop>() {
    let value = read operand 1 : bits<32>;
    let count = read operand 2 : bits<64>;
    let limit = const 32 : bits<64>;
    let in_range = cmp ult(count, limit);
    let width_mask = const 31 : bits<64>;
    let masked_wide = binop and(count, width_mask) : bits<64>;
    let masked = trunc(masked_wide) : bits<32>;
    let shifted = binop Op(value, masked) : bits<32>;
    let unspecified = choose unspecified : bits<32>;
    let result = select(in_range, shifted, unspecified);
    write operand 0 <- result;
    finish fallthrough;
}

// A 32-bit count on a 64-bit value: the count is unsigned, so zero-extend.
template shift_c32<Op: binop>() {
    let value = read operand 1 : bits<64>;
    let count = read operand 2 : bits<32>;
    let limit = const 64 : bits<32>;
    let in_range = cmp ult(count, limit);
    let width_mask = const 63 : bits<32>;
    let masked_narrow = binop and(count, width_mask) : bits<32>;
    let masked = zext(masked_narrow) : bits<64>;
    let shifted = binop Op(value, masked) : bits<64>;
    let unspecified = choose unspecified : bits<64>;
    let result = select(in_range, shifted, unspecified);
    write operand 0 <- result;
    finish fallthrough;
}
""")
for op, bop in [("SHL", "shl"), ("SHR", "ashr"), ("SHR_UN", "lshr")]:
    for width in (32, 64):
        for cw in (32, 64):
            name = f"{op}_{width}_C{cw}"
            if width == cw:
                w(f'program {name} route "{name}" = shift<{bop}>({width});\n')
            elif cw == 64:
                w(f'program {name} route "{name}" = shift_c64<{bop}>();\n')
            else:
                w(f'program {name} route "{name}" = shift_c32<{bop}>();\n')

w("""
// ── unary (III.3.50, III.3.52) ──────────────────────────────────────────────

template iun<Op: unop>(w: width) {
    let value = read operand 1 : bits<w>;
    let result = unop Op(value) : bits<w>;
    write operand 0 <- result;
    finish fallthrough;
}

template fneg() {
    let value = read operand 1 : bits<64>;
    let result = fp_unop neg(value) : bits<64>;
    write operand 0 <- result;
    finish fallthrough;
}

program NEG_32 route "NEG_32" = iun<neg>(32);
program NEG_64 route "NEG_64" = iun<neg>(64);
program NEG_F route "NEG_F" = fneg();
program NOT_32 route "NOT_32" = iun<not>(32);
program NOT_64 route "NOT_64" = iun<not>(64);

// ── comparisons (III.4.3, III.4.4, III.4.5) ─────────────────────────────────
//
// The result is `int32` 1 or 0. Unsigned forms compare integers unsigned; on
// `F` they are the unordered comparisons, true when either operand is NaN,
// built from the ordered predicate of the complementary relation.
""")
CMP = {"CEQ": "eq", "CGT": "sgt", "CGT_UN": "ugt", "CLT": "slt", "CLT_UN": "ult"}
for op, pred in CMP.items():
    w(f"""
template icmp_{op.lower()}(w: width, l32: width, r32: width) {{
    expand read_binary_operands;
    let predicate = cmp {pred}(lhs, rhs);
    let value = zext(predicate) : bits<32>;
    write operand 0 <- value;
    finish fallthrough;
}}
""")
    for width, ext in [(32, ""), (64, ""), (64, "_L32"), (64, "_R32")]:
        l32 = 1 if ext == "_L32" else 0
        r32 = 1 if ext == "_R32" else 0
        name = f"{op}_{width}{ext}"
        w(f'program {name} route "{name}" = icmp_{op.lower()}({width}, {l32}, {r32});\n')

FCMP = {"CEQ": ("oeq", False), "CGT": ("ogt", False), "CLT": ("olt", False),
        "CGT_UN": ("ole", True), "CLT_UN": ("oge", True)}
for op, (pred, negate) in FCMP.items():
    body = f"    let ordered = fp_compare {pred}(lhs, rhs) : bits<64>;\n"
    if negate:
        body += "    let predicate = unop not(ordered) : bits<1>;\n"
    else:
        body += "    let predicate = snapshot(ordered) : bits<1>;\n"
    w(f"""
template fcmp_{op.lower()}() {{
    let lhs = read operand 1 : bits<64>;
    let rhs = read operand 2 : bits<64>;
{body}    let value = zext(predicate) : bits<32>;
    write operand 0 <- value;
    finish fallthrough;
}}
program {op}_F route "{op}_F" = fcmp_{op.lower()}();
""")

w("""
// ── conversions (III.3.27, III.3.28, III.3.29) ──────────────────────────────
//
// Routes are `CONV[_OVF]_<from>_<to>[_UN]`: `from` is the stack width class
// (32, 64, F) and `to` the target. `_UN` treats an integer source as
// unsigned; on an `F` source it is the same conversion. Native targets are
// already `I4`/`I8`/`U4`/`U8` by mode.
//
// Integer to integer: truncate or extend, then widen back to the stack.
""")

def conv_int_int(sw, to_signed, tw):
    stack = 32 if tw <= 32 else 64
    lines = [f"    let source = read operand 1 : bits<{sw}>;"]
    if tw < sw:
        lines.append(f"    let narrow = trunc(source) : bits<{tw}>;")
        src, srcw = "narrow", tw
    elif tw == sw:
        src, srcw = "source", sw
    else:
        src, srcw = "source", sw
    if srcw < stack:
        ext = "sext" if to_signed else "zext"
        lines.append(f"    let value = {ext}({src}) : bits<{stack}>;")
    else:
        lines.append(f"    let value = snapshot({src}) : bits<{stack}>;")
    return "\n".join(lines)

def conv_int_int_un(sw, to_signed, tw):
    # unsigned source: widening is zero-extension regardless of target signedness
    stack = 32 if tw <= 32 else 64
    lines = [f"    let source = read operand 1 : bits<{sw}>;"]
    if tw < sw:
        lines.append(f"    let narrow = trunc(source) : bits<{tw}>;")
        src, srcw = "narrow", tw
    else:
        src, srcw = "source", sw
    if srcw < stack:
        ext = "sext" if (to_signed and tw < stack) else "zext"
        lines.append(f"    let value = {ext}({src}) : bits<{stack}>;")
    else:
        lines.append(f"    let value = snapshot({src}) : bits<{stack}>;")
    return "\n".join(lines)

TARGETS = [("I1", True, 8), ("U1", False, 8), ("I2", True, 16), ("U2", False, 16),
           ("I4", True, 32), ("U4", False, 32), ("I8", True, 64), ("U8", False, 64)]

def tmin(signed, tw): return -(1 << (tw - 1)) if signed else 0
def tmax(signed, tw): return (1 << (tw - 1)) - 1 if signed else (1 << tw) - 1

def const_lit(v, sw):
    """A `const` meta-expression for a possibly negative value at width sw."""
    if v >= 0:
        return str(v)
    return f"sub(0, {-v})"

def ovf_checks(sw, ssigned, tsigned, tw):
    """Guard statements raising OverflowException when the source is out of range."""
    checks = []
    lo, hi = tmin(tsigned, tw), tmax(tsigned, tw)
    if ssigned:
        # Source range is [-2^(sw-1), 2^(sw-1)-1].
        smin, smax = tmin(True, sw), tmax(True, sw)
        if lo > smin:
            checks.append((f"const {const_lit(lo, sw)} : bits<{sw}>", "slt"))
        if hi < smax:
            checks.append((f"const {const_lit(hi, sw)} : bits<{sw}>", "sgt"))
    else:
        smax = tmax(False, sw)
        if hi < smax:
            checks.append((f"const {hi} : bits<{sw}>", "ugt"))
    out = []
    for i, (c, pred) in enumerate(checks):
        out.append(f"    let bound{i} = {c};")
        out.append(f"    let out_of_range{i} = cmp {pred}(source, bound{i});")
        out.append(f"    fault CIL_OVERFLOW when out_of_range{i};")
    return "\n".join(out)

for sw in (32, 64):
    for tname, tsigned, tw in TARGETS:
        for un in (False, True):
            for ovf in (False, True):
                name = f"CONV{'_OVF' if ovf else ''}_{sw}_{tname}{'_UN' if un else ''}"
                if un and not ovf:
                    continue  # `conv.*.un` without overflow does not exist for integer targets
                body = conv_int_int_un(sw, tsigned, tw) if un else conv_int_int(sw, tsigned, tw)
                guards = ovf_checks(sw, not un, tsigned, tw) if ovf else ""
                # the guards read `source`, so they go after the first line
                first, rest = body.split("\n", 1)
                text = first + ("\n" + guards if guards else "") + "\n" + rest
                w(f"""
template conv_{name.lower()}() {{
{text}
    write operand 0 <- value;
    finish fallthrough;
}}
program {name} route "{name}" = conv_{name.lower()}();
""")

w("""
// Integer to floating point: `R4` rounds to single precision and widens back
// to `F` exactly; `R8` is a direct conversion. `R_UN` converts an unsigned
// integer.
""")
for sw in (32, 64):
    for tname, signed in [("R4", True), ("R8", True), ("R_UN", False)]:
        name = f"CONV_{sw}_{tname}"
        sg = "signed" if signed else "unsigned"
        if tname == "R4":
            body = f"""    let source = read operand 1 : bits<{sw}>;
    let single = int_to_fp {sg}(source) : bits<32>;
    let value = fp_convert(single) from bits<32> to bits<64>;"""
        else:
            body = f"""    let source = read operand 1 : bits<{sw}>;
    let value = int_to_fp {sg}(source) : bits<64>;"""
        w(f"""
template conv_{name.lower()}() {{
{body}
    write operand 0 <- value;
    finish fallthrough;
}}
program {name} route "{name}" = conv_{name.lower()}();
""")

w("""
// Floating point to integer truncates toward zero (III.3.27). An
// out-of-range or NaN source yields an unspecified value of the target
// width; the checked forms raise OverflowException instead. The bounds are
// the exact float64 values of the target's minimum and of its maximum
// plus one, so a source strictly inside them truncates into range.
""")
for tname, tsigned, tw in TARGETS:
    for ovf in (False, True):
        name = f"CONV{'_OVF' if ovf else ''}_F_{tname}"
        stack = 32 if tw <= 32 else 64
        sg = "signed" if tsigned else "unsigned"
        lo = float(tmin(tsigned, tw))
        hi = float(tmax(tsigned, tw) + 1)
        lines = ["    let source = read operand 1 : bits<64>;"]
        lines.append(f"    let lower = const {f64bits(lo)} : bits<64>;")
        lines.append(f"    let upper = const {f64bits(hi)} : bits<64>;")
        # ordered comparisons are false on NaN; the in-range test is
        # `lower <= source < upper`, which NaN fails.
        lines.append("    let above_lower = fp_compare oge(source, lower) : bits<64>;")
        lines.append("    let below_upper = fp_compare olt(source, upper) : bits<64>;")
        lines.append("    let in_range = binop and(above_lower, below_upper) : bits<1>;")
        if ovf:
            lines.append("    let out_of_range = unop not(in_range) : bits<1>;")
            lines.append("    fault CIL_OVERFLOW when out_of_range;")
            lines.append("    let zero = const 0 : bits<64>;")
            lines.append("    let safe = select(in_range, source, zero);")
            lines.append(f"    let converted = fp_to_int_ex {sg}(safe) : bits<{tw}> round(static zero);")
        else:
            lines.append("    let zero = const 0 : bits<64>;")
            lines.append("    let safe = select(in_range, source, zero);")
            lines.append(f"    let truncated = fp_to_int_ex {sg}(safe) : bits<{tw}> round(static zero);")
            lines.append(f"    let unspecified = choose unspecified : bits<{tw}>;")
            lines.append("    let converted = select(in_range, truncated, unspecified);")
        if tw < stack:
            ext = "sext" if tsigned else "zext"
            lines.append(f"    let value = {ext}(converted) : bits<{stack}>;")
        else:
            lines.append(f"    let value = snapshot(converted) : bits<{stack}>;")
        body = "\n".join(lines)
        w(f"""
template conv_{name.lower()}() {{
{body}
    write operand 0 <- value;
    finish fallthrough;
}}
program {name} route "{name}" = conv_{name.lower()}();
""")
        if ovf:
            # `_UN` on an F source is the same conversion.
            w(f'program {name}_UN route "{name}_UN" = conv_{name.lower()}();\n')

w("""
// Floating point to floating point: `conv.r4` rounds to single precision
// and the stack keeps the widened result; `conv.r8` and `conv.r.un` on an
// `F` source are identities.

template conv_f_r4() {
    let source = read operand 1 : bits<64>;
    let single = fp_convert_ex(source) from bits<64> to bits<32> round(static nearest);
    let value = fp_convert(single) from bits<32> to bits<64>;
    write operand 0 <- value;
    finish fallthrough;
}

template conv_f_r8() {
    let value = read operand 1 : bits<64>;
    write operand 0 <- value;
    finish fallthrough;
}

program CONV_F_R4 route "CONV_F_R4" = conv_f_r4();
program CONV_F_R8 route "CONV_F_R8" = conv_f_r8();
program CONV_F_R_UN route "CONV_F_R_UN" = conv_f_r8();

// `ckfinite` (III.3.13) raises ArithmeticException on NaN or an infinity.
template ckfinite() {
    let value = read operand 1 : bits<64>;
    let is_nan = fp_compare uno(value, value) : bits<64>;
    let magnitude = fp_unop abs(value) : bits<64>;
    let infinity = const 9218868437227405312 : bits<64>;
    let is_infinite = fp_compare oeq(magnitude, infinity) : bits<64>;
    let not_finite = binop or(is_nan, is_infinite) : bits<1>;
    fault CIL_ARITHMETIC when not_finite;
    write operand 0 <- value;
    finish fallthrough;
}

program CKFINITE route "CKFINITE" = ckfinite();
""")

open(OUT_SCALAR, "w").write("".join(S))

# ---------------------------------------------------------------------------
# core.asem
# ---------------------------------------------------------------------------
C = [HEADER.format(name="core", what="control, call, and exception semantics")]
w = C.append

MAX_ARGS = 32

w("""
register CIL_SP = physical 4094 arch 5;
register CIL_RET = physical 4092 arch 5;
register CIL_EXC = physical 4093 arch 5;
register CIL_FILTER = physical 4091 arch 5;

// Return addresses live on a stack addressed by CIL_SP, one pointer-sized
// slot per activation, exactly as a native `call`/`ret` pair keeps them.
// A register link would be overwritten by the first nested call or by a
// `finally` handler that itself leaves a protected region; the stack keeps
// recursion and nested handlers faithful.
fragment push_return_address {
    let return_address = const next_addr : bits<addr_width>;
    let stack = read reg CIL_SP : bits<addr_width>;
    let slot = const div(addr_width, 8) : bits<addr_width>;
    let pushed = binop sub(stack, slot) : bits<addr_width>;
    store(pushed, return_address);
    write reg CIL_SP <- pushed : bits<addr_width>;
}

fragment pop_return_address {
    let stack = read reg CIL_SP : bits<addr_width>;
    let return_address = load(stack) : bits<addr_width>;
    let slot = const div(addr_width, 8) : bits<addr_width>;
    let popped = binop add(stack, slot) : bits<addr_width>;
    write reg CIL_SP <- popped : bits<addr_width>;
}

// `throw` and `rethrow` leave the method through the runtime's exception
// dispatch. The normalizer attaches the try/handler regions as exceptional
// CFG edges; the semantic program only records that control does not
// continue here and which object is in flight.
fault CIL_THROW = "System.Exception" trigger software class trap;
fault CIL_RETHROW = "System.Exception rethrown" trigger software class trap;
""")

def opaque_value(n):
    inputs = ", ".join(["value"] * n) if n else ""
    return f"""
opaque intrinsic cil_opaque_value_{n} {{
    identity: "cil.opaque.value.{n}";
    revision: 0;
    reason: missing_semantic_model;
    inputs: ({inputs});
    outputs: (value unknown);
    registers: ();
    memory: none;
    faults: unknown;
    control: fall_through;
    choices: none;
    volatile: false;
    fidelity: {{
        coverage: opaque_dataflow;
        determinism: unknown;
        choice_kinds: (none);
        facets: (external, faults);
        approximation: unknown;
        evidence: (none);
        reasons: (opaque_primitive, missing_architectural_state, missing_fault_detail);
    }};
}}
"""

w("""
// A callee's return value is an opaque function of every argument it was
// passed. This keeps the dataflow honest (the result depends on the
// arguments) without claiming to know the callee's body; a consumer that
// lifts the callee can replace it.
""")
for n in range(0, MAX_ARGS + 1):
    w(opaque_value(n))

w("""
// The target of a call whose callee is not an IL method in this module: a
// `MemberRef` into another assembly, a `MethodSpec` instantiation, a P/Invoke,
// or a runtime-provided body. The token is the only architectural fact.
opaque intrinsic cil_call_target {
    identity: "cil.call.target";
    revision: 0;
    reason: external_environment;
    inputs: (value);
    outputs: (control_target unknown);
    registers: ();
    memory: none;
    faults: none;
    control: fall_through;
    choices: none;
    volatile: false;
    fidelity: {
        coverage: opaque_dataflow;
        determinism: unknown;
        choice_kinds: (none);
        facets: (external, control);
        approximation: unknown;
        evidence: (none);
        reasons: (opaque_primitive, missing_architectural_state);
    };
}

// A virtual call's target depends on the receiver's runtime type and the
// method token: a method-table lookup this crate does not model.
opaque intrinsic cil_virtual_target {
    identity: "cil.virtual.target";
    revision: 0;
    reason: missing_semantic_model;
    inputs: (value, value);
    outputs: (control_target unknown);
    registers: ();
    memory: none;
    faults: unknown;
    control: fall_through;
    choices: none;
    volatile: false;
    fidelity: {
        coverage: opaque_dataflow;
        determinism: unknown;
        choice_kinds: (none);
        facets: (external, control, faults);
        approximation: unknown;
        evidence: (none);
        reasons: (opaque_primitive, missing_architectural_state, missing_fault_detail);
    };
}

// `newobj` allocates on the managed heap before the constructor runs. The
// reference is chosen by the allocator: fresh, unknown, and never null.
opaque intrinsic cil_newobj {
    identity: "cil.newobj";
    revision: 0;
    reason: missing_semantic_model;
    inputs: (value);
    outputs: (value unknown);
    registers: ();
    memory: unknown;
    faults: unknown;
    control: fall_through;
    choices: none;
    volatile: true;
    fidelity: {
        coverage: opaque_dataflow;
        determinism: unknown;
        choice_kinds: (none);
        facets: (external, memory, faults, ordering);
        approximation: unknown;
        evidence: (none);
        reasons: (opaque_primitive, missing_architectural_state, missing_fault_detail);
    };
}

// `switch` (III.3.66) jumps to the selector's entry of an inline jump table
// or falls through. The table is the instruction's immediates; until the
// program vocabulary can enumerate them as a switch terminal, the target is
// opaque in the selector and the CFG edges come from the decoder.
opaque intrinsic cil_switch {
    identity: "cil.switch";
    revision: 0;
    reason: missing_semantic_model;
    inputs: (value);
    outputs: (control_target defined);
    registers: ();
    memory: none;
    faults: none;
    control: indirect_jump output(0) mode dynamic;
    choices: none;
    volatile: false;
    fidelity: {
        coverage: opaque_dataflow;
        determinism: deterministic;
        choice_kinds: (none);
        facets: (external, control);
        approximation: unknown;
        evidence: (none);
        reasons: (opaque_primitive);
    };
}

// `break` (III.3.16) informs a debugger and continues.
opaque intrinsic cil_break {
    identity: "cil.break";
    revision: 0;
    reason: external_environment;
    inputs: ();
    outputs: ();
    registers: ();
    memory: none;
    faults: may {
        fault "break" trigger breakpoint class trap condition none;
    };
    control: fall_through;
    choices: none;
    volatile: true;
    fidelity: {
        coverage: opaque_dataflow;
        determinism: unknown;
        choice_kinds: (none);
        facets: (external, faults, ordering);
        approximation: unknown;
        evidence: (none);
        reasons: (opaque_primitive);
    };
}

// ── no-ops and breakpoints ──────────────────────────────────────────────────

template nop() {
    finish fallthrough;
}

template break_() {
    opaque () = cil_break() : bits<1>;
    finish fallthrough;
}

program NOP route "NOP" = nop();
program BREAK route "BREAK" = break_();

// ── branches (III.3.5–III.3.12, III.3.15, III.3.17, III.3.66) ──────────────
//
// Targets are absolute code addresses supplied by the decoder. `brtrue` and
// `brfalse` test any integer or reference for non-zero; the two-operand
// forms compare with the same operand rules as `ceq`/`cgt`/`clt`.

template br() {
    jump direct(imm_of_operand(0));
}

template brtrue(w: width) {
    let value = read operand 0 : bits<w>;
    let zero = const 0 : bits<w>;
    let taken = cmp ne(value, zero);
    branch taken to direct(imm_of_operand(1));
}

template brfalse(w: width) {
    let value = read operand 0 : bits<w>;
    let zero = const 0 : bits<w>;
    let taken = cmp eq(value, zero);
    branch taken to direct(imm_of_operand(1));
}

program BR route "BR" = br();
program BRTRUE_32 route "BRTRUE_32" = brtrue(32);
program BRTRUE_64 route "BRTRUE_64" = brtrue(64);
program BRFALSE_32 route "BRFALSE_32" = brfalse(32);
program BRFALSE_64 route "BRFALSE_64" = brfalse(64);

fragment read_branch_operands {
    static if l32 {
        let lhs_narrow = read operand 0 : bits<32>;
        let lhs = sext(lhs_narrow) : bits<w>;
    } else {
        let lhs = read operand 0 : bits<w>;
    }
    static if r32 {
        let rhs_narrow = read operand 1 : bits<32>;
        let rhs = sext(rhs_narrow) : bits<w>;
    } else {
        let rhs = read operand 1 : bits<w>;
    }
}
""")
BR = {"BEQ": "eq", "BGE": "sge", "BGT": "sgt", "BLE": "sle", "BLT": "slt",
      "BNE_UN": "ne", "BGE_UN": "uge", "BGT_UN": "ugt", "BLE_UN": "ule", "BLT_UN": "ult"}
for op, pred in BR.items():
    w(f"""
template ibr_{op.lower()}(w: width, l32: width, r32: width) {{
    expand read_branch_operands;
    let taken = cmp {pred}(lhs, rhs);
    branch taken to direct(imm_of_operand(2));
}}
""")
    for width, ext in [(32, ""), (64, ""), (64, "_L32"), (64, "_R32")]:
        l32 = 1 if ext == "_L32" else 0
        r32 = 1 if ext == "_R32" else 0
        name = f"{op}_{width}{ext}"
        w(f'program {name} route "{name}" = ibr_{op.lower()}({width}, {l32}, {r32});\n')

FBR = {"BEQ": ("oeq", False), "BGE": ("oge", False), "BGT": ("ogt", False),
       "BLE": ("ole", False), "BLT": ("olt", False),
       "BNE_UN": ("une", False), "BGE_UN": ("olt", True), "BGT_UN": ("ole", True),
       "BLE_UN": ("ogt", True), "BLT_UN": ("oge", True)}
for op, (pred, negate) in FBR.items():
    body = f"    let ordered = fp_compare {pred}(lhs, rhs) : bits<64>;\n"
    body += ("    let taken = unop not(ordered) : bits<1>;\n" if negate
             else "    let taken = snapshot(ordered) : bits<1>;\n")
    w(f"""
template fbr_{op.lower()}() {{
    let lhs = read operand 0 : bits<64>;
    let rhs = read operand 1 : bits<64>;
{body}    branch taken to direct(imm_of_operand(2));
}}
program {op}_F route "{op}_F" = fbr_{op.lower()}();
""")

w("""
// A `switch` whose table fits the authored bound is the exact switch
// terminal: the selector is an unsigned `int32` (a `native int` selector is
// truncated, III.3.66), each table entry is one case, and any other value
// falls through. Above the bound the target is opaque in the selector and
// the CFG edges still come from the decoder.
template switch_() {
    let selector = read operand 0 : bits<32>;
    opaque (target) = cil_switch(selector) : bits<addr_width>;
    jump indirect(target);
}

program SWITCH route "SWITCH" = switch_();
""")
MAX_SWITCH = 64
for n in range(1, MAX_SWITCH + 1):
    cases = "\n".join(f"        case {i} to direct(imm_of_operand({i + 1}));" for i in range(n))
    w(f"""
template switch_{n}() {{
    let raw = read operand 0 : bits<operand_width(0)>;
    static if dst_width_eq(64) {{
        let selector = trunc(raw) : bits<32>;
    }} else {{
        let selector = snapshot(raw) : bits<32>;
    }}
    switch selector : bits<32> {{
{cases}
        default to direct(next_addr);
    }}
}}
program SWITCH_{n} route "SWITCH_{n}" = switch_{n}();
""")
w("""

// ── calls (III.3.19, III.3.20, III.4.2, III.4.21) ──────────────────────────
//
// Route `CALL_I<n>_O<m>`: `n` stack inputs consumed (`this` included), `m`
// results. Operands: [result] inputs... token target. A `CALLX` route has no
// in-module IL callee; its target is opaque in the token. `CALLVIRT` resolves
// the target from the receiver and the token. `CALLI` takes the function
// pointer as its last input and the `StandAloneSig` token last. `NEWOBJ`
// allocates, then calls the constructor with the new reference as `this`;
// the reference is the result. A `TAIL_` route transfers without a link.
""")

def call_template(kind, n, ret, tail=False, constrained=False, direct=True):
    name = ("TAIL_" if tail else "") + ("CONSTRAINED_" if constrained else "") + \
           kind + ("" if direct or kind in ("CALLVIRT", "CALLI") else "X") + f"_I{n}" + \
           ("" if kind == "NEWOBJ" else f"_O{int(ret)}")
    base = 1 if ret else 0          # first input operand index
    lines = []
    inputs = []
    for i in range(n):
        lines.append(f"    let input{i} = read operand {base + i} : bits<operand_width({base + i})>;")
        inputs.append(f"input{i}")
    token_pos = base + n
    lines.append(f"    let token = const imm_of_operand({token_pos}) : bits<32>;")
    if kind == "NEWOBJ":
        lines.append(f"    opaque (object) = cil_newobj(token) : bits<operand_width(0)>;")
        lines.append("    write operand 0 <- object;")
    elif ret:
        args = ", ".join(inputs)
        lines.append(f"    opaque (value0) = cil_opaque_value_{n}({args}) : bits<operand_width(0)>;")
        lines.append("    write operand 0 <- value0;")
    if kind == "CALLVIRT":
        receiver = "input0" if n else "token"
        lines.append(f"    opaque (target) = cil_virtual_target({receiver}, token) : bits<addr_width>;")
        target = "indirect(target)"
    elif kind == "CALLI":
        target = f"indirect(input{n - 1})"
    elif direct:
        target = f"direct(imm_of_operand({token_pos + 1}))"
    else:
        lines.append("    opaque (target) = cil_call_target(token) : bits<addr_width>;")
        target = "indirect(target)"
    if tail:
        lines.append(f"    jump {target};")
    else:
        lines.append("    expand push_return_address;")
        lines.append(f"    call {target} link return_address timing before_transfer;")
    body = "\n".join(lines)
    tname = name.lower()
    return f"""
template {tname}() {{
{body}
}}
program {name} route "{name}" = {tname}();
"""

for n in range(0, MAX_ARGS + 1):
    for ret in (False, True):
        for tail in (False, True):
            w(call_template("CALL", n, ret, tail=tail, direct=True))
            w(call_template("CALL", n, ret, tail=tail, direct=False))
            w(call_template("CALLVIRT", n, ret, tail=tail))
            w(call_template("CALLVIRT", n, ret, tail=tail, constrained=True))
            if n >= 1:
                w(call_template("CALLI", n, ret, tail=tail))
    w(call_template("NEWOBJ", n, True, direct=True))
    w(call_template("NEWOBJ", n, True, direct=False))

w("""
// `jmp` (III.3.37) transfers to another method with the current arguments.
template jmp() {
    jump direct(imm_of_operand(1));
}

template jmpx() {
    let token = const imm_of_operand(0) : bits<32>;
    opaque (target) = cil_call_target(token) : bits<addr_width>;
    jump indirect(target);
}

program JMP route "JMP" = jmp();
program JMPX route "JMPX" = jmpx();

// ── return (III.3.56) ───────────────────────────────────────────────────────
//
// The return address is the link the caller wrote. A returned value is
// exposed in `CIL_RET` so a consumer relating caller and callee can find it.

template ret() {
    expand pop_return_address;
    return return_address;
}

template ret_v() {
    let value = read operand 0 : bits<operand_width(0)>;
    write reg CIL_RET <- value : bits<operand_width(0)>;
    expand pop_return_address;
    return return_address;
}

program RET route "RET" = ret();
program RET_V route "RET_V" = ret_v();

// ── exceptions (III.3.42, III.3.61, III.4.30, III.3.35, III.3.34) ───────────

template throw_() {
    let object = read operand 0 : bits<operand_width(0)>;
    write reg CIL_EXC <- object : bits<operand_width(0)>;
    trap CIL_THROW;
}

template rethrow_() {
    trap CIL_RETHROW;
}

// `leave` exits protected regions (III.3.43). The decoder rewrites a leave
// that crosses `finally` handlers into a chain: one `LEAVE_CALL` per handler,
// innermost first, each pushing the address of the next step and calling
// the handler, and a final `LEAVE` jump to the target once every handler
// has returned through `endfinally`.
template leave() {
    jump direct(imm_of_operand(0));
}

template leave_call() {
    expand push_return_address;
    call direct(imm_of_operand(0)) link return_address timing before_transfer;
}

// `endfinally`/`endfault` return to the continuation the `leave` chain
// pushed (or to exception dispatch, which pushed its own); `endfilter`
// additionally publishes the filter's decision.
template endfinally() {
    expand pop_return_address;
    return return_address;
}

template endfilter() {
    let decision = read operand 0 : bits<32>;
    write reg CIL_FILTER <- decision : bits<32>;
    expand pop_return_address;
    return return_address;
}

program THROW route "THROW" = throw_();
program RETHROW route "RETHROW" = rethrow_();
program LEAVE route "LEAVE" = leave();
program LEAVE_CALL route "LEAVE_CALL" = leave_call();
program ENDFINALLY route "ENDFINALLY" = endfinally();
program ENDFILTER route "ENDFILTER" = endfilter();
""")

open(OUT_CORE, "w").write("".join(C))


# ---------------------------------------------------------------------------
# object.asem — memory, fields, arrays, frame slots, and the object model
# ---------------------------------------------------------------------------
O = [HEADER.format(name="object", what="memory, field, array, frame-slot, and object-model semantics")]
w = O.append

w("""
fault CIL_NULL_REFERENCE = "System.NullReferenceException" trigger software class trap;
fault CIL_INDEX_OUT_OF_RANGE = "System.IndexOutOfRangeException" trigger software class trap;
fault CIL_INVALID_CAST = "System.InvalidCastException" trigger software class trap;
fault CIL_ARRAY_TYPE_MISMATCH = "System.ArrayTypeMismatchException" trigger software class trap;
fault CIL_OVERFLOW = "System.OverflowException" trigger overflow class trap;

// ── layout facts the runtime fixes and the image does not ──────────────────
//
// An instance field's offset, a static field's storage address, an array's
// header layout, the frame of an address-taken local: each is decided by
// the runtime, is the same at every site that names the same token, and is
// not a function of anything the program computes. Each is therefore a
// deterministic opaque function of its token. A consumer that knows the
// runtime substitutes the value; one that does not still sees that two
// accesses through the same token reach the same place.
""")

def pure(name, ident, inputs, out="value defined", extra=""):
    ins = ", ".join(inputs)
    return f"""
opaque intrinsic {name} {{
    identity: "{ident}";
    revision: 0;
    reason: implementation_defined;
    inputs: ({ins});
    outputs: ({out});
    registers: ();
    memory: none;
    faults: none;
    control: fall_through;
    choices: none;
    volatile: false;
    fidelity: {{
        coverage: opaque_dataflow;
        determinism: deterministic;
        choice_kinds: (none);
        facets: (external);
        approximation: unknown;
        evidence: (none);
        reasons: (opaque_primitive, missing_architectural_state);
    }};
}}
"""

for name, ident, inputs, out in [
    ("cil_field_offset", "cil.field.offset", ["value"], "value defined"),
    ("cil_static_address", "cil.static.address", ["value"], "value defined"),
    ("cil_array_data_offset", "cil.array.data_offset", ["value"], "value defined"),
    ("cil_frame_base", "cil.frame.base", ["value"], "value defined"),
    ("cil_string_literal", "cil.string.literal", ["value"], "value defined"),
    ("cil_token_handle", "cil.token.handle", ["value"], "value defined"),
    ("cil_method_address", "cil.method.address", ["value"], "value defined"),
    ("cil_type_size", "cil.type.size", ["value"], "value defined"),
    ("cil_box_data_offset", "cil.box.data_offset", ["value"], "value defined"),
    # The runtime type of an object never changes after allocation, so a
    # type test is a pure function of the reference and the token.
    ("cil_is_instance", "cil.is_instance", ["value", "value"], "predicate defined"),
    ("cil_array_store_check", "cil.array.store_check", ["value", "value"], "predicate defined"),
    # A value type on the evaluation stack is an opaque handle; reading one
    # of its fields is a pure function of the handle and the token.
    ("cil_value_field", "cil.value.field", ["value", "value"], "value defined"),
    ("cil_mkrefany", "cil.mkrefany", ["value", "value"], "value defined"),
    ("cil_refanyval", "cil.refanyval", ["value", "value"], "value defined"),
    ("cil_refanytype", "cil.refanytype", ["value"], "value defined"),
]:
    w(pure(name, ident, inputs, out))

def reader(name, ident, inputs, out="value defined", data_width="unknown"):
    ins = ", ".join(inputs)
    return f"""
opaque intrinsic {name} {{
    identity: "{ident}";
    revision: 0;
    reason: missing_semantic_model;
    inputs: ({ins});
    outputs: ({out});
    registers: ();
    memory: events {{
        event read {{
            address: input(0);
            data: ();
            result: output(0);
            address_space: data;
            address_width: unknown;
            data_width: {data_width};
            endian: little;
            class: normal_data;
            volatility: non_volatile;
            ordering: unordered;
            atomicity: non_atomic;
            may_fault: may_fault;
        }}
    }};
    faults: unknown;
    control: fall_through;
    choices: none;
    volatile: false;
    fidelity: {{
        coverage: opaque_dataflow;
        determinism: unknown;
        choice_kinds: (none);
        facets: (external, memory, faults);
        approximation: unknown;
        evidence: (none);
        reasons: (opaque_primitive, missing_architectural_state, missing_fault_detail);
    }};
}}
"""

def writer(name, ident, inputs, data_input, out="", extra_read=None):
    ins = ", ".join(inputs)
    outs = out
    read_event = ""
    if extra_read is not None:
        read_event = f"""
        event read {{
            address: input({extra_read});
            data: ();
            result: none;
            address_space: data;
            address_width: unknown;
            data_width: unknown;
            endian: little;
            class: normal_data;
            volatility: non_volatile;
            ordering: unordered;
            atomicity: non_atomic;
            may_fault: may_fault;
        }}"""
    return f"""
opaque intrinsic {name} {{
    identity: "{ident}";
    revision: 0;
    reason: missing_semantic_model;
    inputs: ({ins});
    outputs: ({outs});
    registers: ();
    memory: events {{{read_event}
        event write {{
            address: input(0);
            data: ({data_input});
            result: none;
            address_space: data;
            address_width: unknown;
            data_width: unknown;
            endian: little;
            class: normal_data;
            volatility: non_volatile;
            ordering: unordered;
            atomicity: non_atomic;
            may_fault: may_fault;
        }}
    }};
    faults: unknown;
    control: fall_through;
    choices: none;
    volatile: false;
    fidelity: {{
        coverage: opaque_dataflow;
        determinism: unknown;
        choice_kinds: (none);
        facets: (external, memory, faults);
        approximation: unknown;
        evidence: (none);
        reasons: (opaque_primitive, missing_architectural_state, missing_fault_detail);
    }};
}}
"""

w("""
// ── reads and writes whose shape the neutral model cannot yet state ────────
//
// The length of an array is stored in its header; the fields of a value
// type carried as an opaque handle are copied as a unit. These declare the
// memory they touch by address and leave the width open.
""")
w(reader("cil_array_length", "cil.array.length", ["value"]))
w(reader("cil_value_load", "cil.value.load", ["address", "value"], out="value unknown"))
w(reader("cil_virtual_method_address", "cil.virtual.method.address", ["value", "value"], out="value unknown"))
w(writer("cil_value_store", "cil.value.store", ["address", "value", "value"], "input(1)"))
w(writer("cil_value_init", "cil.value.init", ["address", "value"], ""))
w(writer("cil_value_copy", "cil.value.copy", ["address", "address", "value"], "", extra_read=1))
w(writer("cil_cpblk", "cil.cpblk", ["address", "address", "value"], "", extra_read=1))
w(writer("cil_initblk", "cil.initblk", ["address", "value", "value"], "input(1)"))

def allocator(name, ident, inputs):
    ins = ", ".join(inputs)
    return f"""
opaque intrinsic {name} {{
    identity: "{ident}";
    revision: 0;
    reason: missing_semantic_model;
    inputs: ({ins});
    outputs: (value unknown);
    registers: ();
    memory: unknown;
    faults: unknown;
    control: fall_through;
    choices: none;
    volatile: true;
    fidelity: {{
        coverage: opaque_dataflow;
        determinism: unknown;
        choice_kinds: (none);
        facets: (external, memory, faults, ordering);
        approximation: unknown;
        evidence: (none);
        reasons: (opaque_primitive, missing_architectural_state, missing_fault_detail);
    }};
}}
"""
w("""
// ── allocation ──────────────────────────────────────────────────────────────
//
// The managed heap allocator and `localloc` hand back fresh storage whose
// address nothing in the program determines.
""")
w(allocator("cil_newarr", "cil.newarr", ["value", "value"]))
w(allocator("cil_box", "cil.box", ["value", "value"]))
w(allocator("cil_localloc", "cil.localloc", ["value"]))
w(allocator("cil_arglist", "cil.arglist", []))

# -- kinds ------------------------------------------------------------------
KINDS = ["I1", "U1", "I2", "U2", "I32", "I64", "R4", "R8", "REF32", "REF64", "VT"]

def mem_bits(kind, ptr=None):
    return {"I1": 8, "U1": 8, "I2": 16, "U2": 16, "I32": 32, "I64": 64, "R4": 32, "R8": 64,
            "REF32": 32, "REF64": 64}[kind]

def stack_bits(kind):
    return {"I1": 32, "U1": 32, "I2": 32, "U2": 32, "I32": 32, "I64": 64, "R4": 64, "R8": 64,
            "REF32": 32, "REF64": 64}[kind]

def widen(kind, src, dst_name):
    """Statements turning a loaded `src` of mem width into stack `dst_name`."""
    sb = stack_bits(kind)
    if kind in ("I1", "I2"):
        return f"    let {dst_name} = sext({src}) : bits<{sb}>;"
    if kind in ("U1", "U2"):
        return f"    let {dst_name} = zext({src}) : bits<{sb}>;"
    if kind == "R4":
        return f"    let {dst_name} = fp_convert({src}) from bits<32> to bits<64>;"
    return f"    let {dst_name} = snapshot({src}) : bits<{sb}>;"

def narrow(kind, src, dst_name):
    """Statements turning a stack `src` into the memory width."""
    mb = mem_bits(kind)
    if kind in ("I1", "U1", "I2", "U2"):
        return f"    let {dst_name} = trunc({src}) : bits<{mb}>;"
    if kind == "R4":
        return f"    let {dst_name} = fp_convert_ex({src}) from bits<64> to bits<32> round(static nearest);"
    return f"    let {dst_name} = snapshot({src}) : bits<{mb}>;"

NULL_CHECK = """    let null = const 0 : bits<addr_width>;
    let is_null = cmp eq({ptr}, null);
    fault CIL_NULL_REFERENCE when is_null;"""

w("""
// ── indirect loads and stores (III.3.42, III.3.62, III.4.13, III.4.29) ──────
//
// Operands: load [result, address, memory]; store [memory, address, value].
// A null address raises NullReferenceException, as the runtime does for the
// access violation it turns into one. Narrow integers widen to `int32` by
// their signedness; `float32` widens to `F`; stores narrow back. A value
// type is an opaque handle on the stack and moves as a unit.
""")
def load_through(tname, kind, addr_op=1, extra="", vol=False):
    contract = " volatile acquire" if vol else ""
    if kind == "VT":
        body = f"""    let address = read operand {addr_op} : bits<addr_width>;
{NULL_CHECK.format(ptr="address")}
{extra}    let token = const imm_of_operand({addr_op + 2}) : bits<32>;
    opaque (value) = cil_value_load(address, token) : bits<operand_width(0)>;"""
    else:
        body = f"""    let address = read operand {addr_op} : bits<addr_width>;
{NULL_CHECK.format(ptr="address")}
{extra}    let raw = load(address) : bits<{mem_bits(kind)}>{contract};
{widen(kind, "raw", "value")}"""
    return f"""
template {tname}() {{
{body}
    write operand 0 <- value;
    finish fallthrough;
}}
"""

def store_through(tname, kind, addr_op=1, value_op=2, token_op=3, vol=False):
    contract = " volatile release" if vol else ""
    if kind == "VT":
        body = f"""    let address = read operand {addr_op} : bits<addr_width>;
    let value = read operand {value_op} : bits<operand_width({value_op})>;
{NULL_CHECK.format(ptr="address")}
    let token = const imm_of_operand({token_op}) : bits<32>;
    opaque () = cil_value_store(address, value, token) : bits<1>;"""
    else:
        body = f"""    let address = read operand {addr_op} : bits<addr_width>;
    let value = read operand {value_op} : bits<{stack_bits(kind)}>;
{NULL_CHECK.format(ptr="address")}
{narrow(kind, "value", "narrow")}
    store(address, narrow){contract};"""
    return f"""
template {tname}() {{
{body}
    finish fallthrough;
}}
"""

# A `volatile.`-prefixed access is volatile with acquire (load) or release
# (store) ordering, ECMA-335 I.12.6.7. A value-type move through the opaque
# `cil.value.*` intrinsics carries no such contract yet.
for kind in KINDS:
    for vol in ("", "_VOL"):
        v = vol == "_VOL"
        suffix = vol.lower()
        if kind != "VT":
            w(load_through(f"ldind_{kind.lower()}{suffix}", kind, vol=v))
            w(store_through(f"stind_{kind.lower()}{suffix}", kind, vol=v))
            w(f'program LDIND_{kind}{vol} route "LDIND_{kind}{vol}" = ldind_{kind.lower()}{suffix}();\n')
            w(f'program STIND_{kind}{vol} route "STIND_{kind}{vol}" = stind_{kind.lower()}{suffix}();\n')
        w(load_through(f"ldobj_{kind.lower()}{suffix}", kind, vol=v))
        w(store_through(f"stobj_{kind.lower()}{suffix}", kind, vol=v))
        w(f'program LDOBJ_{kind}{vol} route "LDOBJ_{kind}{vol}" = ldobj_{kind.lower()}{suffix}();\n')
        w(f'program STOBJ_{kind}{vol} route "STOBJ_{kind}{vol}" = stobj_{kind.lower()}{suffix}();\n')

w("""
// `cpobj` copies one value between two addresses; `initobj` zeroes one.
// Operands: cpobj [destination, source, token]; initobj [address, token].
""")
for kind in KINDS:
    if kind == "VT":
        w(f"""
template cpobj_vt() {{
    let destination = read operand 0 : bits<addr_width>;
    let source = read operand 1 : bits<addr_width>;
{NULL_CHECK.format(ptr="destination")}
    let source_null = cmp eq(source, null);
    fault CIL_NULL_REFERENCE when source_null;
    let token = const imm_of_operand(2) : bits<32>;
    opaque () = cil_value_copy(destination, source, token) : bits<1>;
    finish fallthrough;
}}

template initobj_vt() {{
    let address = read operand 0 : bits<addr_width>;
{NULL_CHECK.format(ptr="address")}
    let token = const imm_of_operand(1) : bits<32>;
    opaque () = cil_value_init(address, token) : bits<1>;
    finish fallthrough;
}}
""")
    else:
        mb = mem_bits(kind)
        w(f"""
template cpobj_{kind.lower()}() {{
    let destination = read operand 0 : bits<addr_width>;
    let source = read operand 1 : bits<addr_width>;
{NULL_CHECK.format(ptr="destination")}
    let source_null = cmp eq(source, null);
    fault CIL_NULL_REFERENCE when source_null;
    let value = load(source) : bits<{mb}>;
    store(destination, value);
    finish fallthrough;
}}

template initobj_{kind.lower()}() {{
    let address = read operand 0 : bits<addr_width>;
{NULL_CHECK.format(ptr="address")}
    let zero = const 0 : bits<{mb}>;
    store(address, zero);
    finish fallthrough;
}}
""")
    w(f'program CPOBJ_{kind} route "CPOBJ_{kind}" = cpobj_{kind.lower()}();\n')
    w(f'program INITOBJ_{kind} route "INITOBJ_{kind}" = initobj_{kind.lower()}();\n')

w("""
// ── instance and static fields (III.4.10, III.4.11, III.4.28, III.4.14, III.4.15, III.4.30) ──
//
// Operands: ldfld/ldflda [result, object, token]; stfld [object, value, token];
// ldsfld/ldsflda [result, token]; stsfld [value, token]. The field lives at
// `object + cil.field.offset(token)`; a static at `cil.static.address(token)`.
// `LDFLDV` reads a field of a value type carried on the stack as a handle.
// A static access may run the type's initializer; that call is not modeled.
""")
FIELD_ADDR = """    let object = read operand {obj} : bits<addr_width>;
{null}
    let token = const imm_of_operand({tok}) : bits<32>;
    opaque (offset) = cil_field_offset(token) : bits<addr_width>;
    let address = binop add(object, offset) : bits<addr_width>;"""
STATIC_ADDR = """    let token = const imm_of_operand({tok}) : bits<32>;
    opaque (address) = cil_static_address(token) : bits<addr_width>;"""

def field_load(tname, addr_stmts, kind, tok, vol=False):
    contract = " volatile acquire" if vol else ""
    if kind == "VT":
        tail = f"""    opaque (value) = cil_value_load(address, token) : bits<operand_width(0)>;"""
    else:
        tail = f"""    let raw = load(address) : bits<{mem_bits(kind)}>{contract};
{widen(kind, "raw", "value")}"""
    return f"""
template {tname}() {{
{addr_stmts}
{tail}
    write operand 0 <- value;
    finish fallthrough;
}}
"""

def field_store(tname, addr_stmts, kind, value_op, vol=False):
    contract = " volatile release" if vol else ""
    if kind == "VT":
        tail = f"""    let value = read operand {value_op} : bits<operand_width({value_op})>;
    opaque () = cil_value_store(address, value, token) : bits<1>;"""
    else:
        tail = f"""    let value = read operand {value_op} : bits<{stack_bits(kind)}>;
{narrow(kind, "value", "narrow")}
    store(address, narrow){contract};"""
    return f"""
template {tname}() {{
{addr_stmts}
{tail}
    finish fallthrough;
}}
"""

for kind in KINDS:
    ldfld_addr = FIELD_ADDR.format(obj=1, null=NULL_CHECK.format(ptr="object"), tok=2)
    stfld_addr = FIELD_ADDR.format(obj=0, null=NULL_CHECK.format(ptr="object"), tok=2)
    for vol in ("", "_VOL"):
        v = vol == "_VOL"
        suffix = vol.lower()
        w(field_load(f"ldfld_{kind.lower()}{suffix}", ldfld_addr, kind, 2, vol=v))
        w(field_store(f"stfld_{kind.lower()}{suffix}", stfld_addr, kind, 1, vol=v))
        w(field_load(f"ldsfld_{kind.lower()}{suffix}", STATIC_ADDR.format(tok=1), kind, 1, vol=v))
        w(field_store(f"stsfld_{kind.lower()}{suffix}", STATIC_ADDR.format(tok=1), kind, 0, vol=v))
    sb = "operand_width(0)"
    w(f"""
template ldfldv_{kind.lower()}() {{
    let handle = read operand 1 : bits<operand_width(1)>;
    let token = const imm_of_operand(2) : bits<32>;
    opaque (value) = cil_value_field(handle, token) : bits<operand_width(0)>;
    write operand 0 <- value;
    finish fallthrough;
}}
""")
    for vol in ("", "_VOL"):
        suffix = vol.lower()
        w(f'program LDFLD_{kind}{vol} route "LDFLD_{kind}{vol}" = ldfld_{kind.lower()}{suffix}();\n')
        w(f'program STFLD_{kind}{vol} route "STFLD_{kind}{vol}" = stfld_{kind.lower()}{suffix}();\n')
        w(f'program LDSFLD_{kind}{vol} route "LDSFLD_{kind}{vol}" = ldsfld_{kind.lower()}{suffix}();\n')
        w(f'program STSFLD_{kind}{vol} route "STSFLD_{kind}{vol}" = stsfld_{kind.lower()}{suffix}();\n')
    w(f'program LDFLDV_{kind} route "LDFLDV_{kind}" = ldfldv_{kind.lower()}();\n')

w(f"""
template ldflda() {{
{FIELD_ADDR.format(obj=1, null=NULL_CHECK.format(ptr="object"), tok=2)}
    write operand 0 <- address;
    finish fallthrough;
}}

template ldsflda() {{
{STATIC_ADDR.format(tok=1)}
    write operand 0 <- address;
    finish fallthrough;
}}

program LDFLDA route "LDFLDA" = ldflda();
program LDSFLDA route "LDSFLDA" = ldsflda();
""")

w("""
// ── arrays (III.4.8, III.4.9, III.4.20, III.4.26, III.4.33) ─────────────────
//
// Operands: ldelem/ldelema [result, array, index, token];
// stelem [array, index, value, token]; ldlen [result, array];
// newarr [result, length, token]. An element is at
// `array + cil.array.data_offset(token) + index * size`, after the null and
// bounds checks the specification requires. The index may be `int32` or
// `native int`; a negative `int32` sign-extends and fails the unsigned
// bounds test, as it must.
""")
ARRAY_PRELUDE = """    let array = read operand {arr} : bits<addr_width>;
{null}
    let index_raw = read operand {idx} : bits<operand_width({idx})>;
    let index = vec_resize signed(index_raw) from(operand_width({idx})) lanes(addr_width, 1);
    opaque (length) = cil_array_length(array) : bits<addr_width>;
    let out_of_range = cmp uge(index, length);
    fault CIL_INDEX_OUT_OF_RANGE when out_of_range;
    let token = const imm_of_operand({tok}) : bits<32>;
    opaque (base) = cil_array_data_offset(token) : bits<addr_width>;
    let data = binop add(array, base) : bits<addr_width>;"""

def elem_address(kind, arr, idx, tok):
    prelude = ARRAY_PRELUDE.format(arr=arr, null=NULL_CHECK.format(ptr="array"), idx=idx, tok=tok)
    if kind == "VT":
        return prelude + """
    opaque (size) = cil_type_size(token) : bits<addr_width>;
    let scaled = binop mul(index, size) : bits<addr_width>;
    let address = binop add(data, scaled) : bits<addr_width>;"""
    size = mem_bits(kind) // 8
    return prelude + f"""
    let size = const {size} : bits<addr_width>;
    let scaled = binop mul(index, size) : bits<addr_width>;
    let address = binop add(data, scaled) : bits<addr_width>;"""

for kind in KINDS:
    addr = elem_address(kind, 1, 2, 3)
    if kind == "VT":
        tail = "    opaque (value) = cil_value_load(address, token) : bits<operand_width(0)>;"
    else:
        tail = f"""    let raw = load(address) : bits<{mem_bits(kind)}>;
{widen(kind, "raw", "value")}"""
    w(f"""
template ldelem_{kind.lower()}() {{
{addr}
{tail}
    write operand 0 <- value;
    finish fallthrough;
}}
""")
    addr = elem_address(kind, 0, 1, 3)
    if kind == "VT":
        tail = """    let value = read operand 2 : bits<operand_width(2)>;
    opaque () = cil_value_store(address, value, token) : bits<1>;"""
    elif kind.startswith("REF"):
        tail = f"""    let value = read operand 2 : bits<{stack_bits(kind)}>;
    opaque (compatible) = cil_array_store_check(array, value) : bits<1>;
    let mismatch = unop not(compatible) : bits<1>;
    fault CIL_ARRAY_TYPE_MISMATCH when mismatch;
    store(address, value);"""
    else:
        tail = f"""    let value = read operand 2 : bits<{stack_bits(kind)}>;
{narrow(kind, "value", "narrow")}
    store(address, narrow);"""
    w(f"""
template stelem_{kind.lower()}() {{
{addr}
{tail}
    finish fallthrough;
}}
""")
    w(f'program LDELEM_{kind} route "LDELEM_{kind}" = ldelem_{kind.lower()}();\n')
    w(f'program STELEM_{kind} route "STELEM_{kind}" = stelem_{kind.lower()}();\n')

w(f"""
template ldelema() {{
{elem_address("VT", 1, 2, 3)}
    write operand 0 <- address;
    finish fallthrough;
}}

template ldlen() {{
    let array = read operand 1 : bits<addr_width>;
{NULL_CHECK.format(ptr="array")}
    opaque (length) = cil_array_length(array) : bits<addr_width>;
    write operand 0 <- length;
    finish fallthrough;
}}

// A negative length is an OverflowException (III.4.20).
template newarr() {{
    let length_raw = read operand 1 : bits<operand_width(1)>;
    let length = vec_resize signed(length_raw) from(operand_width(1)) lanes(addr_width, 1);
    let zero = const 0 : bits<addr_width>;
    let negative = cmp slt(length, zero);
    fault CIL_OVERFLOW when negative;
    let token = const imm_of_operand(2) : bits<32>;
    opaque (array) = cil_newarr(length, token) : bits<addr_width>;
    write operand 0 <- array;
    finish fallthrough;
}}

program LDELEMA route "LDELEMA" = ldelema();
program LDLEN route "LDLEN" = ldlen();
program NEWARR route "NEWARR" = newarr();
""")

w("""
// ── address-taken arguments and locals ──────────────────────────────────────
//
// A slot whose address is taken lives in frame memory at
// `cil.frame.base(method) + offset`, where the decoder assigned the offset.
// Operands: load [result, offset, method]; store [value, offset, method];
// address [result, offset, method]. Loads and stores widen and narrow
// exactly as the register slots do.
""")
FRAME_ADDR = """    let offset = const imm_of_operand({off}) : bits<addr_width>;
    let method = const imm_of_operand({meth}) : bits<32>;
    opaque (base) = cil_frame_base(method) : bits<addr_width>;
    let address = binop add(base, offset) : bits<addr_width>;"""
FRAME_LOADS = {
    "32": ("32", "    let value = snapshot(raw) : bits<32>;"),
    "64": ("64", "    let value = snapshot(raw) : bits<64>;"),
    "F": ("64", "    let value = snapshot(raw) : bits<64>;"),
    "S8": ("8", "    let value = sext(raw) : bits<32>;"),
    "U8": ("8", "    let value = zext(raw) : bits<32>;"),
    "S16": ("16", "    let value = sext(raw) : bits<32>;"),
    "U16": ("16", "    let value = zext(raw) : bits<32>;"),
    "F32": ("32", "    let value = fp_convert(raw) from bits<32> to bits<64>;"),
}
for name, (mb, widen_stmt) in FRAME_LOADS.items():
    w(f"""
template ldframe_{name.lower()}() {{
{FRAME_ADDR.format(off=1, meth=2)}
    let raw = load(address) : bits<{mb}>;
{widen_stmt}
    write operand 0 <- value;
    finish fallthrough;
}}
program LDFRAME_{name} route "LDFRAME_{name}" = ldframe_{name.lower()}();
""")
FRAME_STORES = {
    "32": ("32", "    let narrow = snapshot(value) : bits<32>;"),
    "64": ("64", "    let narrow = snapshot(value) : bits<64>;"),
    "F": ("64", "    let narrow = snapshot(value) : bits<64>;"),
    "8": ("32", "    let narrow = trunc(value) : bits<8>;"),
    "16": ("32", "    let narrow = trunc(value) : bits<16>;"),
    "F32": ("64", "    let narrow = fp_convert_ex(value) from bits<64> to bits<32> round(static nearest);"),
    "64_SX32": ("32", "    let narrow = sext(value) : bits<64>;"),
}
for name, (sb, narrow_stmt) in FRAME_STORES.items():
    w(f"""
template stframe_{name.lower()}() {{
    let value = read operand 0 : bits<{sb}>;
{FRAME_ADDR.format(off=1, meth=2)}
{narrow_stmt}
    store(address, narrow);
    finish fallthrough;
}}
program STFRAME_{name} route "STFRAME_{name}" = stframe_{name.lower()}();
""")
w(f"""
template frame_addr() {{
{FRAME_ADDR.format(off=1, meth=2)}
    write operand 0 <- address;
    finish fallthrough;
}}
program FRAME_ADDR route "FRAME_ADDR" = frame_addr();
""")

w("""
// ── object model (III.4.1, III.4.3, III.4.6, III.4.16, III.4.17, III.4.18,
//    III.4.19, III.4.24, III.4.25, III.4.30, III.4.31, III.4.32, III.3.31) ──
//
// A cast keeps the reference it tested; the runtime type of an object is
// immutable, so the test is a pure function of the reference and the token.
""")
w("""
template ldstr() {
    let token = const imm_of_operand(1) : bits<32>;
    opaque (value) = cil_string_literal(token) : bits<operand_width(0)>;
    write operand 0 <- value;
    finish fallthrough;
}

template ldtoken() {
    let token = const imm_of_operand(1) : bits<32>;
    opaque (value) = cil_token_handle(token) : bits<operand_width(0)>;
    write operand 0 <- value;
    finish fallthrough;
}

// A method in this module with IL: its code address is the operand.
template ldftn() {
    let value = const imm_of_operand(2) : bits<operand_width(0)>;
    write operand 0 <- value;
    finish fallthrough;
}

template ldftnx() {
    let token = const imm_of_operand(1) : bits<32>;
    opaque (value) = cil_method_address(token) : bits<operand_width(0)>;
    write operand 0 <- value;
    finish fallthrough;
}

template ldvirtftn() {
    let object = read operand 1 : bits<addr_width>;
    let null = const 0 : bits<addr_width>;
    let is_null = cmp eq(object, null);
    fault CIL_NULL_REFERENCE when is_null;
    let token = const imm_of_operand(2) : bits<32>;
    opaque (value) = cil_virtual_method_address(object, token) : bits<operand_width(0)>;
    write operand 0 <- value;
    finish fallthrough;
}

template box() {
    let value = read operand 1 : bits<operand_width(1)>;
    let token = const imm_of_operand(2) : bits<32>;
    opaque (object) = cil_box(value, token) : bits<operand_width(0)>;
    write operand 0 <- object;
    finish fallthrough;
}

fragment unbox_address {
    let object = read operand 1 : bits<addr_width>;
    let null = const 0 : bits<addr_width>;
    let is_null = cmp eq(object, null);
    fault CIL_NULL_REFERENCE when is_null;
    let token = const imm_of_operand(2) : bits<32>;
    opaque (compatible) = cil_is_instance(object, token) : bits<1>;
    let incompatible = unop not(compatible) : bits<1>;
    fault CIL_INVALID_CAST when incompatible;
    opaque (offset) = cil_box_data_offset(token) : bits<addr_width>;
    let address = binop add(object, offset) : bits<addr_width>;
}

template unbox() {
    expand unbox_address;
    write operand 0 <- address;
    finish fallthrough;
}

fragment class_test {
    let object = read operand 1 : bits<addr_width>;
    let null = const 0 : bits<addr_width>;
    let is_null = cmp eq(object, null);
    let token = const imm_of_operand(2) : bits<32>;
    opaque (compatible) = cil_is_instance(object, token) : bits<1>;
}

template castclass() {
    expand class_test;
    let passes = binop or(is_null, compatible) : bits<1>;
    let fails = unop not(passes) : bits<1>;
    fault CIL_INVALID_CAST when fails;
    write operand 0 <- object;
    finish fallthrough;
}

template isinst() {
    expand class_test;
    let value = select(compatible, object, null);
    write operand 0 <- value;
    finish fallthrough;
}

template sizeof_() {
    let token = const imm_of_operand(1) : bits<32>;
    opaque (size) = cil_type_size(token) : bits<32>;
    write operand 0 <- size;
    finish fallthrough;
}

template localloc() {
    let size = read operand 1 : bits<operand_width(1)>;
    opaque (address) = cil_localloc(size) : bits<operand_width(0)>;
    write operand 0 <- address;
    finish fallthrough;
}

template mkrefany() {
    let pointer = read operand 1 : bits<addr_width>;
    let token = const imm_of_operand(2) : bits<32>;
    opaque (value) = cil_mkrefany(pointer, token) : bits<operand_width(0)>;
    write operand 0 <- value;
    finish fallthrough;
}

template refanyval() {
    let reference = read operand 1 : bits<operand_width(1)>;
    let token = const imm_of_operand(2) : bits<32>;
    opaque (value) = cil_refanyval(reference, token) : bits<operand_width(0)>;
    write operand 0 <- value;
    finish fallthrough;
}

template refanytype() {
    let reference = read operand 1 : bits<operand_width(1)>;
    opaque (value) = cil_refanytype(reference) : bits<operand_width(0)>;
    write operand 0 <- value;
    finish fallthrough;
}

template arglist() {
    opaque (value) = cil_arglist() : bits<operand_width(0)>;
    write operand 0 <- value;
    finish fallthrough;
}

template cpblk() {
    let destination = read operand 0 : bits<addr_width>;
    let source = read operand 1 : bits<addr_width>;
    let count = read operand 2 : bits<operand_width(2)>;
    opaque () = cil_cpblk(destination, source, count) : bits<1>;
    finish fallthrough;
}

template initblk() {
    let destination = read operand 0 : bits<addr_width>;
    let value = read operand 1 : bits<operand_width(1)>;
    let count = read operand 2 : bits<operand_width(2)>;
    opaque () = cil_initblk(destination, value, count) : bits<1>;
    finish fallthrough;
}

program LDSTR route "LDSTR" = ldstr();
program LDTOKEN route "LDTOKEN" = ldtoken();
program LDFTN route "LDFTN" = ldftn();
program LDFTNX route "LDFTNX" = ldftnx();
program LDVIRTFTN route "LDVIRTFTN" = ldvirtftn();
program BOX route "BOX" = box();
program UNBOX route "UNBOX" = unbox();
program CASTCLASS route "CASTCLASS" = castclass();
program ISINST route "ISINST" = isinst();
program SIZEOF route "SIZEOF" = sizeof_();
program LOCALLOC route "LOCALLOC" = localloc();
program MKREFANY route "MKREFANY" = mkrefany();
program REFANYVAL route "REFANYVAL" = refanyval();
program REFANYTYPE route "REFANYTYPE" = refanytype();
program ARGLIST route "ARGLIST" = arglist();
program CPBLK route "CPBLK" = cpblk();
program CPBLK_VOL route "CPBLK_VOL" = cpblk();
program INITBLK route "INITBLK" = initblk();
program INITBLK_VOL route "INITBLK_VOL" = initblk();
""")

# `unbox.any`: a reference type is `castclass`; a primitive or value type is
# `unbox` followed by the load.
for kind in KINDS:
    if kind.startswith("REF"):
        w(f"""
template unbox_any_{kind.lower()}() {{
    expand class_test;
    let passes = binop or(is_null, compatible) : bits<1>;
    let fails = unop not(passes) : bits<1>;
    fault CIL_INVALID_CAST when fails;
    write operand 0 <- object;
    finish fallthrough;
}}
""")
    elif kind == "VT":
        w(f"""
template unbox_any_vt() {{
    expand unbox_address;
    opaque (value) = cil_value_load(address, token) : bits<operand_width(0)>;
    write operand 0 <- value;
    finish fallthrough;
}}
""")
    else:
        w(f"""
template unbox_any_{kind.lower()}() {{
    expand unbox_address;
    let raw = load(address) : bits<{mem_bits(kind)}>;
{widen(kind, "raw", "value")}
    write operand 0 <- value;
    finish fallthrough;
}}
""")
    w(f'program UNBOX_ANY_{kind} route "UNBOX_ANY_{kind}" = unbox_any_{kind.lower()}();\n')

open(OUT_OBJECT, "w").write("".join(O))
print("wrote", OUT_SCALAR, OUT_CORE, OUT_OBJECT)
