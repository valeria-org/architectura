import Std

/-!
# Architectura fixed-width words and definedness

This file is the executable semantic foundation used by the proofs for
`archsem-simplify`.  It deliberately depends only on Lean and `Std`.

## Correspondence with `archsem-core`

* `Word w` is Lean's `BitVec w`: its unsigned value is in `[0, 2^w)` and
  arithmetic wraps modulo `2^w`.
* `ValidWidth w` is the admission invariant enforced by
  `ExactBitVec::new`: Architectura accepts exactly widths 1 through 512.
  The definitions below remain total for every Lean `Nat`, but correspondence
  claims use `ValidWidth`.
* A Lean type index makes width mismatch unrepresentable.  Rust reports that
  condition as `BitVecError::WidthMismatch` before exact evaluation.
* `Eval.value` corresponds to `ExactEval::Value`; `Eval.invalid` corresponds
  to `ExactEval::Invalid`.  In particular, a partial operation never invents a
  replacement word for an invalid result.
* Division by zero, signed `INT_MIN / -1`, out-of-range shift/rotate counts,
  non-byte byte-swaps, and out-of-range extracts/inserts/lanes use the same
  validity conditions as `archsem-core/src/bitvec.rs`.  Lean records arbitrary
  precision indices/counts; the Rust diagnostic uses bounded integer fields,
  but the defined/invalid classification is identical for admitted words.
-/

namespace Archsem

/-- Largest exact integer width admitted by `archsem-core`. -/
def maxExactBits : Nat := 512

/-- The width admission condition of `ExactBitVec::new`. -/
def ValidWidth (w : Nat) : Prop := 1 ≤ w ∧ w ≤ maxExactBits

instance (w : Nat) : Decidable (ValidWidth w) := by
  unfold ValidWidth maxExactBits
  infer_instance

@[simp] theorem validWidth_iff {w : Nat} : ValidWidth w ↔ 1 ≤ w ∧ w ≤ 512 := by
  rfl

theorem ValidWidth.positive {w : Nat} (h : ValidWidth w) : 0 < w := by
  rw [validWidth_iff] at h
  omega

theorem ValidWidth.nonzero {w : Nat} (h : ValidWidth w) : w ≠ 0 :=
  Nat.ne_of_gt h.positive

/-- A fixed-width Architectura integer. -/
abbrev Word (w : Nat) := BitVec w

/-- Why an otherwise well-typed exact operation has no value. -/
inductive InvalidReason where
  | divideByZero
  | signedDivisionOverflow
  | shiftCountOutOfRange (width count : Nat)
  | nonByteWidth (width : Nat)
  | extractOutOfRange (offset bits valueBits : Nat)
  | laneOutOfRange (lane elementBits valueBits : Nat)
  deriving DecidableEq, Repr

/-- Exact evaluation with invalidity represented as data. -/
inductive Eval (α : Type u) where
  | value (value : α)
  | invalid (reason : InvalidReason)
  deriving DecidableEq, Repr

namespace Eval

/-- A proposition, rather than a default value, witnessing successful evaluation. -/
def IsDefined : Eval α → Prop
  | .value _ => True
  | .invalid _ => False

/-- The complementary invalidity proposition. -/
def IsInvalid : Eval α → Prop
  | .value _ => False
  | .invalid _ => True

instance (e : Eval α) : Decidable e.IsDefined := by
  cases e <;> unfold IsDefined <;> infer_instance

instance (e : Eval α) : Decidable e.IsInvalid := by
  cases e <;> unfold IsInvalid <;> infer_instance

@[simp] theorem isDefined_value (x : α) : (Eval.value x).IsDefined := trivial

@[simp] theorem not_isDefined_invalid (r : InvalidReason) : ¬(Eval.invalid r : Eval α).IsDefined :=
  id

@[simp] theorem isInvalid_invalid (r : InvalidReason) : (Eval.invalid r : Eval α).IsInvalid :=
  trivial

@[simp] theorem not_isInvalid_value (x : α) : ¬(Eval.value x).IsInvalid := id

theorem isDefined_iff_exists_value (e : Eval α) :
    e.IsDefined ↔ ∃ x, e = .value x := by
  cases e <;> simp [IsDefined]

theorem isInvalid_iff_exists_reason (e : Eval α) :
    e.IsInvalid ↔ ∃ r, e = .invalid r := by
  cases e <;> simp [IsInvalid]

@[simp] theorem isInvalid_iff_not_isDefined (e : Eval α) :
    e.IsInvalid ↔ ¬e.IsDefined := by
  cases e <;> simp [IsDefined, IsInvalid]

/-- Functorial lifting of a total operation; invalidity is preserved verbatim. -/
def map (f : α → β) : Eval α → Eval β
  | .value x => .value (f x)
  | .invalid r => .invalid r

/-- Monadic lifting of a partial operation; invalid inputs are never evaluated. -/
def bind (e : Eval α) (f : α → Eval β) : Eval β :=
  match e with
  | .value x => f x
  | .invalid r => .invalid r

/-- Lift a total binary operation, propagating the left invalid result first. -/
def map₂ (f : α → β → γ) (a : Eval α) (b : Eval β) : Eval γ :=
  a.bind fun x => b.map (f x)

/-- Lift a binary operation which can itself introduce invalidity. -/
def bind₂ (f : α → β → Eval γ) (a : Eval α) (b : Eval β) : Eval γ :=
  a.bind fun x => b.bind (f x)

@[simp] theorem map_value (f : α → β) (x : α) : map f (.value x) = .value (f x) := rfl

@[simp] theorem map_invalid (f : α → β) (r : InvalidReason) :
    map f (.invalid r) = .invalid r := rfl

@[simp] theorem bind_value (f : α → Eval β) (x : α) :
    Eval.bind (Eval.value x) f = f x := rfl

@[simp] theorem bind_invalid (f : α → Eval β) (r : InvalidReason) :
    Eval.bind (Eval.invalid r : Eval α) f = (Eval.invalid r : Eval β) := rfl

@[simp] theorem map₂_value_value (f : α → β → γ) (x : α) (y : β) :
    map₂ f (.value x) (.value y) = .value (f x y) := rfl

@[simp] theorem map₂_invalid_left (f : α → β → γ) (r : InvalidReason) (b : Eval β) :
    map₂ f (.invalid r) b = .invalid r := rfl

@[simp] theorem map₂_invalid_right (f : α → β → γ) (x : α) (r : InvalidReason) :
    map₂ f (.value x) (.invalid r) = .invalid r := rfl

@[simp] theorem bind₂_value_value (f : α → β → Eval γ) (x : α) (y : β) :
    bind₂ f (.value x) (.value y) = f x y := rfl

@[simp] theorem bind₂_invalid_left
    (f : α → β → Eval γ) (r : InvalidReason) (b : Eval β) :
    bind₂ f (.invalid r) b = .invalid r := rfl

@[simp] theorem bind₂_invalid_right
    (f : α → β → Eval γ) (x : α) (r : InvalidReason) :
    bind₂ f (.value x) (.invalid r) = .invalid r := rfl

/-- A total unary operator preserves definedness in both directions. -/
@[simp] theorem isDefined_map (f : α → β) (e : Eval α) :
    (e.map f).IsDefined ↔ e.IsDefined := by
  cases e <;> simp [map, IsDefined]

/-- A lifted total binary operator is defined exactly when both dependencies are. -/
@[simp] theorem isDefined_map₂ (f : α → β → γ) (a : Eval α) (b : Eval β) :
    (map₂ f a b).IsDefined ↔ a.IsDefined ∧ b.IsDefined := by
  cases a <;> cases b <;> simp [map₂, bind, map, IsDefined]

/-- Definedness for a partial unary operator includes the operator's own precondition. -/
theorem isDefined_bind (e : Eval α) (f : α → Eval β) :
    (e.bind f).IsDefined ↔ ∃ x, e = .value x ∧ (f x).IsDefined := by
  cases e <;> simp [bind, IsDefined]

/-- Definedness for a partial binary operator includes both input dependencies. -/
theorem isDefined_bind₂ (f : α → β → Eval γ) (a : Eval α) (b : Eval β) :
    (bind₂ f a b).IsDefined ↔
      ∃ x y, a = .value x ∧ b = .value y ∧ (f x y).IsDefined := by
  cases a <;> cases b <;> simp [bind₂, bind, IsDefined]

end Eval

namespace Word

/-! ## Total word operations -/

def zero : Word w := 0
def one : Word w := 1
def allOnes : Word w := BitVec.allOnes w
def signedMin : Word w := BitVec.intMin w

def add (x y : Word w) : Word w := x + y
def sub (x y : Word w) : Word w := x - y
def mul (x y : Word w) : Word w := x * y
def neg (x : Word w) : Word w := -x
def bitnot (x : Word w) : Word w := ~~~x
def band (x y : Word w) : Word w := x &&& y
def bor (x y : Word w) : Word w := x ||| y
def bxor (x y : Word w) : Word w := x ^^^ y
def andNot (x y : Word w) : Word w := x &&& ~~~y
def orNot (x y : Word w) : Word w := x ||| ~~~y
def xnor (x y : Word w) : Word w := ~~~(x ^^^ y)

/-- Core-vocabulary spelling of `band`. -/
def «and» (x y : Word w) : Word w := band x y

/-- Core-vocabulary spelling of `bor`. -/
def «or» (x y : Word w) : Word w := bor x y

/-- Core-vocabulary spelling of `bxor`. -/
def xor (x y : Word w) : Word w := bxor x y

/-- Core-vocabulary spelling of `bitnot`. -/
def «not» (x : Word w) : Word w := bitnot x

@[simp] theorem add_zero_right (x : Word w) : add x zero = x := by simp [add, zero]
@[simp] theorem add_zero_left (x : Word w) : add zero x = x := by simp [add, zero]
@[simp] theorem sub_zero (x : Word w) : sub x zero = x := by simp [sub, zero]
@[simp] theorem mul_one_right (x : Word w) : mul x one = x := by simp [mul, one]
@[simp] theorem mul_one_left (x : Word w) : mul one x = x := by simp [mul, one]
@[simp] theorem mul_zero_right (x : Word w) : mul x zero = zero := by simp [mul, zero]
@[simp] theorem mul_zero_left (x : Word w) : mul zero x = zero := by simp [mul, zero]

/-! Canonical theorem spellings used by downstream rewrite proofs. -/

@[simp] theorem add_zero (x : Word w) : add x zero = x := add_zero_right x
@[simp] theorem zero_add (x : Word w) : add zero x = x := add_zero_left x
@[simp] theorem mul_one (x : Word w) : mul x one = x := mul_one_right x
@[simp] theorem one_mul (x : Word w) : mul one x = x := mul_one_left x
@[simp] theorem mul_zero (x : Word w) : mul x zero = zero := mul_zero_right x
@[simp] theorem zero_mul (x : Word w) : mul zero x = zero := mul_zero_left x

@[simp] theorem band_allOnes_right (x : Word w) : band x allOnes = x := by
  simp [band, allOnes]

@[simp] theorem band_allOnes_left (x : Word w) : band allOnes x = x := by
  simp [band, allOnes, BitVec.and_comm]

@[simp] theorem band_zero_right (x : Word w) : band x zero = zero := by simp [band, zero]
@[simp] theorem band_zero_left (x : Word w) : band zero x = zero := by
  simp [band, zero, BitVec.and_comm]

@[simp] theorem bor_zero_right (x : Word w) : bor x zero = x := by simp [bor, zero]
@[simp] theorem bor_zero_left (x : Word w) : bor zero x = x := by
  simp [bor, zero, BitVec.or_comm]

@[simp] theorem bor_allOnes_right (x : Word w) : bor x allOnes = allOnes := by
  simp [bor, allOnes]

@[simp] theorem bor_allOnes_left (x : Word w) : bor allOnes x = allOnes := by
  simp [bor, allOnes, BitVec.or_comm]

@[simp] theorem bxor_zero_right (x : Word w) : bxor x zero = x := by simp [bxor, zero]
@[simp] theorem bxor_zero_left (x : Word w) : bxor zero x = x := by
  simp [bxor, zero, BitVec.xor_comm]

@[simp] theorem sub_self (x : Word w) : sub x x = zero := by simp [sub, zero]
@[simp] theorem bxor_self (x : Word w) : bxor x x = zero := by simp [bxor, zero]
@[simp] theorem band_self (x : Word w) : band x x = x := by simp [band]
@[simp] theorem bor_self (x : Word w) : bor x x = x := by simp [bor]
@[simp] theorem andNot_self (x : Word w) : andNot x x = zero := by simp [andNot, zero]
@[simp] theorem orNot_self (x : Word w) : orNot x x = allOnes := by
  simp [orNot, allOnes]

/-- Modular negation is an involution at every width. -/
@[simp] theorem neg_neg (x : Word w) : neg (neg x) = x := by simp [neg]

/-- Fixed-width bitwise complement is an involution at every width. -/
@[simp] theorem bitnot_bitnot (x : Word w) : bitnot (bitnot x) = x := by simp [bitnot]

@[simp] theorem and_all (x : Word w) : «and» x allOnes = x := band_allOnes_right x
@[simp] theorem all_and (x : Word w) : «and» allOnes x = x := band_allOnes_left x
@[simp] theorem and_zero (x : Word w) : «and» x zero = zero := band_zero_right x
@[simp] theorem zero_and (x : Word w) : «and» zero x = zero := band_zero_left x
@[simp] theorem or_zero (x : Word w) : «or» x zero = x := bor_zero_right x
@[simp] theorem zero_or (x : Word w) : «or» zero x = x := bor_zero_left x
@[simp] theorem or_all (x : Word w) : «or» x allOnes = allOnes := bor_allOnes_right x
@[simp] theorem all_or (x : Word w) : «or» allOnes x = allOnes := bor_allOnes_left x
@[simp] theorem xor_zero (x : Word w) : xor x zero = x := bxor_zero_right x
@[simp] theorem zero_xor (x : Word w) : xor zero x = x := bxor_zero_left x
@[simp] theorem and_self (x : Word w) : «and» x x = x := band_self x
@[simp] theorem or_self (x : Word w) : «or» x x = x := bor_self x
@[simp] theorem xor_self (x : Word w) : xor x x = zero := bxor_self x
@[simp] theorem not_not (x : Word w) : «not» («not» x) = x := bitnot_bitnot x

@[simp] theorem band_complement (x : Word w) : band x (bitnot x) = zero := by
  simp [band, bitnot, zero]

@[simp] theorem bor_complement (x : Word w) : bor x (bitnot x) = allOnes := by
  simp [bor, bitnot, allOnes]

@[simp] theorem bxor_complement (x : Word w) :
    bxor x (bitnot x) = (allOnes : Word w) := by
  rw [bxor, bitnot, BitVec.not_def, BitVec.xor_comm (BitVec.allOnes w) x,
    ← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
  rfl

/-- `(x + y) - y = x` in the ring modulo `2^w`. -/
@[simp] theorem add_sub_cancel (x y : Word w) : sub (add x y) y = x := by
  exact BitVec.add_sub_cancel x y

/-- `(x + y) - x = y`, the commuted affine cancellation law. -/
@[simp] theorem add_sub_cancel_left (x y : Word w) : sub (add x y) x = y := by
  rw [add, BitVec.add_comm]
  exact BitVec.add_sub_cancel y x

/-- `(x - y) + y = x` in the ring modulo `2^w`. -/
@[simp] theorem sub_add_cancel (x y : Word w) : add (sub x y) y = x := by
  exact BitVec.sub_add_cancel x y

/-- `x + (-y)` is the canonical modular subtraction. -/
theorem add_neg_eq_sub (x y : Word w) : add x (neg y) = sub x y := by
  exact (BitVec.sub_eq_add_neg x y).symm

/-- `0 - x` is the canonical modular negation. -/
theorem zero_sub_eq_neg (x : Word w) : sub zero x = neg x := by
  rfl

/-- Multiplication by the all-ones word is modular negation. -/
theorem mul_allOnes (x : Word w) : mul x allOnes = neg x := by
  simp [mul, allOnes, neg, ← BitVec.neg_one_eq_allOnes]

/-! ## Partial operations on defined operands -/

/-- Unsigned division, invalid exactly when the divisor is zero. -/
def udiv (x y : Word w) : Eval (Word w) :=
  if y = zero then .invalid .divideByZero else .value (x / y)

/-- Unsigned remainder, invalid exactly when the divisor is zero. -/
def urem (x y : Word w) : Eval (Word w) :=
  if y = zero then .invalid .divideByZero else .value (x % y)

/-- Signed truncating division with Architectura's explicit overflow case. -/
def sdiv (x y : Word w) : Eval (Word w) :=
  if y = zero then
    .invalid .divideByZero
  else if x = signedMin ∧ y = allOnes then
    .invalid .signedDivisionOverflow
  else
    .value (BitVec.sdiv x y)

/-- Signed truncating remainder; Architectura classifies `INT_MIN % -1` invalid too. -/
def srem (x y : Word w) : Eval (Word w) :=
  if y = zero then
    .invalid .divideByZero
  else if x = signedMin ∧ y = allOnes then
    .invalid .signedDivisionOverflow
  else
    .value (BitVec.srem x y)

def shl (x count : Word w) : Eval (Word w) :=
  if count.toNat < w then .value (x <<< count.toNat)
  else .invalid (.shiftCountOutOfRange w count.toNat)

def lshr (x count : Word w) : Eval (Word w) :=
  if count.toNat < w then .value (x >>> count.toNat)
  else .invalid (.shiftCountOutOfRange w count.toNat)

def ashr (x count : Word w) : Eval (Word w) :=
  if count.toNat < w then .value (x.sshiftRight count.toNat)
  else .invalid (.shiftCountOutOfRange w count.toNat)

def rol (x count : Word w) : Eval (Word w) :=
  if count.toNat < w then .value (x.rotateLeft count.toNat)
  else .invalid (.shiftCountOutOfRange w count.toNat)

def ror (x count : Word w) : Eval (Word w) :=
  if count.toNat < w then .value (x.rotateRight count.toNat)
  else .invalid (.shiftCountOutOfRange w count.toNat)

/-- Natural-number byte reversal used after the byte-width guard succeeds. -/
def byteSwapNat (bytes value : Nat) : Nat :=
  (List.range bytes).foldl
    (fun out i =>
      out + ((value / 2 ^ (8 * i)) % 256) * 2 ^ (8 * (bytes - 1 - i)))
    0

def byteSwap (x : Word w) : Word w :=
  BitVec.ofNat w (byteSwapNat (w / 8) x.toNat)

/-- Byte reversal is invalid for widths not divisible by eight. -/
def bswap (x : Word w) : Eval (Word w) :=
  if w % 8 = 0 then .value (byteSwap x)
  else .invalid (.nonByteWidth w)

/-- Extract `bits` low-endian bits starting at `offset`. -/
def extract (x : Word w) (offset bits : Nat) : Eval (Word bits) :=
  if offset + bits ≤ w then .value (x.extractLsb' offset bits)
  else .invalid (.extractOutOfRange offset bits w)

/-- Insert `value` at `offset`, preserving all disjoint bits of `x`. -/
def insert (x : Word w) (offset : Nat) (value : Word bits) : Eval (Word w) :=
  if offset + bits ≤ w then
    let mask : Word w := (BitVec.allOnes bits).setWidth w <<< offset
    let placed : Word w := value.setWidth w <<< offset
    .value ((x &&& ~~~mask) ||| placed)
  else
    .invalid (.extractOutOfRange offset bits w)

/-- Extract a zero-based fixed-width lane. -/
def extractLane (x : Word w) (lane elementBits : Nat) : Eval (Word elementBits) :=
  if lane * elementBits + elementBits ≤ w then
    .value (x.extractLsb' (lane * elementBits) elementBits)
  else
    .invalid (.laneOutOfRange lane elementBits w)

@[simp] theorem isDefined_udiv {x y : Word w} :
    (udiv x y).IsDefined ↔ y ≠ zero := by
  by_cases h : y = zero <;> simp [udiv, h, Eval.IsDefined]

@[simp] theorem isDefined_urem {x y : Word w} :
    (urem x y).IsDefined ↔ y ≠ zero := by
  by_cases h : y = zero <;> simp [urem, h, Eval.IsDefined]

@[simp] theorem isDefined_sdiv {x y : Word w} :
    (sdiv x y).IsDefined ↔ y ≠ zero ∧ ¬(x = signedMin ∧ y = allOnes) := by
  by_cases hz : y = zero
  · simp [sdiv, hz, Eval.IsDefined]
  · by_cases ho : x = signedMin ∧ y = allOnes
    · rcases ho with ⟨hx, hy⟩
      subst x
      subst y
      simp [sdiv, hz, Eval.IsDefined]
    · simp [sdiv, hz, ho, Eval.IsDefined]

@[simp] theorem isDefined_srem {x y : Word w} :
    (srem x y).IsDefined ↔ y ≠ zero ∧ ¬(x = signedMin ∧ y = allOnes) := by
  by_cases hz : y = zero
  · simp [srem, hz, Eval.IsDefined]
  · by_cases ho : x = signedMin ∧ y = allOnes
    · rcases ho with ⟨hx, hy⟩
      subst x
      subst y
      simp [srem, hz, Eval.IsDefined]
    · simp [srem, hz, ho, Eval.IsDefined]

@[simp] theorem isDefined_shl {x count : Word w} :
    (shl x count).IsDefined ↔ count.toNat < w := by
  by_cases h : count.toNat < w <;> simp [shl, h, Eval.IsDefined]

@[simp] theorem isDefined_lshr {x count : Word w} :
    (lshr x count).IsDefined ↔ count.toNat < w := by
  by_cases h : count.toNat < w <;> simp [lshr, h, Eval.IsDefined]

@[simp] theorem isDefined_ashr {x count : Word w} :
    (ashr x count).IsDefined ↔ count.toNat < w := by
  by_cases h : count.toNat < w <;> simp [ashr, h, Eval.IsDefined]

@[simp] theorem isDefined_rol {x count : Word w} :
    (rol x count).IsDefined ↔ count.toNat < w := by
  by_cases h : count.toNat < w <;> simp [rol, h, Eval.IsDefined]

@[simp] theorem isDefined_ror {x count : Word w} :
    (ror x count).IsDefined ↔ count.toNat < w := by
  by_cases h : count.toNat < w <;> simp [ror, h, Eval.IsDefined]

@[simp] theorem isDefined_bswap {x : Word w} :
    (bswap x).IsDefined ↔ w % 8 = 0 := by
  by_cases h : w % 8 = 0 <;> simp [bswap, h, Eval.IsDefined]

@[simp] theorem isDefined_extract {x : Word w} {offset bits : Nat} :
    (extract x offset bits).IsDefined ↔ offset + bits ≤ w := by
  by_cases h : offset + bits ≤ w <;> simp [extract, h, Eval.IsDefined]

@[simp] theorem isDefined_insert {x : Word w} {offset : Nat} {value : Word bits} :
    (insert x offset value).IsDefined ↔ offset + bits ≤ w := by
  by_cases h : offset + bits ≤ w <;> simp [insert, h, Eval.IsDefined]

@[simp] theorem isDefined_extractLane {x : Word w} {lane elementBits : Nat} :
    (extractLane x lane elementBits).IsDefined ↔
      lane * elementBits + elementBits ≤ w := by
  by_cases h : lane * elementBits + elementBits ≤ w <;>
    simp [extractLane, h, Eval.IsDefined]

/-- Every checked shift/rotate by zero is defined at an admitted width. -/
@[simp] theorem shl_zero (x : Word w) (hw : 0 < w) : shl x zero = .value x := by
  simp [shl, zero, hw]

@[simp] theorem lshr_zero (x : Word w) (hw : 0 < w) : lshr x zero = .value x := by
  simp [lshr, zero, hw]

@[simp] theorem ashr_zero (x : Word w) (hw : 0 < w) : ashr x zero = .value x := by
  simp [ashr, zero, hw]

@[simp] theorem rol_zero (x : Word w) (hw : 0 < w) : rol x zero = .value x := by
  have hz : (zero : Word w).toNat = 0 := by simp [zero]
  rw [rol, hz, if_pos hw]
  congr 1
  unfold BitVec.rotateLeft
  rw [Nat.zero_mod]
  unfold BitVec.rotateLeftAux
  rw [BitVec.shiftLeft_zero, Nat.sub_zero, BitVec.ushiftRight_eq_zero (by omega)]
  simp

@[simp] theorem ror_zero (x : Word w) (hw : 0 < w) : ror x zero = .value x := by
  simp [ror, zero, hw, BitVec.rotateRight, BitVec.rotateRightAux]

@[simp] theorem udiv_one (x : Word w) (hw : 0 < w) : udiv x one = .value x := by
  have hn : w ≠ 0 := Nat.ne_of_gt hw
  simp [udiv, one, zero, hn]

@[simp] theorem urem_one (x : Word w) (hw : 0 < w) : urem x one = .value zero := by
  have hn : w ≠ 0 := Nat.ne_of_gt hw
  simp [urem, one, zero, hn]

/-! ## Evaluation of operation DAG dependencies -/

def evalAdd (x y : Eval (Word w)) : Eval (Word w) := Eval.map₂ add x y
def evalSub (x y : Eval (Word w)) : Eval (Word w) := Eval.map₂ sub x y
def evalMul (x y : Eval (Word w)) : Eval (Word w) := Eval.map₂ mul x y
def evalNeg (x : Eval (Word w)) : Eval (Word w) := x.map neg
def evalBitnot (x : Eval (Word w)) : Eval (Word w) := x.map bitnot
def evalBand (x y : Eval (Word w)) : Eval (Word w) := Eval.map₂ band x y
def evalBor (x y : Eval (Word w)) : Eval (Word w) := Eval.map₂ bor x y
def evalBxor (x y : Eval (Word w)) : Eval (Word w) := Eval.map₂ bxor x y

def evalUDiv (x y : Eval (Word w)) : Eval (Word w) := Eval.bind₂ udiv x y
def evalURem (x y : Eval (Word w)) : Eval (Word w) := Eval.bind₂ urem x y
def evalSDiv (x y : Eval (Word w)) : Eval (Word w) := Eval.bind₂ sdiv x y
def evalSRem (x y : Eval (Word w)) : Eval (Word w) := Eval.bind₂ srem x y
def evalShl (x y : Eval (Word w)) : Eval (Word w) := Eval.bind₂ shl x y
def evalLshr (x y : Eval (Word w)) : Eval (Word w) := Eval.bind₂ lshr x y
def evalAshr (x y : Eval (Word w)) : Eval (Word w) := Eval.bind₂ ashr x y
def evalRol (x y : Eval (Word w)) : Eval (Word w) := Eval.bind₂ rol x y
def evalRor (x y : Eval (Word w)) : Eval (Word w) := Eval.bind₂ ror x y

@[simp] theorem isDefined_evalAdd (x y : Eval (Word w)) :
    (evalAdd x y).IsDefined ↔ x.IsDefined ∧ y.IsDefined := Eval.isDefined_map₂ _ _ _

@[simp] theorem isDefined_evalSub (x y : Eval (Word w)) :
    (evalSub x y).IsDefined ↔ x.IsDefined ∧ y.IsDefined := Eval.isDefined_map₂ _ _ _

@[simp] theorem isDefined_evalMul (x y : Eval (Word w)) :
    (evalMul x y).IsDefined ↔ x.IsDefined ∧ y.IsDefined := Eval.isDefined_map₂ _ _ _

@[simp] theorem isDefined_evalNeg (x : Eval (Word w)) :
    (evalNeg x).IsDefined ↔ x.IsDefined := Eval.isDefined_map _ _

@[simp] theorem isDefined_evalBitnot (x : Eval (Word w)) :
    (evalBitnot x).IsDefined ↔ x.IsDefined := Eval.isDefined_map _ _

/-! The next lemmas expose the exact side conditions used by simplification.
Identity rewrites preserve an invalid dependency; annihilator and cancellation
rewrites may erase one, so those lemmas require that dependency to be defined. -/

@[simp] theorem evalAdd_zero_right (x : Eval (Word w)) :
    evalAdd x (.value zero) = x := by
  cases x <;> simp [evalAdd, Eval.map₂]

@[simp] theorem evalAdd_zero_left (x : Eval (Word w)) :
    evalAdd (.value zero) x = x := by
  cases x <;> simp [evalAdd, Eval.map₂]

@[simp] theorem evalSub_zero (x : Eval (Word w)) :
    evalSub x (.value zero) = x := by
  cases x <;> simp [evalSub, Eval.map₂]

@[simp] theorem evalMul_one_right (x : Eval (Word w)) :
    evalMul x (.value one) = x := by
  cases x <;> simp [evalMul, Eval.map₂]

@[simp] theorem evalMul_one_left (x : Eval (Word w)) :
    evalMul (.value one) x = x := by
  cases x <;> simp [evalMul, Eval.map₂]

theorem evalMul_zero_right (x : Eval (Word w)) (hx : x.IsDefined) :
    evalMul x (.value zero) = .value zero := by
  cases x <;> simp_all [evalMul, Eval.map₂, Eval.IsDefined]

theorem evalMul_zero_left (x : Eval (Word w)) (hx : x.IsDefined) :
    evalMul (.value zero) x = .value zero := by
  cases x <;> simp_all [evalMul, Eval.map₂, Eval.IsDefined]

/-- Double modular negation preserves both values and invalid reasons. -/
@[simp] theorem evalNeg_evalNeg (x : Eval (Word w)) : evalNeg (evalNeg x) = x := by
  cases x <;> simp [evalNeg]

/-- Double complement preserves both values and invalid reasons. -/
@[simp] theorem evalBitnot_evalBitnot (x : Eval (Word w)) :
    evalBitnot (evalBitnot x) = x := by
  cases x <;> simp [evalBitnot]

/-- Cancellation is sound when the erased right-hand dependency is defined. -/
theorem evalAdd_sub_cancel (x y : Eval (Word w)) (hy : y.IsDefined) :
    evalSub (evalAdd x y) y = x := by
  cases x <;> cases y <;> simp_all [evalAdd, evalSub, Eval.map₂, Eval.IsDefined]

/-- The dual cancellation is sound under the same dependency side condition. -/
theorem evalSub_add_cancel (x y : Eval (Word w)) (hy : y.IsDefined) :
    evalAdd (evalSub x y) y = x := by
  cases x <;> cases y <;> simp_all [evalAdd, evalSub, Eval.map₂, Eval.IsDefined]

theorem evalSub_self (x : Eval (Word w)) (hx : x.IsDefined) :
    evalSub x x = .value zero := by
  cases x <;> simp_all [evalSub, Eval.map₂, Eval.IsDefined]

theorem evalBxor_self (x : Eval (Word w)) (hx : x.IsDefined) :
    evalBxor x x = .value zero := by
  cases x <;> simp_all [evalBxor, Eval.map₂, Eval.IsDefined]

theorem evalBand_complement (x : Eval (Word w)) (hx : x.IsDefined) :
    evalBand x (evalBitnot x) = .value zero := by
  cases x <;> simp_all [evalBand, evalBitnot, Eval.map₂, Eval.IsDefined]

theorem evalBor_complement (x : Eval (Word w)) (hx : x.IsDefined) :
    evalBor x (evalBitnot x) = .value allOnes := by
  cases x <;> simp_all [evalBor, evalBitnot, Eval.map₂, Eval.IsDefined]

end Word
end Archsem
