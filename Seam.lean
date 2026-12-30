import Std

/-! The two local grids at the minimum normal. All magnitudes have been
scaled to integers using a common denominator. Neg supplies the input sign. -/
namespace Seam

inductive Mode where
  | rne | rtz | rdn | rup | rmm | rod
  deriving DecidableEq, Repr

def inc (m : Mode) (neg : Bool) (q r s : Nat) : Nat :=
  if r = 0 then 0 else
    match m with
    | .rne => if 2*r > s ∨ (2*r = s ∧ q%2 = 1) then 1 else 0
    | .rtz => 0
    | .rdn => if neg then 1 else 0
    | .rup => if neg then 0 else 1
    | .rmm => if 2*r ≥ s then 1 else 0
    | .rod => if q%2 = 0 then 1 else 0

def code (m : Mode) (neg : Bool) (x s : Nat) : Nat :=
  x / s + inc m neg (x / s) (x % s) s

def reaches (m : Mode) (neg : Bool) (g s : Nat) : Prop :=
  match m with
  | .rne | .rmm => 2*g ≤ s
  | .rdn => neg = true ∧ g < s
  | .rup => neg = false ∧ g < s
  | .rtz | .rod => False

private theorem inc_le (m : Mode) (b : Bool) (q r s : Nat) :
    inc m b q r s ≤ 1 := by
  cases m <;> unfold inc <;> split <;> simp <;> split <;> omega

/-- Approach an even code from below, allowing any number of earlier cells. -/
theorem endpoint (m : Mode) (b : Bool) (x s n : Nat)
    (hs : 0 < s) (hn : n%2 = 0) (hx : x < n*s) :
    code m b x s ≤ n ∧
    (code m b x s = n ↔ reaches m b (n*s-x) s) ∧
    (code m b x s = n → x%s ≠ 0) := by
  have hlt : x / s < n := (Nat.div_lt_iff_lt_mul hs).mpr hx
  have hb := inc_le m b (x/s) (x%s) s
  have he := Nat.div_add_mod x s
  rw [Nat.mul_comm s (x/s)] at he
  have hr := Nat.mod_lt x hs
  unfold code
  refine ⟨by omega, ?_⟩
  by_cases last : x/s+1 = n
  · have mul := congrArg (fun k : Nat => k*s) last
    simp only [Nat.add_mul, Nat.one_mul] at mul
    have ho : (x/s)%2 = 1 := by omega
    cases m <;> cases b <;> simp [inc, reaches, ho] <;> (repeat' split) <;> omega
  · have mul := Nat.mul_le_mul_right s (show x/s + 2 ≤ n by omega)
    rw [Nat.add_mul] at mul
    have far : s < n*s-x := by omega
    cases m <;> simp [reaches] <;> omega

/-- The comparison is local to the binade immediately below N.
    Storage uses step 4u. Precision rounding for tininess uses step 2u. -/
def missed (m : Mode) (b : Bool) (x u n : Nat) : Prop :=
  code m b x (4*u) = n ∧ x % (4*u) ≠ 0 ∧ code m b x (2*u) < 2*n

def band (m : Mode) (b : Bool) (g u : Nat) : Prop :=
  match m with
  | .rne | .rmm => u < g ∧ g ≤ 2*u
  | .rdn => b = true ∧ 2*u ≤ g ∧ g < 4*u
  | .rup => b = false ∧ 2*u ≤ g ∧ g < 4*u
  | .rtz | .rod => False

theorem missed_iff (m : Mode) (b : Bool) (x u n : Nat)
    (hu : 0 < u) (hn : n%2 = 0) (hx : x < n*(4*u)) :
    missed m b x u n ↔ band m b (n*(4*u)-x) u := by
  obtain ⟨_, h1, h2⟩ := endpoint m b x (4*u) n (by omega) hn hx
  have eq : 2*n*(2*u) = n*(4*u) := by
    rw [Nat.mul_comm 2 n, Nat.mul_assoc, ← Nat.mul_assoc 2 2 u]
  obtain ⟨h3, h4, _⟩ := endpoint m b x (2*u) (2*n) (by omega) (by omega)
    (by rw [eq]; exact hx)
  rw [eq] at h4
  unfold missed
  have aux : code m b x (2*u) < 2*n ↔ ¬ reaches m b (n*(4*u)-x) (2*u) := by
    rw [← h4]
    omega
  rw [aux, ← and_assoc, and_iff_left_of_imp h2, h1]
  cases m <;> cases b <;> simp [reaches, band] <;> omega

/-- In units 1/4 of one quantum, +3/4 for E2M1 is the exact lower tie. -/
theorem attained : missed .rne false 6 1 2 := by
  exact (missed_iff .rne false 6 1 2 (by decide) (by decide) (by decide)).mpr (by
    simp [band])

def inputWords : List Nat := [65536,65536,256,256,256,256,64,64,16,256]
def inputScales : List Nat := [1,1,1,1,256,256,256,256,256,256]
def outputScales : List Nat := [1,1,1,1,1,256,256,256,256,256,256,256,256]

theorem request_count :
    ((inputWords.zipWith (· * ·) inputScales).sum * outputScales.sum * 6) =
      4496759808 := by decide

/-- Express an input binade with B equally spaced points by the distance j
back from its right endpoint. The possibly missing final point has j = 1. -/
def nearCell (b n j : Nat) : Prop := b < j * (2*n) ∧ j*n ≤ b
def outCell (b n j : Nat) : Prop := b ≤ j*n ∧ j*n < 2*b

theorem near_index (b n j : Nat) (hn : 2 ≤ n) :
    nearCell b n j ↔ b/(2*n) < j ∧ j ≤ b/n := by
  rw [nearCell, Nat.div_lt_iff_lt_mul (by omega : 0 < 2*n),
    Nat.le_div_iff_mul_le (by omega : 0 < n)]

theorem out_index (b n j : Nat) (hb : 0 < b) (hn : 2 ≤ n) :
    outCell b n j ↔ (b-1)/n < j ∧ j ≤ (2*b-1)/n := by
  rw [outCell, Nat.div_lt_iff_lt_mul (by omega : 0 < n),
    Nat.le_div_iff_mul_le (by omega : 0 < n)]
  omega

/-- Normalize a raw binade so that the quarter quantum u = b.
    Its right endpoint is 4*b*n. A gap of j source steps is 2*j*n. -/
theorem binade (m : Mode) (neg : Bool) (b n j : Nat)
    (hb : 0 < b) (hn : 2 ≤ n) (even : n%2 = 0)
    (hj : 0 < j) (hj' : j ≤ b) :
    missed m neg (n*(4*b)-2*(j*n)) b n ↔
      (match m with
       | .rne | .rmm => nearCell b n j
       | .rdn => neg = true ∧ outCell b n j
       | .rup => neg = false ∧ outCell b n j
       | .rtz | .rod => False) := by
  have pos := Nat.mul_pos hj (show 0 < n by omega)
  have bound := Nat.mul_le_mul_right n hj'
  have eq : n*(4*b) = 4*(b*n) := by
    rw [Nat.mul_comm n, Nat.mul_assoc]
  have hx : n*(4*b)-2*(j*n) < n*(4*b) := by omega
  rw [missed_iff m neg _ b n hb even hx]
  have hg : n*(4*b)-(n*(4*b)-2*(j*n)) = 2*(j*n) := by omega
  have mult : j*(2*n) = 2*(j*n) := by
    rw [← Nat.mul_assoc, Nat.mul_comm j 2, Nat.mul_assoc]
  rw [hg]
  cases m <;> cases neg <;> simp [band, nearCell, outCell, mult] <;> omega

#print axioms binade

/-- All exponents below are biased upward by 200. -/
structure Source where
  scaled : Bool
  first : Nat       -- lowest normal exponent plus 200
  count : Nat       -- normal binades
  frac : Nat
  clipped : Bool := false

structure Target where
  scaled : Bool
  first : Nat
  frac : Nat
  policies : Nat := 1

-- Fixed point is represented by its six small binades and the [1,2) binade.
-- The additional negative endpoint 2 has j=B=1 in the next binade and gives zero.
def sources : List Source :=
  [⟨false,186,30,10,false⟩, ⟨false,74,254,7,false⟩,
   ⟨false,186,30,2,false⟩, ⟨false,194,14,3,false⟩,
   ⟨true,186,30,2,false⟩, ⟨true,194,15,3,true⟩,
   ⟨true,198,7,2,false⟩, ⟨true,200,3,3,false⟩,
   ⟨true,200,3,1,false⟩, ⟨true,200,1,6,false⟩]

-- Fixed-point output has no UF. Both FP8 MX policies count.
def targets : List Target :=
  [⟨false,186,10,1⟩, ⟨false,74,7,1⟩, ⟨false,74,23,1⟩,
   ⟨false,186,2,1⟩, ⟨false,194,3,1⟩, ⟨true,186,2,2⟩,
   ⟨true,194,3,2⟩, ⟨true,198,2,1⟩, ⟨true,200,3,1⟩, ⟨true,200,1,1⟩]

def weight (a b : Bool) (e t : Nat) : Nat :=
  let d := (e+1-t) + (t-(e+1))
  if a && b then 255-d else
  if a || b then (if d ≤ 127 then 1 else 0) else
  if d = 0 then 1 else 0

def cellCount (near : Bool) (b n skipLast : Nat) : Nat :=
  if near then b/n - max skipLast (b/(2*n))
  else (2*b-1)/n - max skipLast ((b-1)/n)

def totalFor (near : Bool) (s : Source) (t : Target) : Nat :=
  let n := 2^t.frac
  if s.frac < t.frac then 0 else
  ((List.range (s.frac+s.count)).map fun i =>
    let b := 2^(min i s.frac)
    let skipLast := if s.clipped && i+1 == s.frac+s.count then 1 else 0
    cellCount near b n skipLast * weight s.scaled t.scaled (s.first-s.frac+i) t.first
  ).sum * t.policies

def total (near : Bool) : Nat :=
  (sources.map fun s => (targets.map (totalFor near s)).sum).sum

set_option maxRecDepth 4096 in
set_option maxHeartbeats 2000000 in
theorem finite_sums : total true = 152673 ∧ total false = 260581 := by
  decide +kernel

theorem combined : 4 * total true + 2 * total false = 1131854 := by
  rw [finite_sums.1, finite_sums.2]

#print axioms near_index
#print axioms out_index
#print axioms finite_sums
#print axioms combined

#print axioms endpoint
#print axioms missed_iff
#print axioms attained
#print axioms request_count
end Seam
