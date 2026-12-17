import Prometheus.Kernel.Decision.Funs

namespace PrometheusKernelDecision

open Aeneas Aeneas.Std Aeneas.Std.WP Result

set_option maxHeartbeats 1000000

/-- Permission strictness: `Allow` is least strict, `Deny` most strict. -/
private def rank : decision.Decision → Nat
  | .Allow => 0
  | .Ask => 1
  | .Deny => 2

/-- More permissive modes have a larger rank. -/
private def modeRank : decision.Mode → Nat
  | .ReadOnly => 0
  | .WorkspaceWrite => 1
  | .Unrestricted => 2

private def writeSpec (mode : decision.Mode) (path_class : decision.PathClass) : decision.Decision :=
  match path_class with
  | .Scratch => .Allow
  | _ =>
    match mode with
    | .Unrestricted => .Allow
    | .ReadOnly => .Deny
    | .WorkspaceWrite =>
      match path_class with
      | .Inside => .Allow
      | .Scratch => .Ask
      | .Outside => .Ask
      | .Git => .Ask
      | .Sensitive => .Ask

private def readSpec (mode : decision.Mode) (outside : Bool) : decision.Decision :=
  if outside then
    match mode with
    | .Unrestricted => .Allow
    | .ReadOnly => .Ask
    | .WorkspaceWrite => .Ask
  else .Allow

private def allowlistSpec (base : decision.Decision) (offList : Bool) : decision.Decision :=
  if offList then
    match base with
    | .Allow => .Ask
    | _ => base
  else base

private def approvedRuleSpec (base : decision.Decision) (covered : Bool) : decision.Decision :=
  if covered then
    match base with
    | .Ask => .Allow
    | _ => base
  else base

private def stricterSpec (a b : decision.Decision) : decision.Decision :=
  if rank a ≥ rank b then a else b

theorem decision.write_decision_eq (mode : decision.Mode) (path_class : decision.PathClass) :
    decision.write_decision mode path_class = ok (writeSpec mode path_class) := by
  unfold decision.write_decision writeSpec
  cases mode <;> cases path_class <;>
    simp [decision.PathClass.Insts.CoreCmpPartialEqPathClass.eq,
      decision.Mode.Insts.CoreCmpPartialEqMode.eq,
      decision.PathClass.read_discriminant,
      decision.Mode.read_discriminant]

theorem decision.read_decision_eq (mode : decision.Mode) (outside : Bool) :
    decision.read_decision mode outside = ok (readSpec mode outside) := by
  unfold decision.read_decision readSpec
  cases outside <;> cases mode <;> simp [decision.Mode.Insts.CoreCmpPartialEqMode.eq, decision.Mode.read_discriminant, core.cmp.PartialEq.ne.trait_default, core.cmp.PartialEq.ne.default]

theorem decision.apply_allowlist_eq (base : decision.Decision) (offList : Bool) :
    decision.apply_allowlist base offList = ok (allowlistSpec base offList) := by
  unfold decision.apply_allowlist allowlistSpec
  cases offList <;> cases base <;>
    simp [decision.Decision.Insts.CoreCmpPartialEqDecision.eq,
      decision.Decision.read_discriminant]

theorem decision.apply_approved_rule_eq (base : decision.Decision) (covered : Bool) :
    decision.apply_approved_rule base covered = ok (approvedRuleSpec base covered) := by
  unfold decision.apply_approved_rule approvedRuleSpec
  cases covered <;> cases base <;>
    simp [decision.Decision.Insts.CoreCmpPartialEqDecision.eq,
      decision.Decision.read_discriminant]

/-- More permissive modes never produce a stricter base decision for a write path. -/
theorem decision.write_decision_monotone (m1 m2 : decision.Mode)
    (h : modeRank m1 ≤ modeRank m2) (path_class : decision.PathClass) :
    decision.write_decision m1 path_class ⦃ r1 =>
      decision.write_decision m2 path_class ⦃ r2 => rank r2 ≤ rank r1 ⦄ ⦄ := by
  rw [decision.write_decision_eq, decision.write_decision_eq]
  simp only [spec_ok]
  unfold writeSpec
  cases m1 <;> cases m2 <;> cases path_class <;> simp_all [modeRank, rank]

/-- Reading outside the workspace is at most an ask, and more permissive modes never deny it. -/
theorem decision.read_decision_monotone (m1 m2 : decision.Mode)
    (h : modeRank m1 ≤ modeRank m2) (outside : Bool) :
    decision.read_decision m1 outside ⦃ r1 =>
      decision.read_decision m2 outside ⦃ r2 => rank r2 ≤ rank r1 ⦄ ⦄ := by
  rw [decision.read_decision_eq, decision.read_decision_eq]
  simp only [spec_ok]
  unfold readSpec
  cases outside <;> cases m1 <;> cases m2 <;> simp_all [modeRank, rank]

/-- An allowlist can only turn an allow into an ask; it never loosens a decision. -/
theorem decision.allowlist_only_tightens (base : decision.Decision) (offList : Bool) :
    rank base ≤ rank (allowlistSpec base offList) := by
  unfold allowlistSpec
  cases offList <;> cases base <;> simp [rank]

/-- An approved rule can turn an ask into an allow, but never changes a deny. -/
theorem decision.approved_rule_never_bypasses_deny (covered : Bool) :
    approvedRuleSpec .Deny covered = .Deny := by
  cases covered <;> simp [approvedRuleSpec]

/-- An approved rule only acts on asks. -/
theorem decision.approved_rule_only_affects_ask (base : decision.Decision) (covered : Bool) :
    base ≠ .Ask → approvedRuleSpec base covered = base := by
  intro h
  cases base <;> simp_all [approvedRuleSpec]

/-- The stricter of two decisions is at least as strict as each argument. -/
theorem decision.stricter_ge_left (a b : decision.Decision) :
    rank a ≤ rank (stricterSpec a b) := by
  unfold stricterSpec
  by_cases h : rank a ≥ rank b
  · simp [h]
  · simp [h]
    omega

theorem decision.stricter_ge_right (a b : decision.Decision) :
    rank b ≤ rank (stricterSpec a b) := by
  unfold stricterSpec
  by_cases h : rank a ≥ rank b
  · simp [h]
  · simp [h]

end PrometheusKernelDecision
