-- Hand-written model for the one external function left opaque by Aeneas.
module
public import Aeneas
public import Prometheus.Kernel.Metrics.Types
@[expose] public section
open Aeneas Aeneas.Std Aeneas.Std.WP Result ControlFlow Error
set_option linter.dupNamespace false
set_option linter.hashCommand false
set_option linter.unusedVariables false
set_option linter.style.whitespace false
set_option linter.style.setOption false
set_option linter.style.longLine false
set_option linter.internalConstructors false

set_option maxHeartbeats 1000000
set_option maxRecDepth 2048
open PrometheusKernelMetrics

/-- `u64::saturating_mul(x, y)`: `x * y` capped at `u64::MAX`. -/
@[rust_fun "core::num::{u64}::saturating_mul"]
def core.num.U64.saturating_mul (x y : Std.U64) : Result Std.U64 :=
  let z := Min.min U64.max (x.val * y.val)
  have hz : z < 2 ^ UScalarTy.U64.numBits := by
    have hmax : U64.max < 2 ^ UScalarTy.U64.numBits := by
      rw [U64.max_eq, UScalarTy.U64_numBits_eq]
      norm_num
    exact Nat.lt_of_le_of_lt (Nat.min_le_left _ _) hmax
  ok (U64.ofNatCore z hz)

@[step]
theorem core.num.U64.saturating_mul.spec (x y : Std.U64) :
    core.num.U64.saturating_mul x y ⦃ r => r.val = Min.min U64.max (x.val * y.val) ⦄ := by
  unfold core.num.U64.saturating_mul
  simp only [spec_ok]
  rw [U64.ofNatCore_val_eq]
