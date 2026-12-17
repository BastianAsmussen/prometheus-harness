import Prometheus.Kernel.Stray.Funs

namespace PrometheusKernelStray

open Aeneas Aeneas.Std Aeneas.Std.WP Result

set_option maxHeartbeats 1000000

private def isStraySpec (covered ignored : Bool) : Bool :=
  if covered then false else !ignored

theorem stray.is_stray_eq (covered ignored : Bool) :
    stray.is_stray covered ignored = ok (isStraySpec covered ignored) := by
  unfold stray.is_stray isStraySpec
  cases covered <;> cases ignored <;> simp

/-- A changed path is a stray exactly when it is neither covered nor ignored. -/
theorem stray.is_stray_spec (covered ignored : Bool) :
    stray.is_stray covered ignored ⦃ r =>
      r = true ↔ covered = false ∧ ignored = false ⦄ := by
  rw [stray.is_stray_eq]
  simp only [spec_ok]
  unfold isStraySpec
  cases covered <;> cases ignored <;> simp

/-- Marking a path covered or ignored can only turn a stray into a non-stray. -/
theorem stray.stray_monotone (covered ignored : Bool) :
    isStraySpec covered ignored = true →
      isStraySpec true ignored = false ∧ isStraySpec covered true = false := by
  unfold isStraySpec
  cases covered <;> cases ignored <;> simp

end PrometheusKernelStray
