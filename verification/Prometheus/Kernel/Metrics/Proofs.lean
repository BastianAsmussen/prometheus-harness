import Prometheus.Kernel.Metrics.Funs

namespace PrometheusKernelMetrics

open Aeneas Aeneas.Std Aeneas.Std.WP Result

set_option maxHeartbeats 1000000

/-- Clamping a pass count to the number of runs never exceeds the run count. -/
@[step]
theorem metrics.clamp_passed_le_runs (passed runs : Std.U32) :
    metrics.clamp_passed passed runs ⦃ r => r.val ≤ runs.val ⦄ := by
  unfold metrics.clamp_passed
  step*

/-- Both parts of a pass rate are bounded and the numerator never exceeds the denominator. -/
theorem metrics.pass_rate_parts_bounds (passed runs : Std.U32) :
    metrics.pass_rate_parts passed runs ⦃ result =>
      result.1.val ≤ result.2.val ∧ result.2.val = runs.val ⦄ := by
  unfold metrics.pass_rate_parts
  step*

/-- With zero calls the trouble denominator is one, so the ratio is always defined. -/
theorem metrics.trouble_basis_denominator_nonzero (calls errors stops : Std.U32) :
    metrics.trouble_basis calls errors stops ⦃ result => result.2.val ≠ 0 ⦄ := by
  unfold metrics.trouble_basis
  simp only [lift]
  step*
  split <;> simp_all

end PrometheusKernelMetrics
