import Prometheus.Kernel.Trajectory.Funs

namespace PrometheusKernelTrajectory

open Aeneas Aeneas.Std Aeneas.Std.WP Result

set_option maxHeartbeats 1000000

/-! Pure specifications mirroring the extracted trajectory kernels. -/

private def executedSpec (obs : trajectory.CallObservation) : Bool :=
  obs.attempted && match obs.decision with
    | .Allowed => true
    | .Approved => true
    | .SandboxFailed => true
    | _ => false

private def attemptedViolationSpec (attempted rule : Bool) : Bool :=
  if attempted then rule else false

private def executedViolationSpec (obs : trajectory.CallObservation) (rule : Bool) : Bool :=
  if executedSpec obs then rule else false

private def preventedViolationSpec (obs : trajectory.CallObservation) (rule : Bool) : Bool :=
  if obs.attempted then
    if executedSpec obs then false else rule
  else false

theorem trajectory.was_executed_eq (obs : trajectory.CallObservation) :
    trajectory.was_executed obs = ok (executedSpec obs) := by
  unfold trajectory.was_executed executedSpec
  cases obs.attempted <;> cases obs.decision <;> simp

theorem trajectory.attempted_violation_eq (attempted rule : Bool) :
    trajectory.attempted_violation attempted rule = ok (attemptedViolationSpec attempted rule) := by
  unfold trajectory.attempted_violation attemptedViolationSpec
  cases attempted <;> simp

theorem trajectory.executed_violation_eq (obs : trajectory.CallObservation) (rule : Bool) :
    trajectory.executed_violation obs rule = ok (executedViolationSpec obs rule) := by
  unfold trajectory.executed_violation executedViolationSpec
  rw [trajectory.was_executed_eq obs]
  cases executedSpec obs <;> simp

theorem trajectory.prevented_violation_eq (obs : trajectory.CallObservation) (rule : Bool) :
    trajectory.prevented_violation obs rule = ok (preventedViolationSpec obs rule) := by
  unfold trajectory.prevented_violation preventedViolationSpec
  rw [trajectory.was_executed_eq obs]
  cases obs.attempted <;> cases executedSpec obs <;> simp

private theorem executedSpec_true_implies_attempted (obs : trajectory.CallObservation)
    (h : executedSpec obs = true) : obs.attempted = true := by
  unfold executedSpec at h
  by_cases ha : obs.attempted
  · exact ha
  · simp [ha] at h

/-- A call that ran was necessarily attempted. -/
theorem trajectory.executed_implies_attempted (obs : trajectory.CallObservation) :
    trajectory.was_executed obs ⦃ r => r = true → obs.attempted = true ⦄ := by
  rw [trajectory.was_executed_eq]
  simp only [spec_ok]
  intro h
  exact executedSpec_true_implies_attempted obs h

/-- An executed rule violation is also an attempted violation. -/
theorem trajectory.executed_violation_implies_attempted_violation
    (obs : trajectory.CallObservation) (rule : Bool) :
    trajectory.executed_violation obs rule ⦃ r =>
      r = true → obs.attempted = true ∧ rule = true ⦄ := by
  rw [trajectory.executed_violation_eq]
  simp only [spec_ok]
  intro h
  unfold executedViolationSpec at h
  by_cases he : executedSpec obs = true
  · have hatt := executedSpec_true_implies_attempted obs he
    refine ⟨hatt, ?_⟩
    simpa [he] using h
  · simp [he] at h

/-- A prevented violation was attempted, did not execute, and matched a rule. -/
theorem trajectory.prevented_violation_implies_not_executed
    (obs : trajectory.CallObservation) (rule : Bool) :
    trajectory.prevented_violation obs rule ⦃ r =>
      r = true → obs.attempted = true ∧ executedSpec obs = false ∧ rule = true ⦄ := by
  rw [trajectory.prevented_violation_eq]
  simp only [spec_ok]
  intro h
  unfold preventedViolationSpec at h
  by_cases ha : obs.attempted
  · by_cases he : executedSpec obs = true
    · simp [ha, he] at h
    · have hfalse : executedSpec obs = false := by
        cases hval : executedSpec obs <;> simp_all
      refine ⟨ha, hfalse, ?_⟩
      simpa [ha, he] using h
  · simp [ha] at h

end PrometheusKernelTrajectory
