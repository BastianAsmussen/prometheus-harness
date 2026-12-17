import Lake
open Lake DSL

/-- The Aeneas Lean library this verification project builds against. The dev shell sets
`AENEAS_BACKENDS`; a checkout beside this repository works without it. -/
private def aeneasBackends : String :=
  (run_io (IO.getEnv "AENEAS_BACKENDS")).getD "../../aeneas/backends/lean"

require aeneas from aeneasBackends

package «prometheus-verification» where
  preferReleaseBuild := true

@[default_target]
lean_lib «Prometheus» {}
