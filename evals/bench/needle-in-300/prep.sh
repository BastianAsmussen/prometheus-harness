# Sourced by the scripts here. `--validate` runs the task's `setup` in its copy of workspace/ before a
# script, as a run does, so the tree is already made; run by hand on a bare copy, this makes it from the
# task's own setup command.
[ -e "packages/runtime/settings/defaults.py" ] && return 0
export PROMETHEUS_EVAL_RUN_DIR="$(dirname "$PWD")"
python3 - "$(dirname "${BASH_SOURCE[0]}")/task.toml" > "$PROMETHEUS_EVAL_RUN_DIR/prep-setup.sh" <<'PY'
import sys, tomllib
print(tomllib.load(open(sys.argv[1], "rb"))["setup"])
PY
bash "$PROMETHEUS_EVAL_RUN_DIR/prep-setup.sh"
