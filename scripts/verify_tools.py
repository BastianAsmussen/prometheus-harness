#!/usr/bin/env python3
"""Registry-driven checks for Prometheus formal verification (PLAN.md M0).

Subcommands: extract, fresh, audit, coverage. Run through `just verify-*` inside the dev shell.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
GENERATED_NAMES = ("Types.lean", "Funs.lean")
STATUSES = {"proved", "partial", "extracted", "planned"}
LEVELS = {"V0", "V1", "V2", "V3", "V4", "V5"}
FORBIDDEN = re.compile(r"\b(?:sorry|admit|sorryAx)\b|^\s*axiom\s", re.MULTILINE)


def default_root() -> Path:
    return Path(__file__).resolve().parent.parent


def registry_file(root: Path) -> Path:
    return root / "verification" / "targets.toml"


def die(message: str) -> "NoReturn":
    print(f"verify-tools: {message}", file=sys.stderr)
    raise SystemExit(1)


def load_registry(root: Path) -> dict:
    path = registry_file(root)
    if not path.is_file():
        die(f"missing {path.relative_to(root)}")
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        die(f"{path.relative_to(root)}: {error}")
    if data.get("version") != 1:
        die("targets.toml: version must be 1")

    extracts = data.get("extract", [])
    targets = data.get("target", [])
    externals = data.get("external", [])
    if not isinstance(extracts, list) or not isinstance(targets, list) or not isinstance(externals, list):
        die("targets.toml: extract, target and external must be arrays of tables")

    seen: set[str] = set()
    for entry in extracts:
        for key in ("id", "crate", "functions", "module", "namespace", "proofs", "priority"):
            if key not in entry:
                die(f"targets.toml: an extract lacks `{key}`")
        if entry["id"] in seen:
            die(f"targets.toml: duplicate extract id `{entry['id']}`")
        seen.add(entry["id"])
        if not entry["functions"] or not all(isinstance(f, str) and f.startswith("crate::") for f in entry["functions"]):
            die(f"targets.toml: extract `{entry['id']}` must list crate:: paths in functions")
        module_dir = root / "verification" / Path(*entry["module"].split("."))
        if not module_dir.is_dir():
            die(f"targets.toml: extract `{entry['id']}` module directory {module_dir.relative_to(root)} is missing")
    for entry in targets:
        for key in ("extract", "function", "theorems", "status", "level", "domain", "gaps"):
            if key not in entry:
                die(f"targets.toml: a target lacks `{key}`")
        if entry["extract"] not in seen:
            die(f"targets.toml: target `{entry['function']}` names unknown extract `{entry['extract']}`")
        if entry["status"] not in STATUSES:
            die(f"targets.toml: target `{entry['function']}` has status `{entry['status']}`")
        if entry["level"] not in LEVELS:
            die(f"targets.toml: target `{entry['function']}` has level `{entry['level']}`")
        if entry["status"] == "proved" and not entry["theorems"]:
            die(f"targets.toml: proved target `{entry['function']}` lists no theorems")
        if not isinstance(entry["theorems"], list) or not all(isinstance(t, str) for t in entry["theorems"]):
            die(f"targets.toml: target `{entry['function']}` theorems must be strings")
    for entry in externals:
        for key in ("rust", "model", "module", "step_theorem", "semantics", "assumptions"):
            if key not in entry:
                die(f"targets.toml: an external model lacks `{key}`")
    return {"extract": extracts, "target": targets, "external": externals}


def module_dir(module: str) -> str:
    return module.replace(".", "/")


def generated_rel_paths(registry: dict) -> list[str]:
    rels: list[str] = []
    for entry in registry["extract"]:
        base = module_dir(entry["module"])
        for name in GENERATED_NAMES:
            rels.append(f"{base}/{name}")
    return sorted(rels)


def run_extract(root: Path, registry: dict, dest: Path, llbc_dir: Path, cargo_target: Path) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    llbc_dir.mkdir(parents=True, exist_ok=True)
    cargo_target.mkdir(parents=True, exist_ok=True)
    templates: list[Path] = []
    for entry in registry["extract"]:
        subdir = module_dir(entry["module"])
        print(f"==> {entry['id']} ({subdir})", flush=True)
        llbc = llbc_dir / f"{entry['id']}.llbc"
        env = os.environ.copy()
        env.pop("RUSTFLAGS", None)
        env["CARGO_TARGET_DIR"] = str(cargo_target)
        extract_args = [f"--start-from={function}" for function in entry["functions"]]
        charon = [
            "charon", "cargo", "--preset=aeneas", *extract_args,
            "--dest-file", str(llbc), "--", "-p", entry["crate"], "--lib",
        ]
        subprocess.run(charon, cwd=root, env=env, check=True)
        aeneas = [
            "aeneas", "-backend", "lean", "-loops-to-rec", "-dest", str(dest),
            "-subdir", subdir, "-namespace", entry["namespace"],
            "-split-files", str(llbc),
        ]
        subprocess.run(aeneas, cwd=root, env=env, check=True)
        for template in sorted((dest / subdir).glob("*_Template.lean")):
            moved = llbc_dir / f"{entry['id']}-{template.name}"
            shutil.move(str(template), str(moved))
            templates.append(moved)
            print(f"    template for review: {moved}", flush=True)
    return templates


def template_missing_models(templates: list[Path]) -> set[str]:
    missing: set[str] = set()
    for template in templates:
        text = template.read_text(encoding="utf-8")
        for match in re.finditer(r"^\s*axiom\s+(\S+)\s*:", text, re.MULTILINE):
            missing.add(match.group(1))
    return missing


def compare_generated(root: Path, registry: dict, fresh_dest: Path, templates: list[Path]) -> int:
    issues = 0
    expected = generated_rel_paths(registry)
    for rel in expected:
        tracked = root / "verification" / rel
        fresh = fresh_dest / rel
        if not fresh.is_file():
            print(f"error: extraction did not produce {rel}", file=sys.stderr)
            issues += 1
            continue
        if not tracked.is_file():
            print(f"error: tracked generated file missing: verification/{rel}", file=sys.stderr)
            issues += 1
            continue
        if tracked.read_bytes() != fresh.read_bytes():
            print(f"error: stale generated file: verification/{rel}", file=sys.stderr)
            issues += 1
        else:
            print(f"ok: {rel} matches fresh extraction")

    tracked_generated: set[str] = set()
    for path in (root / "verification" / "Prometheus").rglob("*.lean"):
        if path.name in GENERATED_NAMES:
            rel = path.relative_to(root / "verification").as_posix()
            tracked_generated.add(rel)
    for rel in sorted(tracked_generated - set(expected)):
        print(f"error: orphaned generated file: verification/{rel}", file=sys.stderr)
        issues += 1
    for path in (root / "verification" / "Prometheus").rglob("*_Template.lean"):
        print(f"error: template left in the project: {path.relative_to(root)}", file=sys.stderr)
        issues += 1

    modeled = {entry["model"] for entry in registry["external"]}
    missing = template_missing_models(templates) - modeled
    for model in sorted(missing):
        print(f"error: new external model needed for `{model}`; add it to FunsExternal.lean and targets.toml", file=sys.stderr)
        if missing:
            issues += 1
    return issues


def cmd_extract(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    registry = load_registry(root)
    dest = Path(args.dest).resolve()
    llbc_dir = Path(args.llbc_dir).resolve() if args.llbc_dir else root / "target" / "verify"
    cargo_target = Path(args.cargo_target).resolve() if args.cargo_target else llbc_dir / "cargo"
    run_extract(root, registry, dest, llbc_dir, cargo_target)
    return 0


def cmd_fresh(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    registry = load_registry(root)
    if shutil.which("charon") is None or shutil.which("aeneas") is None:
        die("charon and aeneas must be on PATH; run inside nix develop")
    base = root / "target" / "verify-fresh"
    dest = base / "out"
    llbc = base / "llbc"
    cargo = base / "cargo"
    for path in (dest, llbc):
        shutil.rmtree(path, ignore_errors=True)
    templates = run_extract(root, registry, dest, llbc, cargo)
    issues = compare_generated(root, registry, dest, templates)
    if issues:
        print(f"verify-fresh: {issues} problem(s)", file=sys.stderr)
        return 1
    print("verify-fresh: generated models match")
    return 0


def handwritten_lean_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in (root / "verification" / "Prometheus").rglob("*.lean"):
        if path.name not in GENERATED_NAMES:
            files.append(path)
    return sorted(files)


def check_externals(root: Path, registry: dict) -> int:
    issues = 0
    registered = {entry["model"]: entry for entry in registry["external"]}
    found: dict[str, tuple[Path, str]] = {}
    for path in handwritten_lean_files(root):
        if path.name != "FunsExternal.lean":
            continue
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        for index, line in enumerate(lines):
            if "@[rust_fun" not in line:
                continue
            rust = re.search(r'@\[rust_fun\s+"([^"]+)"\]', line)
            if not rust:
                continue
            model_line = None
            for later in lines[index + 1:]:
                if re.search(r"\b(?:def|abbrev)\s+", later):
                    model_line = later
                    break
            if model_line is None:
                issues += 1
                print(f"error: {path}: rust_fun attribute without a def", file=sys.stderr)
                continue
            model = re.search(r"\b(?:def|abbrev)\s+(\S+)", model_line)
            if not model:
                issues += 1
                print(f"error: {path}: cannot read the model name after rust_fun", file=sys.stderr)
                continue
            name = model.group(1)
            found[name] = (path, rust.group(1))
            if name not in registered:
                issues += 1
                print(f"error: {path}: external model `{name}` is not in targets.toml", file=sys.stderr)
            elif path.name == "FunsExternal.lean" and not re.search(
                rf"\btheorem\s+{re.escape(name)}\.spec\b", text
            ):
                issues += 1
                print(f"error: {path}: external model `{name}` lacks theorem `{name}.spec`", file=sys.stderr)
    for name, entry in registered.items():
        if name not in found:
            issues += 1
            print(f"error: targets.toml external `{name}` has no model in a FunsExternal.lean", file=sys.stderr)
            continue
        path, rust = found[name]
        if rust != entry["rust"]:
            issues += 1
            print(f"error: {path}: `{name}` is attributed to Rust `{rust}`, registry says `{entry['rust']}`", file=sys.stderr)
        print(f"external model: {entry['rust']} -> {name}, step theorem {entry['step_theorem']}")
        for assumption in entry["assumptions"]:
            print(f"    assumption: {assumption}")
    return issues


def cmd_audit(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    registry = load_registry(root)
    issues = 0

    expected = set(generated_rel_paths(registry))
    actual = {
        path.relative_to(root / "verification").as_posix()
        for path in (root / "verification" / "Prometheus").rglob("*.lean")
        if path.name in GENERATED_NAMES
    }
    for rel in sorted(expected - actual):
        print(f"error: missing generated file verification/{rel}", file=sys.stderr)
        issues += 1
    for rel in sorted(actual - expected):
        print(f"error: orphaned generated file verification/{rel}", file=sys.stderr)
        issues += 1

    root_lean = (root / "verification" / "Prometheus.lean").read_text(encoding="utf-8")
    imports = set(re.findall(r"^import\s+(\S+)", root_lean, re.MULTILINE))
    for entry in registry["extract"]:
        if entry["proofs"] not in imports:
            print(f"error: verification/Prometheus.lean does not import `{entry['proofs']}`", file=sys.stderr)
            issues += 1

    for path in handwritten_lean_files(root):
        text = path.read_text(encoding="utf-8")
        for match in FORBIDDEN.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            print(f"error: forbidden proof escape `{match.group(0).strip()}` at {path.relative_to(root)}:{line}", file=sys.stderr)
            issues += 1

    issues += check_externals(root, registry)

    theorem_names: list[str] = []
    for target in registry["target"]:
        theorem_names.extend(target["theorems"])
    for entry in registry["external"]:
        theorem_names.append(entry["step_theorem"])
    theorem_names = list(dict.fromkeys(theorem_names))
    if theorem_names:
        audit_dir = root / "verification" / ".lake"
        audit_file = audit_dir / "verify-audit.lean"
        audit_file.parent.mkdir(parents=True, exist_ok=True)
        lines = ["import Prometheus"]
        for name in theorem_names:
            lines.append(f"#check {name}")
            lines.append(f"#print axioms {name}")
        audit_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        result = subprocess.run(
            ["lake", "env", "lean", str(audit_file)],
            cwd=root / "verification",
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(result.stdout)
            print(result.stderr, file=sys.stderr)
            print("error: Lean audit failed; run `just verify` first or fix the registered names", file=sys.stderr)
            issues += 1
        else:
            output = result.stdout + result.stderr
            checked: set[str] = set()
            for match in re.finditer(
                r"^'([^']+)' depends on axioms: \[(.*?)\]$",
                output,
                re.MULTILINE | re.DOTALL,
            ):
                name = match.group(1)
                checked.add(name)
                used = {part.strip() for part in match.group(2).split(",") if part.strip()}
                extra = sorted(used - ALLOWED_AXIOMS)
                if extra:
                    print(f"error: theorem `{name}` depends on unauthorized axioms: {extra}", file=sys.stderr)
                    issues += 1
                else:
                    print(f"axioms ok: {name}")
            for match in re.finditer(r"^'([^']+)' does not depend on any axioms$", output, re.MULTILINE):
                checked.add(match.group(1))
                print(f"axioms ok: {match.group(1)}")
            for name in theorem_names:
                if name not in checked:
                    print(f"error: no axiom report for theorem `{name}`", file=sys.stderr)
                    issues += 1
    return 1 if issues else 0


def cmd_coverage(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    registry = load_registry(root)
    extracts = {entry["id"]: entry for entry in registry["extract"]}
    print(f"{'target':32} {'level':5} {'status':10} extract      theorems")
    for target in registry["target"]:
        theorems = ", ".join(target["theorems"]) if target["theorems"] else "-"
        print(f"{target['function']:32} {target['level']:5} {target['status']:10} {target['extract']:12} {theorems}")
        print(f"    domain: {target['domain']}")
        for gap in target["gaps"]:
            print(f"    gap: {gap}")
    levels = {level: sum(1 for target in registry["target"] if target["level"] == level) for level in sorted(LEVELS)}
    proved = sum(1 for target in registry["target"] if target["status"] == "proved")
    print(f"targets by level: {', '.join(f'{level}={count}' for level, count in levels.items() if count)}")
    print(f"proved targets: {proved}/{len(registry['target'])}")
    for entry in registry["external"]:
        print(f"external model: {entry['rust']} -> {entry['model']} ({entry['step_theorem']}); assumptions: {'; '.join(entry['assumptions'])}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(default_root()), help="workspace root")
    subparsers = parser.add_subparsers(dest="command", required=True)
    extract = subparsers.add_parser("extract", help="regenerate the Lean models from Rust")
    extract.add_argument("--dest", default=str(default_root() / "verification"))
    extract.add_argument("--llbc-dir")
    extract.add_argument("--cargo-target")
    subparsers.add_parser("fresh", help="regenerate into a temporary directory and compare")
    subparsers.add_parser("audit", help="check imports, theorem names, axioms and external models")
    subparsers.add_parser("coverage", help="report registered evidence levels and gaps")
    args = parser.parse_args()
    return {
        "extract": cmd_extract,
        "fresh": cmd_fresh,
        "audit": cmd_audit,
        "coverage": cmd_coverage,
    }[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
