"""Idempotent corpus preparation and qualification audit for corpus.json.

Clones missing repositories at their pinned commits, safely installs JS/TS
dependencies with --ignore-scripts without dirtying tracked files, and reports
qualified vs incomplete counts.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent
DEFAULT_CORPUS = REPOSITORY / "corpus.json"
DEFAULT_CLONE_ROOT = Path("/mnt/18tb/clones")
SKIP_DIRS = frozenset({".git", "node_modules", "dist", "build", ".next"})
TS_FILE_RE = re.compile(r"\.[cm]?tsx?$")
TEST_PATH_RE = re.compile(
    r"(?:^|/)(?:__tests__|__mocks__|tests?|e2e|integration|smoke|fixtures?|examples?|benchmarks?)/"
    r"|(?:^|/)smoke-[^/]+\.[cm]?[jt]sx?$"
    r"|\.(?:test|spec|e2e|stories|bench)\.[cm]?[jt]sx?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class InstallPlan:
    label: str
    commands: tuple[tuple[str, ...], ...]
    extra_env: dict[str, str]


@dataclass
class RepoOutcome:
    name: str
    role: str
    languages: tuple[str, ...]
    present: bool
    cloned_now: bool = False
    installed_now: bool = False
    ts_qualified: bool = False
    rev_drift: str = ""
    issue: str = ""


def hookless_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "LEFTHOOK": "0",
            "HUSKY": "0",
            "GIT_TERMINAL_PROMPT": "0",
            "CI": "true",
        }
    )
    if extra:
        env.update(extra)
    return env


def run_git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", *args],
        cwd=cwd,
        env=hookless_env(),
        capture_output=True,
        text=True,
        check=False,
    )


def tracked_dirty_files(repo_dir: Path) -> set[str]:
    proc = run_git(["status", "--porcelain", "--untracked-files=no"], repo_dir)
    if proc.returncode != 0:
        return set()
    return {line[3:] for line in proc.stdout.splitlines() if len(line) > 3}


def clone_at_rev(name: str, remote: str, rev: str, dest: Path) -> str:
    dest.mkdir(parents=True, exist_ok=True)
    try:
        init_proc = run_git(["init"], dest)
        if init_proc.returncode == 0:
            run_git(["remote", "add", "origin", remote], dest)
            fetch_proc = run_git(["fetch", "--depth=1", "origin", rev], dest)
            if fetch_proc.returncode == 0:
                co_proc = run_git(["checkout", "--detach", "FETCH_HEAD"], dest)
                if co_proc.returncode == 0:
                    return ""
        shutil.rmtree(dest, ignore_errors=True)
        clone_proc = subprocess.run(
            ["git", "-c", "core.hooksPath=/dev/null", "clone", "--no-checkout", remote, str(dest)],
            env=hookless_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        if clone_proc.returncode != 0:
            shutil.rmtree(dest, ignore_errors=True)
            return f"clone failed for {name}: {clone_proc.stderr.strip().splitlines()[-1:]}"
        co_proc = run_git(["checkout", "--detach", rev], dest)
        if co_proc.returncode != 0:
            shutil.rmtree(dest, ignore_errors=True)
            return f"checkout failed for {name}@{rev}: {co_proc.stderr.strip().splitlines()[-1:]}"
        return ""
    except OSError as exc:
        shutil.rmtree(dest, ignore_errors=True)
        return f"clone error for {name}: {exc}"


def has_any_tsconfig(repo_dir: Path, max_depth: int = 3) -> bool:
    stack: list[tuple[Path, int]] = [(repo_dir, 0)]
    while stack:
        current, depth = stack.pop()
        if (current / "tsconfig.json").is_file():
            return True
        if depth >= max_depth:
            continue
        try:
            entries = list(current.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.is_dir() and not entry.is_symlink() and entry.name not in SKIP_DIRS:
                stack.append((entry, depth + 1))
    return False


def has_nontest_ts_files(repo_dir: Path) -> bool:
    proc = run_git(["ls-files", "-z"], repo_dir)
    if proc.returncode != 0:
        return False
    for rel in proc.stdout.split("\0"):
        if not rel or not TS_FILE_RE.search(rel):
            continue
        if rel.endswith((".d.ts", ".d.mts", ".d.cts")):
            continue
        if "/_generated/" in rel or "/generated/" in rel:
            continue
        if not TEST_PATH_RE.search(rel):
            return True
    return False


def read_package_manager_prefix(pkg_json: Path) -> str:
    if not pkg_json.is_file():
        return ""
    payload = json.loads(pkg_json.read_text(encoding="utf-8"))
    raw = payload.get("packageManager", "")
    if not isinstance(raw, str):
        return ""
    return raw.split("@", 1)[0].strip().lower()


def select_install_plan(repo_dir: Path) -> InstallPlan:
    pm_prefix = read_package_manager_prefix(repo_dir / "package.json")
    has_bun_lock = (repo_dir / "bun.lock").is_file() or (repo_dir / "bun.lockb").is_file()
    has_pnpm_lock = (repo_dir / "pnpm-lock.yaml").is_file()
    has_yarn_lock = (repo_dir / "yarn.lock").is_file()
    has_npm_lock = (repo_dir / "package-lock.json").is_file() or (repo_dir / "npm-shrinkwrap.json").is_file()

    rules: tuple[tuple[bool, InstallPlan], ...] = (
        (
            has_bun_lock or pm_prefix == "bun",
            InstallPlan(
                label="bun",
                commands=(
                    ("bun", "install", "--ignore-scripts", "--frozen-lockfile", "--no-save"),
                    ("bun", "install", "--ignore-scripts", "--no-save"),
                ),
                extra_env={},
            ),
        ),
        (
            pm_prefix not in ("", "pnpm", "yarn", "npm", "bun"),
            InstallPlan(
                label=f"bun-override({pm_prefix})",
                commands=(("bun", "install", "--ignore-scripts", "--no-save"),),
                extra_env={},
            ),
        ),
        (
            has_pnpm_lock or pm_prefix == "pnpm",
            InstallPlan(
                label="pnpm",
                commands=(("pnpm", "install", "--ignore-scripts", "--frozen-lockfile"),),
                extra_env={"npm_config_manage_package_manager_versions": "false"},
            ),
        ),
        (
            has_yarn_lock or pm_prefix == "yarn",
            InstallPlan(
                label="yarn",
                commands=(("yarn", "install", "--ignore-scripts", "--frozen-lockfile"),),
                extra_env={},
            ),
        ),
        (
            has_npm_lock,
            InstallPlan(
                label="npm-ci",
                commands=(
                    ("npm", "ci", "--ignore-scripts"),
                    ("npm", "install", "--ignore-scripts", "--no-package-lock"),
                ),
                extra_env={},
            ),
        ),
    )
    for matched, plan in rules:
        if matched:
            return plan
    return InstallPlan(
        label="npm-nolock",
        commands=(("npm", "install", "--ignore-scripts", "--no-package-lock"),),
        extra_env={},
    )


def install_ts_deps(repo_dir: Path) -> tuple[bool, str]:
    before_dirty = tracked_dirty_files(repo_dir)
    plan = select_install_plan(repo_dir)
    env = hookless_env(plan.extra_env)
    last_error = ""
    for cmd in plan.commands:
        if shutil.which(cmd[0]) is None:
            last_error = f"{cmd[0]} not found on PATH"
            continue
        proc = subprocess.run(cmd, cwd=repo_dir, env=env, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and (repo_dir / "node_modules").is_dir():
            after_dirty = tracked_dirty_files(repo_dir)
            newly_dirty = sorted(after_dirty - before_dirty)
            if newly_dirty:
                return False, f"install ({plan.label}) dirtied tracked files: {', '.join(newly_dirty[:5])}"
            return True, ""
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-2:]
        last_error = f"{' '.join(cmd)} exited {proc.returncode}: {' | '.join(tail)}"
    return False, last_error or f"install ({plan.label}) failed"


def prepare_entry(
    entry: dict[str, object],
    root: Path,
    skip_install: bool,
    dry_run: bool,
) -> RepoOutcome:
    name = str(entry["name"])
    role = str(entry["role"])
    languages = tuple(str(lang) for lang in entry.get("languages", ()))
    remote = str(entry["remote"])
    rev = str(entry["rev"])
    repo_dir = root / name
    outcome = RepoOutcome(name=name, role=role, languages=languages, present=repo_dir.is_dir())

    if not outcome.present:
        if dry_run:
            outcome.issue = "missing (would clone)"
            return outcome
        print(f"[clone] {name} @ {rev[:10]} -> {repo_dir}", flush=True)
        err = clone_at_rev(name, remote, rev, repo_dir)
        if err:
            outcome.issue = err
            return outcome
        outcome.present = True
        outcome.cloned_now = True
    else:
        head_proc = run_git(["rev-parse", "HEAD"], repo_dir)
        head = head_proc.stdout.strip() if head_proc.returncode == 0 else ""
        if head and head != rev:
            outcome.rev_drift = f"rev-drift (have {head[:10]}, want {rev[:10]})"

    if "typescript" not in languages:
        return outcome

    if not has_nontest_ts_files(repo_dir):
        outcome.issue = "no-nontest-ts-files"
        return outcome
    if not has_any_tsconfig(repo_dir):
        outcome.issue = "no-tsconfig"
        return outcome

    has_nm = (repo_dir / "node_modules").is_dir()
    if not has_nm and not skip_install:
        if not (repo_dir / "package.json").is_file():
            outcome.issue = "no-root-package-json"
            return outcome
        if dry_run:
            try:
                plan = select_install_plan(repo_dir)
                outcome.issue = f"missing-node_modules (would run {plan.label})"
            except (OSError, json.JSONDecodeError) as exc:
                outcome.issue = f"invalid package.json: {exc}"
            return outcome
        try:
            plan_label = select_install_plan(repo_dir).label
        except (OSError, json.JSONDecodeError) as exc:
            outcome.issue = f"invalid package.json: {exc}"
            return outcome
        print(f"[install] {name} ({plan_label})", flush=True)
        ok, err = install_ts_deps(repo_dir)
        if ok:
            outcome.installed_now = True
            has_nm = True
        else:
            outcome.issue = err

    if has_nm:
        outcome.ts_qualified = True
    elif not outcome.issue:
        outcome.issue = "missing-node_modules"
    return outcome


def print_summary(outcomes: list[RepoOutcome]) -> None:
    by_role: dict[str, Counter[str]] = {}
    for item in outcomes:
        counts = by_role.setdefault(item.role, Counter())
        counts["total"] += 1
        if item.present:
            counts["present"] += 1
        else:
            counts["missing"] += 1
        if item.cloned_now:
            counts["cloned"] += 1
        if item.installed_now:
            counts["installed"] += 1
        if "typescript" in item.languages:
            counts["ts_total"] += 1
            if item.ts_qualified:
                counts["ts_qualified"] += 1
            else:
                counts["ts_incomplete"] += 1

    print("\nSummary:")
    for role in sorted(by_role):
        c = by_role[role]
        print(
            f"  {role:18s} total={c['total']:3d} present={c['present']:3d} missing={c['missing']:2d} "
            f"| ts_total={c['ts_total']:2d} ts_qualified={c['ts_qualified']:2d} ts_incomplete={c['ts_incomplete']:2d}"
        )

    incomplete = [item for item in outcomes if item.issue]
    if incomplete:
        print(f"\nIncomplete / Failed ({len(incomplete)}):")
        for item in incomplete:
            print(f"  - {item.role}:{item.name}: {item.issue}")

    drifted = [item for item in outcomes if item.rev_drift]
    if drifted:
        print(f"\nRevision Drift ({len(drifted)}):")
        for item in drifted:
            print(f"  - {item.role}:{item.name}: {item.rev_drift}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare and audit code-health measurement corpus.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="Path to corpus.json")
    parser.add_argument("--root", type=Path, default=DEFAULT_CLONE_ROOT, help="Clone root directory")
    parser.add_argument("--role", help="Only process entries with this role")
    parser.add_argument("--filter", help="Comma-separated repo names to process")
    parser.add_argument("--skip-install", action="store_true", help="Do not install TS dependencies")
    parser.add_argument("--dry-run", action="store_true", help="Report planned work without modifying disk")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    payload = json.loads(args.corpus.read_text(encoding="utf-8"))
    clones = payload.get("clones", [])
    name_filter = {part.strip() for part in args.filter.split(",") if part.strip()} if args.filter else None

    selected = [
        entry
        for entry in clones
        if (not args.role or entry.get("role") == args.role)
        and (name_filter is None or entry.get("name") in name_filter)
    ]

    if not args.dry_run:
        args.root.mkdir(parents=True, exist_ok=True)

    outcomes = [prepare_entry(entry, args.root, args.skip_install, args.dry_run) for entry in selected]
    print_summary(outcomes)
    failed = any(not item.present or ("typescript" in item.languages and not item.ts_qualified and not args.dry_run and not args.skip_install) for item in outcomes)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
