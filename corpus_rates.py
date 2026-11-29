"""Per-rule hit rates over the corpus in corpus.json. Internal measurement, not shipped.

Usage:
    python3 corpus_rates.py CLONE_ROOT [CLONE_ROOT ...]
        [--tool ast-grep|ruff|shell|all]
        [--lang rust|python|bash|json|yaml|markdown|all]
        [--samples N]
        [--skip-missing]
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

REPOSITORY = Path(__file__).resolve().parent
CORPUS_PATH = REPOSITORY / "corpus.json"
RUFF_PRESET = REPOSITORY / "presets" / "python" / "ruff.toml"
AST_GREP_CONFIGS = ("sgconfig.yml", "sgconfig-off.yml")
SHELL_MAX_LINES = 400

SHEBANG_RE = re.compile(
    rb"^#!\s*(?:/usr/bin/env(?:\s+-\S+)*\s+|/\S*/)([a-zA-Z0-9._-]+)(?:\s|$)"
)
RULE_ID_RE = re.compile(r"^id:\s*(\S+)", re.MULTILINE)
RULE_LANG_RE = re.compile(r"^language:\s*(\S+)", re.MULTILINE)


@dataclass(frozen=True)
class LanguageSpec:
    corpus_tag: str | None
    globs: tuple[str, ...]


LANGUAGE_SPECS: dict[str, LanguageSpec] = {
    "rust": LanguageSpec(corpus_tag="rust", globs=("*.rs",)),
    "python": LanguageSpec(corpus_tag="python", globs=("*.py",)),
    "bash": LanguageSpec(corpus_tag=None, globs=("*.sh", "*.bash")),
    "json": LanguageSpec(corpus_tag=None, globs=("*.json",)),
    "yaml": LanguageSpec(corpus_tag=None, globs=("*.yml", "*.yaml")),
    "markdown": LanguageSpec(corpus_tag=None, globs=("*.md", "*.markdown")),
}

CONFIG_RULE_DIRS = {
    "sgconfig.yml": REPOSITORY / "code_health" / "rules",
    "sgconfig-off.yml": REPOSITORY / "code_health" / "rules-off",
}


def load_rule_ids() -> dict[str, dict[str, list[str]]]:
    by_config: dict[str, dict[str, list[str]]] = {}
    for config_name, rules_root in CONFIG_RULE_DIRS.items():
        by_lang: dict[str, list[str]] = defaultdict(list)
        for rule_file in sorted(rules_root.rglob("*.yml")):
            text = rule_file.read_text(encoding="utf-8")
            id_match = RULE_ID_RE.search(text)
            lang_match = RULE_LANG_RE.search(text)
            if not id_match or not lang_match:
                raise SystemExit(f"Missing id or language in {rule_file}")
            rule_id = id_match.group(1).strip("\"'")
            lang = lang_match.group(1).strip("\"'").lower()
            by_lang[lang].append(rule_id)
        by_config[config_name] = dict(by_lang)
    return by_config


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure code-health rule and preset hit rates across corpus.json."
    )
    parser.add_argument(
        "clone_roots",
        metavar="CLONE_ROOT",
        nargs="+",
        type=Path,
        help="Directory holding cloned corpus repositories.",
    )
    parser.add_argument(
        "--tool",
        choices=("ast-grep", "ruff", "shell", "all"),
        default="all",
        help="Tool measurement to run (default: all).",
    )
    parser.add_argument(
        "--lang",
        choices=(*LANGUAGE_SPECS, "all"),
        default="all",
        help="Language filter to measure (default: all).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Maximum present repositories to sample per role in each scope.",
    )
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Skip missing corpus clones quietly with a summary on stderr.",
    )
    args = parser.parse_args(argv)
    if args.samples is not None and args.samples <= 0:
        parser.error("--samples must be positive")
    if args.tool == "ruff" and args.lang not in ("python", "all"):
        parser.error("--tool ruff only supports --lang python or all")
    if args.tool == "shell" and args.lang not in ("bash", "all"):
        parser.error("--tool shell only supports --lang bash or all")
    return args


def resolve_clone_dirs(
    clones: list[dict[str, Any]],
    clone_roots: list[Path],
    skip_missing: bool,
) -> dict[str, Path]:
    clone_dirs: dict[str, Path] = {}
    missing: list[str] = []
    for clone in clones:
        name = clone["name"]
        found = next((root / name for root in clone_roots if (root / name).is_dir()), None)
        if found is None:
            missing.append(name)
        else:
            clone_dirs[name] = found
    if not clone_dirs:
        roots_text = ", ".join(str(root) for root in clone_roots)
        raise SystemExit(f"No corpus clones found under: {roots_text}")
    if missing:
        prefix = "Skipped" if skip_missing else "warning: skipped"
        preview = ", ".join(missing[:10])
        suffix = f", ... (+{len(missing) - 10} more)" if len(missing) > 10 else ""
        print(
            f"{prefix} {len(missing)} missing clone(s): {preview}{suffix}",
            file=sys.stderr,
        )
    return clone_dirs


def select_scope_clones(
    clones: list[dict[str, Any]],
    clone_dirs: dict[str, Path],
    corpus_tag: str | None,
    samples: int | None,
) -> list[dict[str, Any]]:
    per_role_counts: Counter[str] = Counter()
    selected: list[dict[str, Any]] = []
    for clone in clones:
        if clone["name"] not in clone_dirs:
            continue
        if corpus_tag is not None and corpus_tag not in clone["languages"]:
            continue
        role = clone["role"]
        if samples is not None and per_role_counts[role] >= samples:
            continue
        per_role_counts[role] += 1
        selected.append(clone)
    if not selected:
        scope_label = corpus_tag or "all"
        raise SystemExit(f"No present clones matched scope '{scope_label}'")
    return selected


def count_tracked_files(repo_dir: Path, globs: tuple[str, ...]) -> int:
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", *globs],
        cwd=repo_dir,
        capture_output=True,
        check=True,
    ).stdout
    return sum(1 for entry in listed.split(b"\0") if entry)


def scan_ast_grep(
    repo_dir: Path,
    config_name: str,
    filter_ids: list[str] | None,
) -> list[tuple[str, str]]:
    cmd = [
        "ast-grep",
        "scan",
        "-c",
        str(REPOSITORY / "code_health" / config_name),
        "--json=stream",
    ]
    if filter_ids is not None:
        pattern = "|".join(re.escape(rule_id) for rule_id in filter_ids)
        cmd.extend(["--filter", f"^({pattern})$"])
    cmd.append(".")
    scanned = subprocess.run(
        cmd,
        cwd=repo_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if scanned.returncode not in (0, 1):
        raise SystemExit(
            f"{repo_dir.name}: ast-grep ({config_name}) exited {scanned.returncode}: "
            f"{scanned.stderr.strip()}"
        )
    matches: list[tuple[str, str]] = []
    for line in scanned.stdout.splitlines():
        if not line:
            continue
        payload = json.loads(line)
        matches.append((payload["language"].lower(), payload["ruleId"]))
    return matches


def scan_ruff(repo_dir: Path) -> Counter[str]:
    scanned = subprocess.run(
        [
            "uvx",
            "ruff@0.15.12",
            "check",
            "--no-cache",
            "--config",
            str(RUFF_PRESET),
            "--output-format",
            "json",
            ".",
        ],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if scanned.returncode not in (0, 1):
        raise SystemExit(
            f"{repo_dir.name}: ruff exited {scanned.returncode}: {scanned.stderr.strip()}"
        )
    diagnostics = json.loads(scanned.stdout) if scanned.stdout.strip() else []
    return Counter(entry.get("code") or "invalid-syntax" for entry in diagnostics)


def scan_shell_sizes(repo_dir: Path) -> tuple[int, int]:
    listed = subprocess.run(
        ["git", "ls-files", "-s", "-z"],
        cwd=repo_dir,
        capture_output=True,
        check=True,
    ).stdout
    script_count = 0
    oversized_count = 0
    for entry in listed.split(b"\0"):
        if not entry:
            continue
        meta, raw_path = entry.split(b"\t", 1)
        mode = meta.split(b" ", 1)[0]
        if mode not in (b"100644", b"100755"):
            continue
        rel_path = raw_path.decode("utf-8", errors="replace")
        is_sh_ext = rel_path.endswith(".sh")
        if not (is_sh_ext or mode == b"100755" or "." not in Path(rel_path).name):
            continue
        candidate = repo_dir / rel_path
        if not candidate.is_file():
            continue
        with candidate.open("rb") as handle:
            first_line = handle.readline(256)
            if not is_sh_ext:
                match = SHEBANG_RE.match(first_line)
                if not match or match.group(1) not in (b"sh", b"bash"):
                    continue
            handle.seek(0)
            line_count = sum(1 for _ in handle)
        script_count += 1
        if line_count > SHELL_MAX_LINES:
            oversized_count += 1
    return script_count, oversized_count


def format_rate(hit_count: int, file_count: int) -> str:
    if file_count == 0:
        return "n/a"
    return f"{hit_count / file_count * 1000:.1f}"


def print_rate_table(
    heading: str,
    repo_counts: Counter[str],
    file_counts: Counter[str],
    rule_hits: Counter[tuple[str, str]],
) -> None:
    roles = sorted(file_counts)
    summary = "; ".join(
        f"{role}: {repo_counts[role]} repos, {file_counts[role]} files" for role in roles
    )
    print(f"\n== {heading} ({summary}) ==")
    rules = sorted({rule for _, rule in rule_hits})
    if not rules:
        print("(no findings)")
        return
    col_width = max(34, max(len(rule) for rule in rules) + 2)
    print("rule".ljust(col_width) + "".join(f"{role + ' /1k files':>28}" for role in roles))
    for rule in rules:
        cells = "".join(f"{format_rate(rule_hits[role, rule], file_counts[role]):>28}" for role in roles)
        print(rule.ljust(col_width) + cells)


def run_ast_grep_measurements(
    ast_langs: list[str],
    scope_clones: dict[str | None, list[dict[str, Any]]],
    clone_dirs: dict[str, Path],
    rule_ids_by_config: dict[str, dict[str, list[str]]],
) -> None:
    repo_langs: dict[str, set[str]] = defaultdict(set)
    repo_roles: dict[str, str] = {}
    for lang in ast_langs:
        tag = LANGUAGE_SPECS[lang].corpus_tag
        for clone in scope_clones[tag]:
            repo_langs[clone["name"]].add(lang)
            repo_roles[clone["name"]] = clone["role"]

    repo_counts: dict[str, Counter[str]] = defaultdict(Counter)
    file_counts: dict[str, Counter[str]] = defaultdict(Counter)
    hits: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)

    for repo_name, active_langs in repo_langs.items():
        repo_dir = clone_dirs[repo_name]
        role = repo_roles[repo_name]
        for lang in active_langs:
            repo_counts[lang][role] += 1
            file_counts[lang][role] += count_tracked_files(repo_dir, LANGUAGE_SPECS[lang].globs)

        for config_name in AST_GREP_CONFIGS:
            config_rules = rule_ids_by_config[config_name]
            selected_ids = [
                rule_id for lang in sorted(active_langs) for rule_id in config_rules.get(lang, ())
            ]
            if not selected_ids:
                continue
            use_filter = None if active_langs >= set(config_rules) else selected_ids
            for matched_lang, rule_id in scan_ast_grep(repo_dir, config_name, use_filter):
                if matched_lang in active_langs:
                    hits[matched_lang][role, rule_id] += 1

    for lang in ast_langs:
        print_rate_table(f"ast-grep: {lang}", repo_counts[lang], file_counts[lang], hits[lang])


def run_ruff_measurements(
    python_clones: list[dict[str, Any]],
    clone_dirs: dict[str, Path],
) -> None:
    repo_counts: Counter[str] = Counter()
    file_counts: Counter[str] = Counter()
    hits: Counter[tuple[str, str]] = Counter()
    for clone in python_clones:
        repo_dir = clone_dirs[clone["name"]]
        role = clone["role"]
        repo_counts[role] += 1
        file_counts[role] += count_tracked_files(repo_dir, LANGUAGE_SPECS["python"].globs)
        for code, count in scan_ruff(repo_dir).items():
            hits[role, code] += count
    print_rate_table("ruff: python", repo_counts, file_counts, hits)


def run_shell_measurements(
    general_clones: list[dict[str, Any]],
    clone_dirs: dict[str, Path],
) -> None:
    repo_counts: Counter[str] = Counter()
    script_counts: Counter[str] = Counter()
    hits: Counter[tuple[str, str]] = Counter()
    for clone in general_clones:
        repo_dir = clone_dirs[clone["name"]]
        role = clone["role"]
        scripts, oversized = scan_shell_sizes(repo_dir)
        repo_counts[role] += 1
        script_counts[role] += scripts
        if oversized:
            hits[role, f"shell-gt-{SHELL_MAX_LINES}-lines"] += oversized
    print_rate_table(f"shell: >{SHELL_MAX_LINES} lines", repo_counts, script_counts, hits)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    clones: list[dict[str, Any]] = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))["clones"]

    ast_langs: list[str] = []
    if args.tool in ("ast-grep", "all"):
        ast_langs = list(LANGUAGE_SPECS) if args.lang == "all" else [args.lang]
    run_ruff = args.tool in ("ruff", "all") and args.lang in ("python", "all")
    run_shell = args.tool in ("shell", "all") and args.lang in ("bash", "all")

    needed_tags: set[str | None] = {LANGUAGE_SPECS[lang].corpus_tag for lang in ast_langs}
    if run_ruff:
        needed_tags.add("python")
    if run_shell:
        needed_tags.add(None)

    candidate_clones = [
        clone
        for clone in clones
        if None in needed_tags or any(tag in clone["languages"] for tag in needed_tags if tag)
    ]
    clone_dirs = resolve_clone_dirs(candidate_clones, args.clone_roots, args.skip_missing)
    scope_clones = {
        tag: select_scope_clones(clones, clone_dirs, tag, args.samples) for tag in needed_tags
    }

    if ast_langs:
        run_ast_grep_measurements(ast_langs, scope_clones, clone_dirs, load_rule_ids())
    if run_ruff:
        run_ruff_measurements(scope_clones["python"], clone_dirs)
    if run_shell:
        run_shell_measurements(scope_clones[None], clone_dirs)


if __name__ == "__main__":
    main()
