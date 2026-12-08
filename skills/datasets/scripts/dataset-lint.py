#!/usr/bin/env python3
"""Mechanical pre-review and pre-publish linter for proof/datasets/<slug>/.

Stdlib-only Python 3.11+ validator enforcing Hugging Face Hub Dataset Card
YAML structure, uniform scalar JSONL schemas (for auto-Parquet / Dataset
Viewer compatibility), manifest/source-run SHA-256 provenance, staged bundle
checksums, and public-repository hygiene.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

PLACEHOLDER_RE = re.compile(r"\b(?:TODO|TBD|FIXME|XXX)\b")
LOCAL_PATH_RE = re.compile(r"(?:file://|(?:^|[\s\"'`(=])/(?:[Uu]sers|[Hh]ome|[Vv]olumes)/)")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
PARENT_REF_RE = re.compile(r"(?:^|/)\.\.(?:/|$)")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_frontmatter(readme_text: str) -> tuple[str | None, str]:
    """Extract leading YAML frontmatter block delimited by '---' lines."""
    lines = readme_text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, readme_text
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            return "\n".join(lines[1:idx]), "\n".join(lines[idx + 1 :])
    return None, readme_text


def parse_hf_yaml_metadata(frontmatter: str) -> tuple[dict[str, Any], list[str]]:
    """Parse the required Hugging Face Dataset Card YAML fields without PyYAML.

    Supports top-level scalar keys (`pretty_name`, `license`), top-level lists
    (`tags`, `task_categories`, `size_categories`), and the `configs:` list of
    mappings with `config_name`, optional `default`, and `data_files`.
    """
    errors: list[str] = []
    meta: dict[str, Any] = {"configs": []}
    lines = frontmatter.splitlines()
    i = 0

    def strip_quotes(val: str) -> str:
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            return val[1:-1]
        return val

    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if indent != 0:
            i += 1
            continue
        if ":" not in stripped:
            errors.append(f"README.md YAML line {i + 2}: expected 'key: value', got {stripped!r}")
            i += 1
            continue
        key, _, rest = stripped.partition(":")
        key = key.strip()
        rest = rest.strip()
        if key == "configs":
            i += 1
            current_cfg: dict[str, Any] | None = None
            in_data_files = False
            while i < len(lines):
                c_raw = lines[i]
                c_stripped = c_raw.strip()
                if not c_stripped or c_stripped.startswith("#"):
                    i += 1
                    continue
                c_indent = len(c_raw) - len(c_raw.lstrip(" "))
                if c_indent == 0:
                    break
                if c_stripped.startswith("- config_name:"):
                    if current_cfg is not None:
                        meta["configs"].append(current_cfg)
                    current_cfg = {
                        "config_name": strip_quotes(c_stripped.split(":", 1)[1]),
                        "default": False,
                        "data_files": [],
                    }
                    in_data_files = False
                elif current_cfg is not None and c_stripped.startswith("default:"):
                    val = strip_quotes(c_stripped.split(":", 1)[1]).lower()
                    current_cfg["default"] = val == "true"
                    in_data_files = False
                elif current_cfg is not None and c_stripped.startswith("data_files:"):
                    inline = c_stripped.split(":", 1)[1].strip()
                    if inline:
                        current_cfg["data_files"].append({"split": "test", "path": strip_quotes(inline)})
                        in_data_files = False
                    else:
                        in_data_files = True
                elif current_cfg is not None and in_data_files:
                    if c_stripped.startswith("- split:"):
                        current_cfg["data_files"].append(
                            {"split": strip_quotes(c_stripped.split(":", 1)[1]), "path": None}
                        )
                    elif c_stripped.startswith("- path:"):
                        current_cfg["data_files"].append(
                            {"split": "test", "path": strip_quotes(c_stripped.split(":", 1)[1])}
                        )
                    elif c_stripped.startswith("path:") and current_cfg["data_files"]:
                        current_cfg["data_files"][-1]["path"] = strip_quotes(c_stripped.split(":", 1)[1])
                    elif c_stripped.startswith("split:") and current_cfg["data_files"]:
                        current_cfg["data_files"][-1]["split"] = strip_quotes(c_stripped.split(":", 1)[1])
                i += 1
            if current_cfg is not None:
                meta["configs"].append(current_cfg)
            continue

        if rest:
            meta[key] = strip_quotes(rest)
            i += 1
        else:
            items: list[str] = []
            i += 1
            while i < len(lines):
                l_raw = lines[i]
                l_stripped = l_raw.strip()
                if not l_stripped or l_stripped.startswith("#"):
                    i += 1
                    continue
                l_indent = len(l_raw) - len(l_raw.lstrip(" "))
                if l_indent == 0:
                    break
                if l_stripped.startswith("- "):
                    items.append(strip_quotes(l_stripped[2:]))
                i += 1
            meta[key] = items

    return meta, errors


def scalar_type_name(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    if isinstance(val, float):
        return "float"
    if isinstance(val, str):
        return "str"
    if isinstance(val, list):
        return "list"
    if isinstance(val, dict):
        return "dict"
    return type(val).__name__


def check_text_hygiene(label: str, text: str, errors: list[str], *, check_placeholders: bool = True) -> None:
    for lineno, line in enumerate(text.splitlines(), 1):
        if LOCAL_PATH_RE.search(line):
            errors.append(f"{label}:{lineno}: local filesystem path or file:// URI leaked")
        if check_placeholders and PLACEHOLDER_RE.search(line):
            errors.append(f"{label}:{lineno}: unresolved placeholder marker found")


def validate_jsonl_split(
    split_path: Path,
    rel_label: str,
    known_receipts: set[str],
    allow_nested_columns: set[str],
    errors: list[str],
) -> int:
    """Validate flat uniform JSONL schema and return row count."""
    text = split_path.read_text(encoding="utf-8")
    if not text.strip():
        errors.append(f"{rel_label}: JSONL split is empty")
        return 0
    if not text.endswith("\n"):
        errors.append(f"{rel_label}: missing trailing newline")

    check_text_hygiene(rel_label, text, errors, check_placeholders=False)

    column_types: dict[str, str] = {}
    expected_keys: set[str] | None = None
    row_count = 0

    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            errors.append(f"{rel_label}:{lineno}: blank line inside JSONL split")
            continue
        try:
            row = json.loads(line, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-finite {c}")))
        except (json.JSONDecodeError, ValueError) as exc:
            errors.append(f"{rel_label}:{lineno}: invalid JSON or non-finite constant ({exc})")
            continue
        if not isinstance(row, dict):
            errors.append(f"{rel_label}:{lineno}: row must be a JSON object, got {type(row).__name__}")
            continue
        row_count += 1
        row_keys = set(row.keys())
        if expected_keys is None:
            expected_keys = row_keys
        elif row_keys != expected_keys:
            missing = sorted(expected_keys - row_keys)
            extra = sorted(row_keys - expected_keys)
            errors.append(
                f"{rel_label}:{lineno}: inconsistent column set (missing={missing}, extra={extra})"
            )

        for col, val in row.items():
            if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                errors.append(f"{rel_label}:{lineno}: column {col!r} has non-finite float")
                continue
            tname = scalar_type_name(val)
            if tname == "dict" and col not in allow_nested_columns:
                errors.append(
                    f"{rel_label}:{lineno}: column {col!r} contains nested object (flatten for HF Dataset Viewer)"
                )
                continue
            if tname == "list" and col not in allow_nested_columns:
                if any(isinstance(item, (dict, list)) for item in val):
                    errors.append(
                        f"{rel_label}:{lineno}: column {col!r} contains nested list/object elements"
                    )
                    continue
            if tname == "null":
                continue
            prev = column_types.get(col)
            if prev is None:
                column_types[col] = tname
            elif prev != tname:
                if {prev, tname} == {"int", "float"}:
                    column_types[col] = "float"
                else:
                    errors.append(
                        f"{rel_label}:{lineno}: column {col!r} mixes incompatible types {prev} and {tname}"
                    )

        if "raw_receipt" in row and known_receipts:
            raw_ref = row["raw_receipt"]
            if not isinstance(raw_ref, str) or raw_ref not in known_receipts:
                errors.append(
                    f"{rel_label}:{lineno}: raw_receipt {raw_ref!r} not declared in manifest.toml [[source_runs]]"
                )

    return row_count


def validate_manifest(
    dataset_dir: Path,
    repo_root: Path,
    errors: list[str],
) -> tuple[dict[str, Any], set[str]]:
    manifest_path = dataset_dir / "manifest.toml"
    if not manifest_path.is_file():
        errors.append(f"{manifest_path}: missing manifest.toml")
        return {}, set()
    raw_text = manifest_path.read_text(encoding="utf-8")
    check_text_hygiene("manifest.toml", raw_text, errors)
    try:
        manifest = tomllib.loads(raw_text)
    except tomllib.TOMLDecodeError as exc:
        errors.append(f"manifest.toml: TOML parse error ({exc})")
        return {}, set()

    for req in ("dataset_id", "version", "faber_release", "license"):
        if not manifest.get(req):
            errors.append(f"manifest.toml: missing required key {req!r}")

    dataset_id = str(manifest.get("dataset_id", ""))
    if dataset_id and not dataset_id.startswith("faberlang/"):
        errors.append(f"manifest.toml: dataset_id {dataset_id!r} must live under 'faberlang/'")

    source_runs = manifest.get("source_runs", [])
    if not isinstance(source_runs, list) or not source_runs:
        errors.append("manifest.toml: must declare at least one [[source_runs]] entry")
        return manifest, set()

    known_paths: set[str] = set()
    seen_dests: set[str] = set()
    for idx, entry in enumerate(source_runs):
        if not isinstance(entry, dict):
            errors.append(f"manifest.toml: source_runs[{idx}] must be a table")
            continue
        rel_path = entry.get("path")
        expected_sha = entry.get("sha256")
        raw_dest = entry.get("raw_dest")
        if not isinstance(rel_path, str) or not rel_path:
            errors.append(f"manifest.toml: source_runs[{idx}] missing 'path'")
            continue
        if PARENT_REF_RE.search(rel_path):
            errors.append(f"manifest.toml: source_runs[{idx}].path contains parent traversal ({rel_path!r})")
            continue
        known_paths.add(rel_path)
        src_file = repo_root / rel_path
        if not src_file.is_file():
            errors.append(f"manifest.toml: source_runs[{idx}].path does not exist ({rel_path})")
        else:
            actual_sha = sha256_file(src_file)
            if not isinstance(expected_sha, str) or not SHA256_HEX_RE.match(expected_sha):
                errors.append(f"manifest.toml: source_runs[{idx}] missing valid 64-hex 'sha256'")
            elif actual_sha != expected_sha:
                errors.append(
                    f"manifest.toml: sha256 mismatch for {rel_path} (manifest={expected_sha[:12]}, actual={actual_sha[:12]})"
                )
        if not isinstance(raw_dest, str) or not raw_dest.startswith("raw/"):
            errors.append(f"manifest.toml: source_runs[{idx}].raw_dest must start with 'raw/'")
        elif PARENT_REF_RE.search(raw_dest):
            errors.append(f"manifest.toml: source_runs[{idx}].raw_dest contains parent traversal ({raw_dest!r})")
        elif raw_dest in seen_dests:
            errors.append(f"manifest.toml: duplicate raw_dest {raw_dest!r}")
        else:
            seen_dests.add(raw_dest)

    return manifest, known_paths


def validate_readme_and_splits(
    dataset_dir: Path,
    known_receipts: set[str],
    allow_nested_columns: set[str],
    errors: list[str],
) -> list[str]:
    readme_path = dataset_dir / "README.md"
    if not readme_path.is_file():
        errors.append(f"{readme_path}: missing README.md Dataset Card")
        return []
    text = readme_path.read_text(encoding="utf-8")
    check_text_hygiene("README.md", text, errors)
    frontmatter, body = parse_frontmatter(text)
    if frontmatter is None:
        errors.append("README.md: missing YAML frontmatter delimited by '---'")
        return []
    if not body.strip():
        errors.append("README.md: Dataset Card markdown body is empty")

    meta, yaml_errors = parse_hf_yaml_metadata(frontmatter)
    errors.extend(yaml_errors)

    for req in ("pretty_name", "license", "tags"):
        if not meta.get(req):
            errors.append(f"README.md YAML: missing required field {req!r}")

    configs = meta.get("configs", [])
    if not configs:
        errors.append("README.md YAML: must declare at least one entry under 'configs:'")
        return []

    default_count = sum(1 for cfg in configs if cfg.get("default"))
    if default_count != 1:
        errors.append(f"README.md YAML: expected exactly 1 default config, found {default_count}")

    seen_names: set[str] = set()
    declared_files: list[str] = []
    for cfg in configs:
        name = cfg.get("config_name", "")
        if not name:
            errors.append("README.md YAML: config missing config_name")
            continue
        if name in seen_names:
            errors.append(f"README.md YAML: duplicate config_name {name!r}")
        seen_names.add(name)
        data_files = cfg.get("data_files", [])
        if not data_files:
            errors.append(f"README.md YAML: config {name!r} has no data_files")
            continue
        for df in data_files:
            rel_file = df.get("path")
            if not rel_file:
                errors.append(f"README.md YAML: config {name!r} has data_files entry without path")
                continue
            if PARENT_REF_RE.search(rel_file):
                errors.append(f"README.md YAML: config {name!r} path contains parent traversal ({rel_file!r})")
                continue
            declared_files.append(rel_file)
            split_path = dataset_dir / rel_file
            if not split_path.is_file():
                errors.append(f"README.md YAML: declared split {rel_file} does not exist")
                continue
            if split_path.suffix == ".jsonl":
                validate_jsonl_split(split_path, rel_file, known_receipts, allow_nested_columns, errors)

    return declared_files


def validate_staged_bundle(
    staged_dir: Path,
    manifest: dict[str, Any],
    repo_root: Path,
    declared_files: list[str],
    errors: list[str],
) -> None:
    if not staged_dir.is_dir():
        errors.append(f"{staged_dir}: staged directory does not exist")
        return

    for required in ("README.md", "manifest.toml", "SHA256SUMS.txt", *declared_files):
        if not (staged_dir / required).is_file():
            errors.append(f"staged bundle missing required file: {required}")

    for entry in manifest.get("source_runs", []):
        src = repo_root / entry["path"]
        dst = staged_dir / entry["raw_dest"]
        if not dst.is_file():
            errors.append(f"staged bundle missing raw mirror: {entry['raw_dest']}")
        elif src.is_file() and sha256_file(src) != sha256_file(dst):
            errors.append(f"staged raw mirror differs from source run: {entry['raw_dest']}")

    sums_path = staged_dir / "SHA256SUMS.txt"
    if sums_path.is_file():
        recorded: dict[str, str] = {}
        for lineno, line in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            parts = line.split(None, 1)
            if len(parts) != 2 or not SHA256_HEX_RE.match(parts[0]):
                errors.append(f"SHA256SUMS.txt:{lineno}: invalid checksum line")
                continue
            rel = parts[1].lstrip("*")
            recorded[rel] = parts[0]
            target = staged_dir / rel
            if not target.is_file():
                errors.append(f"SHA256SUMS.txt:{lineno}: listed file missing ({rel})")
            elif sha256_file(target) != parts[0]:
                errors.append(f"SHA256SUMS.txt:{lineno}: checksum mismatch for {rel}")

        actual_files = {
            p.relative_to(staged_dir).as_posix()
            for p in staged_dir.rglob("*")
            if p.is_file() and p.name != "SHA256SUMS.txt"
        }
        missing_from_sums = sorted(actual_files - set(recorded.keys()))
        if missing_from_sums:
            errors.append(f"SHA256SUMS.txt: omits staged files {missing_from_sums}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lint a proof/datasets/<slug>/ Hugging Face dataset.")
    parser.add_argument("--dataset-dir", required=True, type=Path, help="Path to datasets/<slug> directory")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Path to proof repository root (defaults to auto-detect above dataset-dir)",
    )
    parser.add_argument(
        "--staged-dir",
        type=Path,
        default=None,
        help="Optional external Hugging Face staging directory to verify raw/ copies and SHA256SUMS.txt",
    )
    args = parser.parse_args(argv)

    dataset_dir = args.dataset_dir.resolve()
    repo_root = args.repo_root.resolve() if args.repo_root else dataset_dir.parent.parent
    errors: list[str] = []

    if not dataset_dir.is_dir():
        print(f"ERROR: dataset directory does not exist: {dataset_dir}", file=sys.stderr)
        return 1

    manifest, known_receipts = validate_manifest(dataset_dir, repo_root, errors)
    allow_nested = set(manifest.get("allow_nested_columns", []))
    declared_files = validate_readme_and_splits(dataset_dir, known_receipts, allow_nested, errors)

    export_py = dataset_dir / "export.py"
    if export_py.is_file():
        check_text_hygiene("export.py", export_py.read_text(encoding="utf-8"), errors)

    if args.staged_dir is not None:
        validate_staged_bundle(args.staged_dir.resolve(), manifest, repo_root, declared_files, errors)

    if errors:
        print(f"dataset-lint: FAILED ({len(errors)} error(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    scope = f"{dataset_dir.name}" + (f" + staged {args.staged_dir.name}" if args.staged_dir else "")
    print(f"dataset-lint: ok ({scope}, {len(declared_files)} split(s), {len(known_receipts)} source run(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
