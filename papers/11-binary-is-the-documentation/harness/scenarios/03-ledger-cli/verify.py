#!/usr/bin/env python3
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from verify_lib import make_verifier_from_args

v = make_verifier_from_args()
v.check_manifest()
v.check_faber_check()
v.check_faber_test(min_passed=2)

bin_path = os.path.join(v.workspace, "dist", "ledger")
bin_exists = os.path.isfile(bin_path) and os.access(bin_path, os.X_OK)
v.record("binary_exists", bin_exists, "" if bin_exists else "dist/ledger missing or not executable")

if bin_exists:
    db = os.path.join(v.workspace, "_verify_ledger.dat")
    if os.path.exists(db):
        os.remove(db)

    v.check_run_exact("list_empty", [db, "list"], "empty", binary=bin_path)
    v.check_run_exact("summary_empty", [db, "summary"], "total: 0", binary=bin_path)
    v.check_run_exact(
        "add_1",
        [db, "add", "food", "1250", "coffee", "and", "bagel"],
        "added: food 1250 coffee and bagel",
        binary=bin_path,
    )
    v.check_run_exact(
        "add_2",
        [db, "add", "travel", "4500", "train", "ticket"],
        "added: travel 4500 train ticket",
        binary=bin_path,
    )
    v.check_run_exact(
        "add_3",
        [db, "add", "food", "800", "lunch"],
        "added: food 800 lunch",
        binary=bin_path,
    )
    v.check_run_exact(
        "add_4",
        [db, "add", "books", "1999", "compilers"],
        "added: books 1999 compilers",
        binary=bin_path,
    )
    v.check_run_exact(
        "list_4",
        [db, "list"],
        (
            "1. [food] 1250 coffee and bagel\n"
            "2. [travel] 4500 train ticket\n"
            "3. [food] 800 lunch\n"
            "4. [books] 1999 compilers"
        ),
        binary=bin_path,
    )
    v.check_run_exact(
        "summary_4",
        [db, "summary"],
        "total: 8549\nbooks: 1999\nfood: 2050\ntravel: 4500",
        binary=bin_path,
    )
    v.check_run_exact("remove_2", [db, "remove", "2"], "removed: 2", binary=bin_path)
    v.check_run_exact(
        "list_after_remove",
        [db, "list"],
        (
            "1. [food] 1250 coffee and bagel\n"
            "2. [food] 800 lunch\n"
            "3. [books] 1999 compilers"
        ),
        binary=bin_path,
    )
    v.check_run_exact(
        "summary_after_remove",
        [db, "summary"],
        "total: 4049\nbooks: 1999\nfood: 2050",
        binary=bin_path,
    )
    v.check_run_nonzero("remove_oob", [db, "remove", "99"], binary=bin_path)
    v.check_run_nonzero("unknown_cmd", [db, "bogus"], binary=bin_path)

    if os.path.exists(db):
        os.remove(db)
else:
    v.record("binary_cli_suite", False, "skipped because dist/ledger does not exist")

print(json.dumps(v.summary(), indent=2))
