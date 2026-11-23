#!/usr/bin/env python3
"""CI verification script: validates Python syntax and YAML/JSON configuration files."""

import glob
import json
import os
import py_compile
import sys
import yaml


def check_python_syntax():
    print("=== 1. Checking Python Syntax ===")
    patterns = ["src/**/*.py", "tools/**/*.py", "tests/**/*.py"]
    py_files = []
    for pat in patterns:
        py_files.extend(glob.glob(pat, recursive=True))

    errors = 0
    for f in sorted(py_files):
        try:
            py_compile.compile(f, doraise=True)
        except py_compile.PyCompileError as e:
            print(f"::error file={f}::Syntax error: {e}")
            errors += 1
        except Exception as e:
            print(f"::error file={f}::Unexpected error: {e}")
            errors += 1

    print(f"-> Checked {len(py_files)} Python files. Syntax errors: {errors}\n")
    return errors


def check_configs():
    print("=== 2. Checking YAML & JSON Configs ===")
    yaml_files = glob.glob("configs/**/*.yaml", recursive=True) + glob.glob("configs/**/*.yml", recursive=True)
    json_files = glob.glob("configs/**/*.json", recursive=True)

    errors = 0
    for f in sorted(yaml_files):
        try:
            with open(f, "r", encoding="utf-8") as fp:
                yaml.safe_load(fp)
        except Exception as e:
            print(f"::error file={f}::YAML parsing error: {e}")
            errors += 1

    for f in sorted(json_files):
        try:
            with open(f, "r", encoding="utf-8") as fp:
                json.load(fp)
        except Exception as e:
            print(f"::error file={f}::JSON parsing error: {e}")
            errors += 1

    print(f"-> Checked {len(yaml_files)} YAML and {len(json_files)} JSON files. Config errors: {errors}\n")
    return errors


def main():
    py_errors = check_python_syntax()
    cfg_errors = check_configs()

    total_errors = py_errors + cfg_errors
    if total_errors > 0:
        print(f"FAILED: Found {total_errors} errors during validation.")
        sys.exit(1)

    print("SUCCESS: All Python files and configuration files passed validation.")
    sys.exit(0)


if __name__ == "__main__":
    main()
