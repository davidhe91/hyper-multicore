# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Command-line interface for standalone local programs."""

import argparse
import json
from pathlib import Path

from .delivery import package, verify
from .external import build, prepare


def main():
    """Plan, compile, publish or verify trusted local components."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Read source files without executing them")
    compile_op = commands.add_parser("build", help="Run trusted component build.py scripts")
    for command in (plan, compile_op):
        command.add_argument("--component", action="append", type=Path, required=True)
        command.add_argument("--toolchain", required=True)
    plan.add_argument("--target", required=True)
    plan.add_argument("--out", type=Path, required=True)
    compile_op.add_argument("--plan", type=Path, required=True)
    compile_op.add_argument("--workdir", type=Path, required=True)
    publish = commands.add_parser("package", help="Build a platform wheel with a private C ABI")
    publish.add_argument("--workdir", type=Path, required=True)
    publish.add_argument("--name", required=True)
    publish.add_argument("--version", required=True)
    publish.add_argument("--out", type=Path, required=True)
    inspect = commands.add_parser("verify", help="Check product files without importing them")
    inspect.add_argument("--target", required=True)
    inspect.add_argument("--product", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        document = prepare(args.component, args.target, args.toolchain)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(document, indent=2, sort_keys=True), encoding="utf-8")
    elif args.command == "build":
        roots = [path.resolve() for path in args.component]
        build(roots, json.loads(args.plan.read_text(encoding="utf-8")), args.workdir.resolve(), args.toolchain)
    elif args.command == "package":
        print(package(args.workdir, args.out, args.name, args.version))
    else:
        print(json.dumps(verify(args.product, args.target), indent=2))
