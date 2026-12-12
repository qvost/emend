"""Prepare, run or inspect the frozen assay.

Run exits 0 after both task gates pass, 2 for a valid negative task result,
and 3 for operational or evidence failure. Preparation and inspection load no model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from emend.assay import (
    AssayAdmissionError,
    AssayArtifactError,
    inspect_manifest,
    inspect_report,
    prepare_assay,
    run_assay,
)
from emend.study import _encode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare", help="Seal fixtures with local tokenizer and execution evidence."
    )
    prepare.add_argument("--snapshot", type=Path, required=True)
    prepare.add_argument("--evidence", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--seed", type=int, default=0)
    prepare.add_argument("--task-version", type=int, choices=(1, 2), default=1)
    prepare.add_argument(
        "--prior-report",
        type=Path,
        help="First attempt's index.json, required for version two.",
    )
    run = commands.add_parser(
        "run", help="Run calibration and conditionally evaluation with one model load."
    )
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    inspect = commands.add_parser(
        "inspect", help="Check artifact hashes, counts and decision arithmetic."
    )
    target = inspect.add_mutually_exclusive_group(required=True)
    target.add_argument("--manifest", type=Path)
    target.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            path = prepare_assay(
                snapshot=args.snapshot,
                evidence=args.evidence,
                output=args.output,
                seed=args.seed,
                task_version=args.task_version,
                prior_report=args.prior_report,
            )
            summary = inspect_manifest(path)
            summary["path"] = path
        elif args.command == "inspect":
            summary = (
                inspect_manifest(args.manifest)
                if args.manifest is not None
                else inspect_report(args.report)
            )
        else:
            report = run_assay(manifest=args.manifest, output=args.output)
            print(
                _encode(
                    {
                        "status": report.status,
                        "artifacts": report.artifacts,
                        "counts": report.counts,
                    }
                ).decode("ascii")
            )
            return (
                0
                if report.status == "passed"
                else 2
                if report.status == "negative"
                else 3
            )
        print(_encode(summary).decode("ascii"))
        return 0
    except AssayArtifactError as error:
        print(
            _encode(
                {
                    "status": "failed",
                    "error": "artifact publication failed; partial report retained in exception",
                    "primary_error": error.report.primary_error,
                    "cleanup_errors": error.report.cleanup_errors,
                }
            ).decode("ascii")
        )
        return 3
    except AssayAdmissionError as error:
        print(_encode({"status": "failed", "error": str(error)}).decode("ascii"))
        return 3
    except (OSError, ImportError) as error:
        print(
            _encode(
                {
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "error": "local artifact or runtime dependency unavailable",
                }
            ).decode("ascii")
        )
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
