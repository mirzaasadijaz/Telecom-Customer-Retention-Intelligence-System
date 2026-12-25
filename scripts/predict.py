"""Score a customer CSV and write a ranked retention list.

Example:
    python scripts/predict.py customers.csv outputs/ranked.csv --top 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn.artifacts import ArtifactError, load_bundle  # noqa: E402
from churn.predict import score_batch, to_csv_bytes  # noqa: E402
from churn.schema import read_customer_csv  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threshold", type=float, help="default: the validated threshold")
    parser.add_argument("--top", type=int, help="keep only the N highest scores")
    parser.add_argument(
        "--skip-invalid", action="store_true", help="score valid rows even if others fail checks"
    )
    args = parser.parse_args(argv)

    try:
        frame = read_customer_csv(args.input)
        result = score_batch(load_bundle(), frame, args.threshold)
        payload = to_csv_bytes(result.ranked, args.top)
    except (ArtifactError, OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    issues = result.validation.issues
    if len(issues):
        print(f"{result.validation.n_rejected} row(s) failed validation:", file=sys.stderr)
        # Row and column only, so customer data stays out of logs.
        print(issues[["row", "column", "problem"]].head(20).to_string(index=False), file=sys.stderr)
        if not args.skip_invalid:
            print("Nothing written. Fix the rows or pass --skip-invalid.", file=sys.stderr)
            return 1
    for warning in result.validation.warnings:
        print(f"Warning: {warning}", file=sys.stderr)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)
    print(f"Scored {len(result.ranked):,} customers; results are in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
