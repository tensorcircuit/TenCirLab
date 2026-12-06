"""
Reproduction of
"Ensemble phase transitions in measurement-unitary hybrid quantum circuits"
Link: https://arxiv.org/abs/2611.17322

Description:
This script reproduces Figures 2–4 using TenCirLab components.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import clifford_scan
import figures
import haar_scan
import replay_size
import size_report
from tencirlab.reproduction_io import add_output_argument, output_directory

HERE = Path(__file__).resolve().parent
SIZE_CIRCUITS = HERE / "reference" / "figure2b_circuits.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=("test", "default"), default="default")
    add_output_argument(parser)
    parser.add_argument(
        "--workers", type=int, help="Number of independent Clifford workers."
    )
    parser.add_argument(
        "--records", type=Path, help="Save or resume the base circuit records here."
    )
    parser.add_argument(
        "--size-circuits",
        type=Path,
        help="Use these paper-size observations instead of the scale-specific source.",
    )
    args = parser.parse_args()
    test = args.scale == "test"
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    records = args.records
    if records is not None:
        records = output_directory(parser, __file__, records, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        records = records or Path(tmp)
        records.mkdir(parents=True, exist_ok=True)
        small = test and args.size_circuits is None
        circuits = args.size_circuits or SIZE_CIRCUITS
        design = list(replay_size.test_design()) if small else None
        if small:
            circuits = records / "test_size_circuits.csv"
            replay_size.write_records(design, circuits, mode="w")
        shared, size_tables = size_report.report(
            circuits, out, repeats=128 if test else 10000, small_design=design
        )
        clifford_scan.run(args.scale, records, args.workers or (1 if test else 8))
        for part in ("te", "pe", "convergence"):
            grid = haar_scan.plan(args.scale, part)
            if part == "te":
                grid = {
                    n: (
                        count,
                        shots,
                        [
                            r
                            for r in rates
                            if any(
                                (n, r, target) not in shared
                                for target in ("te_h", "te_i")
                            )
                        ],
                    )
                    for n, (count, shots, rates) in grid.items()
                }
            haar_scan.run(part, records, grid)
        figures.plot(out, args.scale, records, shared, size_tables)


if __name__ == "__main__":
    main()
