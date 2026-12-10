"""
Run pylint on tencirlab/, tests/, and scripts/ together, and on each
reproduction folder in a separate run.

Every reproduction has modules named main and figures. A single pylint run
resolves each name to one file, so it would check one reproduction's imports
against another's; a separate run per folder keeps each to its own.

    python scripts/lint.py
"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from check_meta import ROOT, reproduction_dirs


def pylint(targets):
    return subprocess.run(
        [sys.executable, "-m", "pylint", "--score=n", "--persistent=n", *targets],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def main():
    runs = [["tencirlab", "tests", "scripts"]]
    runs += [[str(d.relative_to(ROOT))] for d in reproduction_dirs()]
    with ThreadPoolExecutor() as pool:
        results = list(pool.map(pylint, runs))
    for result in results:
        print(result.stdout + result.stderr, end="")
    failed = sum(result.returncode != 0 for result in results)
    print(f"pylint: {len(runs) - failed} of {len(runs)} runs passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
