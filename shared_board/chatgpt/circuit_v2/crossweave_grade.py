"""Supply the one missing standard-library import to the frozen CROSSWEAVE reporter.

The archived runner includes its own source digest in each of twelve receipts.
Keeping its bytes intact permits the original code, trajectory and weight checks.
"""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crossweave_run as archived


def main(home):
    assert "defaultdict" not in vars(archived)
    archived.defaultdict=defaultdict
    try:archived.grade(home)
    finally:del archived.defaultdict


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main(Path(sys.argv[1]))
