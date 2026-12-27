"""Complete the original HEMSTITCH grade after loading sorted JSON into the original CSV order."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hemstitch_read as run

FIELDS = "seed arm panel j exact sham single zero route quiet tie different gap_ppb".split()
original = run.read


def load_in_capture_order(path):
    record = original(path)
    if path.name=="exam.json":
        items = record["items"]
        for row in items:
            assert set(row)==set(FIELDS)
        ordered = [{k:row[k] for k in FIELDS} for row in items]
        assert items==ordered
        assert run.score.proof(ordered)==record["evidence"]
        record["items"] = ordered
    return record


def audit(out):
    # Leave all private recordings, source signatures and criteria as frozen.
    try:
        run.read = load_in_capture_order
        run.grade(out)
    finally:
        run.read = original


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    audit(Path(sys.argv[1]))
