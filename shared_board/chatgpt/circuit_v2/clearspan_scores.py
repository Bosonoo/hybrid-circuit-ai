"""CLEARSPAN. Published counts only. Run after GROVER, FORKLINE and TRAMLINE."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from test_clearspan_public import collect


def emit():
    t=collect()
    assert len(t["totals"])>=30
    for key,rows in t.items():
        for j in range(0,len(rows),500):
            report.output(f"clearspan_{key}_{j//500+1:03d}.csv",rows[j:j+500])
    print("CLEARSPAN",len(t["totals"]),len(t["spans"]))


if __name__=="__main__":emit()
