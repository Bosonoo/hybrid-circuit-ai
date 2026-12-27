"""RELAYCAR. From public RAILPASS predictions only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_relaycar_public import read
import report


def emit():
    t=read()
    for key,rows in t.items():
        for j in range(0,len(rows),600):
            report.output(f"relaycar_{key}_{j//600+1:03d}.csv",rows[j:j+600])
    print("RELAYCAR",len(t["counts"]),t["verdict"])
