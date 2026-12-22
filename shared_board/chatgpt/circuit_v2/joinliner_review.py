"""Run the sealed JOINLINER study with its missing examiner import.

The first pilot wrote its physical tapes but the audit could not resolve the
page splitter. The actor and scorer are unchanged. Reuse the same splitter
that the boundary audit already uses in joinliner_run.edges.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import joinliner_run as original


def connect():
    cases=original.task
    if not hasattr(cases,"pg"):
        cases.pg=cases.original.pg
    assert cases.pg is cases.original.pg
    return original


if __name__=="__main__":
    connect().run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
