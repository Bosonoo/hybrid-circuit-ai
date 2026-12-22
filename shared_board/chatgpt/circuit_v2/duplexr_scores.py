"""DUPLEXR. Preserve all factorial controls at the same granularity as DUPLEX."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import duplexr_run as revised
from duplex_scores import tables


def emit():
    tables(revised)


if __name__=="__main__":
    emit()
