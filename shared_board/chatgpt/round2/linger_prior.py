"""CA1R. Original tests and thresholds. Same checks on archived metadata."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cascade_report import report
from lessons import HERE,load_json

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    rows = report(p.parse_args().export,"CA1R")
    for name,(meta,_,_) in rows.items():
        old = load_json(HERE/"results"/"CA1"/f"CA1_{name}_result.json")["meta"]
        for k in ("model_parent","batch","total","state","peak","updates"):
            assert meta[k]==old[k]
