"""Evaluate TRUSS with unaltered PROMPTER scoring, inputs, cuts and slow-path receipts."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import truss_fit as train
import prompter_run as baseline
from truss_fit import ARMS,MODES,sha,pin,guard,place


def code():
    return dict(before=pin(baseline.cue.code()),experiment=pin(train.code()),adapter=sha(Path(__file__)),
                run=sha(Path(baseline.__file__)))


def run(h,out,i,phase):
    # Only the experiment table, output path, provenance and loader are local overrides.
    with patch.multiple(baseline,train=train,ARMS=ARMS,MODES=MODES,guard=guard,place=place,code=code):
        baseline.run(h,out,i,phase)


if __name__=="__main__":
    train.setup()
    for v in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
