"""Use the identical DIALECT examiner in an independent process, changing only the trained models."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import dialect_run as base
import handrail_fit as train
from handrail_fit import place,MODES,ARMS,guard,pin,sha,setup


def code():return dict(prior=pin(base.code()),fit=pin(train.code()),file=sha(Path(__file__)))


def run(h,out,i,mode):
    parent=code()
    with patch.multiple(base,train=train,place=place,guard=guard,ARMS=ARMS,MODES=MODES,code=lambda:parent):
        base.run(h,out,i,mode)
    assert code()==parent


if __name__=="__main__":
    setup()
    for k in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(k),sys.argv[3])
