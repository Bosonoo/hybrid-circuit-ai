"""Check the changed lessons, identical target assignments and distinct cue families."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rowbindr_fit import t
from test_rowbind import test_control


def test_revision():
    test_control()
    for k in range(8):
        masks=[]
        for r in ("job","name","object"):
            marker=t.ROLES[r][k%2]
            masks.append(t.PRACTICE[r][k].replace(marker,"@"))
        assert len(set(masks))==1
    assert len(t.suites())==5 and t.lock()==t.lock()


if __name__=="__main__":
    test_revision()
    print("ROWBINDR",t.lock())
