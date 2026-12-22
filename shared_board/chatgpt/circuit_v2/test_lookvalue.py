"""LOOKVALUE. Exhaust the binary fork outcomes and check whole-invitation swaps."""
from pathlib import Path
import itertools
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lookvalue as v


def test_pairs():
    def row(yes,no,take,eligible):
        return dict(yes=yes,no=no,take=take,eligible=eligible,view=take,strict=0,
                    own=yes if take else no,benefit=yes-no)
    for x in itertools.product((0,1),repeat=8):
        a,b=row(*x[:4]),row(*x[4:])
        p=v.pair(a,b)
        assert p["swing"]==v.pair(b,a)["swing"]
        if not (x[3] and x[7]):
            assert p["swing"]==p["decisive"]==p["best"]==0
        else:
            assert p["opposite"]==(a["yes"] if x[6] else a["no"])+(b["yes"] if x[2] else b["no"])
            assert p["helps"]+p["hurts"]==p["decisive"]
            assert p["coin_twice"]==p["actual"]+p["opposite"]
            assert p["best"]-p["worst"]==abs(p["swing"])
            assert p["decisive"]<=p["split"] and p["decisive"]<=p["different_benefit"]


def test_exchange():
    assert v.exchange([0]*12)["possibilities"]==1
    check=v.exchange([1,-1]+[0]*10)
    assert (check["at_least"],check["possibilities"])==(3,4)
    assert v.exchange([1]*12)["at_least"]==1


if __name__=="__main__":
    test_pairs()
    test_exchange()
    v.run()
