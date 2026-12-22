import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from castlist_cases import scan,counts,classify


def tests():
    names={"Ada","Ben","Sam"}
    pad="go "*32
    x=classify("Ada","Ben",pad+"Ada saw Ben. Sam met Ada. Then Ben.",names,1)
    assert x["words"]==40 and x["same_first"]==33 and x["list_first"]==35
    assert x["list32"]==3 and x["list_in32"]==2 and x["both"]==1
    assert x["other32"]==1 and x["other_in32"]==0 and x["inside_recall"]==1
    assert x["own_end"] and x["different_end"]
    n,hits=scan(pad+"Ada's arm. 'Ben.'\nSam said YES to AnNa.", "Ada", names)
    assert n==40 and hits==[("list",35,0),("list",36,0)]
    x=classify("Ada","Ada",pad+"Sam",names,1)
    assert not x["list_start"] and x["list32"]
    x=classify("","Sam",pad+"Sam",names,0)
    assert not x["valid"] and not x["distinct"] and not x["list_start"]
    x=classify("Ada","Sam","go "*299+"Ben Ada "+"go "*598+"Ben Ada",names,0)
    assert x["list32"]==2 and x["list300"]==1 and x["list900"]==0 and x["same900"]==1
    assert counts(*scan("","Ada",names))["words"]==0
    print("CASTLIST word, case, boundary, pair and length checks passed")


if __name__=="__main__":
    tests()
