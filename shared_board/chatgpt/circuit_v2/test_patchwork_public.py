"""Independent screen controls and input checks, without Torch or any checkpoint."""
from pathlib import Path
import sys, ast
sys.path.insert(0,str(Path(__file__).resolve().parent))
import patchwork_counts as g
from patchwork_cases import c, test, ARMS, TASKS, SETS


def synthetic(s):
    return s,[24]*int(bool(s)),True,[24,3]if s else[3],[0,1]if s else[1],0


def run():
    here=Path(__file__).resolve().parent
    for path in here.glob("patchwork_*.py"):
        ast.parse(path.read_text("utf-8"))
    empty=synthetic("")
    checked=0
    for i in (1,2,3):
        for panel,rows in test(i).items():
            assert len(rows)==120 and len({x[1]for x in rows})==120
            assert set(t for t,_,_ in rows)==set(TASKS)
            for place in g.ORDER:
                passed=[]
                failed=[]
                for j,(task,x,y)in enumerate(rows):
                    intro,follow,wanted=g.context(i,j,place)
                    assert g.context(i,j^1,place)==(intro,follow,wanted)
                    if wanted:
                        assert wanted in intro and wanted not in follow.split()
                    opposite=rows[j^1][2]
                    args=i,"mixed",panel,j,place,task,y
                    context=(empty if intro else None,synthetic(wanted)if wanted else None,
                             synthetic(wanted) if wanted else None)
                    hit=g.item(*args,synthetic(y),*context)
                    miss=g.item(*args,synthetic(opposite),*context)
                    missing=(y,[24],False,[24],[0],0)
                    assert not g.item(*args,missing,*context)["right"]
                    assert hit["complete"] and hit["right"]and not miss["right"]
                    assert miss["raw"]==miss["wrong"]==int(not y)
                    if wanted:
                        lost=g.item(*args,synthetic(y),empty,synthetic(wanted),empty)
                        assert lost["spoiled"]and not lost["complete"]
                    passed.append(hit)
                    failed.append(miss)
                    checked+=1
                got=g.totals(passed)
                bad=g.totals(failed)
                assert (got["positive"],got["right"],got["pairs"],got["full"])==(96,120,60,60)
                assert bad["right"]==bad["pairs"]==bad["full"]==0 and bad["wrong"]==24
    print(checked,"order-specific positive, reversed and truncated controls passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run()
    if "--scores"in sys.argv:g.verify()
