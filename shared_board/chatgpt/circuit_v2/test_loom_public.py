"""Public LOOM fixtures and compact recount. No weight or development file access."""
from pathlib import Path
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loom_counts as c
import loom_world as w


def world():
    for i in (1,2,3):
        for k in c.PANELS:
            worlds=w.pairs(i,k in ("new","together"))
            panel=w.heldout(i,k)
            practice=w.course(i)
            for j,(lines,asks,target)in enumerate(panel):
                names,things,places=worlds[j//4]
                assert len(lines)==1+int(k in ("delay","together"))
                assert all((name in lines[0])for name in (*names,*things,*places))
                assert all(asks==panel[(j//4)*4+v][1]for v in range(4))
                assert list(target)==[names[q^((j//2)%2)]for q in (0,1)]+[places[q^(j%2)]for q in (0,1)]+[
                    places[q^(j%2)^((j//2)%2)]for q in (0,1)]+[""]
                for idx,pair in enumerate((names,things,places)):
                    assert pair not in practice[idx]and pair[::-1]not in practice[idx]
            for j in range(0,96,4):
                assert all(sorted(Counter(a[2][q]for a in panel[j:j+4]).values())==[2,2]for q in range(6))
        for n in (1,100,2048):
            batch=w.draw(i,n,w.course(i))
            assert Counter(z[3]for z in batch)=={0:8,1:4,2:36}
            assert all(bool(z[2])==(z[3]==2)for z in batch)


def edge():
    perfect=[dict(j=i,exact=255,raw=255,rival=0,ties=0,blocked=0,second=48,read=63,
               quiet=192,stopped=192,wrong="e00000000")for i in range(96)]
    assert c.summary(perfect,"known")["passed"]==1
    # An unauthorised raw proposal blocked by the vocabulary guard still fails.
    perfect[0].update(raw=127,blocked=128)
    a=c.summary(perfect,"known")
    assert a["passed"]==0 and a["unwanted_raw"]==1 and a["complete"]==96
    perfect[0].update(raw=255,blocked=0)
    for i in range(7):
        perfect[4*i].update(exact=239,raw=239,rival=16,wrong="e00002000")
    a=c.summary(perfect,"known")
    assert a["inferred"]==185 and a["later"]==7 and a["complete"]==89
    assert a["inferred_other"]==7 and a["groups"]==17 and a["passed"]==0


if __name__=="__main__":
    assert not sys.flags.optimize
    world()
    edge()
    if len(sys.argv)==1:c.test()
    else:assert sys.argv[1]=="fixture"
    print("LOOM four-way controls, opposing answers, raw silence and group thresholds checked")
