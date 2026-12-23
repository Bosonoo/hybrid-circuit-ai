"""TWOENDS. Only the examiner sees job, device, condition and counterpart labels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import caesura_cases as prior
from caesura_cases import words,stamp,target
root=prior.old.c
MODES=("normal","double","back","both","pooled","gru")
CLAUSE={
 "active":"The {a} carried the {x}. The {b} carried the {y}.",
 "passive":"The {x} was carried by the {a}. The {y} was carried by the {b}.",
 "joined":"The {a} carried the {x} and the {b} carried the {y}.",
 "take":"The {a} took the {x} from the {b}. The {b} took the {y} from the {a}.",
 "give":"The {a} handed the {y} to the {b}. The {b} handed the {x} to the {a}."}
ALL=(*prior.TESTS,*CLAUSE)
assert len(ALL)==len(set(ALL))==17


def account(panel,j,d):
    jobs,items=root.held()[j]
    a,b=root.DIRECTIONS[d]
    start,_,end=root.SETUP[j%4]
    basis=prior.old.f.scene("common",j,d)
    z=root.descriptions(jobs,items,a,b,(start,CLAUSE[panel],end))
    assert target(z)==target(basis)
    return [(z["setup"]+" "+q,target(z))for q in basis["ask"]]


def transfer_words(x):
    return [w for w in words(x)if w not in ("handed","took","to","from")]


def held(panel):
    if panel in prior.TESTS:
        yield from prior.held(panel)
        return
    assert panel in CLAUSE
    for j in range(24):
        rows=sum((account(panel,j,d)for d in range(4)),[])
        assert len(rows)==16
        for k in range(4):
            assert len({tuple(sorted(words(text)))for text,_ in rows[k::4]})==1
            assert len({tuple(y)for _,y in rows[k::4]})==4
        if panel=="give":
            other=sum((account("take",j,d)for d in range(4)),[])
            for k,(x,y)in enumerate(rows):
                u,v=other[k^8]
                assert transfer_words(x)==transfer_words(u)
                assert y[0]!=v[0]and y[1:]==v[1:]
        yield rows
